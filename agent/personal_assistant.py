"""
Project Ultron v4.0 - Personal Assistant & Life Organizer Engine
Provides SQLite-persisted reminders, countdown timers, to-do lists, personal memory notes,
and daily briefings for Ishu, with proactive background alert notifications.
"""

import re
import time
import sqlite3
import logging
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable

from config.settings import settings
from config.persona import persona

logger = logging.getLogger("Ultron.PersonalAssistant")


class PersonalAssistantEngine:
    """Persistent daily personal assistant for Ishu (reminders, timers, tasks, notes, briefings)."""

    _instance: Optional["PersonalAssistantEngine"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "PersonalAssistantEngine":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(PersonalAssistantEngine, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return

        self.db_path: Path = settings.DATA_ROOT / "memory" / "personal_assistant.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._monitor_thread: Optional[threading.Thread] = None
        self._on_due_callback: Optional[Callable[[str], None]] = None

        self._init_db()
        self._initialized = True
        logger.info("PersonalAssistantEngine initialized at %s", self.db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._db_lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL;")
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS reminders (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        message TEXT NOT NULL,
                        due_at REAL NOT NULL,
                        triggered INTEGER DEFAULT 0,
                        created_at REAL NOT NULL
                    );
                """)
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS tasks (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        title TEXT NOT NULL,
                        completed INTEGER DEFAULT 0,
                        created_at REAL NOT NULL
                    );
                """)
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS personal_notes (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        content TEXT NOT NULL,
                        created_at REAL NOT NULL
                    );
                """)
                conn.commit()
            finally:
                conn.close()

    # =========================================================================
    # BACKGROUND REMINDER / TIMER WATCHER
    # =========================================================================
    def start_monitor(self, on_due_callback: Callable[[str], None]) -> None:
        """Starts daemon thread that announces due reminders and timers automatically."""
        self._on_due_callback = on_due_callback
        if self._monitor_thread and self._monitor_thread.is_alive():
            return
        self._stop_event.clear()
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            name="PersonalAssistantMonitor",
            daemon=True,
        )
        self._monitor_thread.start()

    def stop_monitor(self) -> None:
        self._stop_event.set()
        if self._monitor_thread and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=1.5)

    def _monitor_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                due_msgs = self.pop_due_reminders()
                for msg in due_msgs:
                    if self._on_due_callback:
                        try:
                            self._on_due_callback(msg)
                        except Exception as cb_err:
                            logger.warning("Due reminder callback failed: %s", cb_err)
            except Exception as exc:
                logger.debug("PersonalAssistant monitor error: %s", exc)
            self._stop_event.wait(1.0)

    def pop_due_reminders(self, now_ts: Optional[float] = None) -> List[str]:
        """Atomically claims and returns all due un-triggered reminders."""
        now_val = time.time() if now_ts is None else now_ts
        with self._db_lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                rows = cur.execute(
                    "SELECT id, message FROM reminders WHERE triggered = 0 AND due_at <= ? ORDER BY due_at ASC",
                    (now_val,),
                ).fetchall()
                if not rows:
                    return []
                ids = [r["id"] for r in rows]
                cur.execute(
                    f"UPDATE reminders SET triggered = 1 WHERE id IN ({','.join('?' * len(ids))})",
                    ids,
                )
                conn.commit()
                return [str(r["message"]) for r in rows]
            finally:
                conn.close()

    # =========================================================================
    # CRUD HELPERS
    # =========================================================================
    def add_reminder(self, message: str, due_at: float) -> int:
        with self._db_lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(
                    "INSERT INTO reminders (message, due_at, triggered, created_at) VALUES (?, ?, 0, ?)",
                    (message.strip(), float(due_at), time.time()),
                )
                conn.commit()
                return int(cur.lastrowid)
            finally:
                conn.close()

    def list_pending_reminders(self) -> List[Dict[str, Any]]:
        with self._db_lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT id, message, due_at FROM reminders WHERE triggered = 0 ORDER BY due_at ASC"
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def add_task(self, title: str) -> int:
        with self._db_lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(
                    "INSERT INTO tasks (title, completed, created_at) VALUES (?, 0, ?)",
                    (title.strip(), time.time()),
                )
                conn.commit()
                return int(cur.lastrowid)
            finally:
                conn.close()

    def list_tasks(self, include_completed: bool = False) -> List[Dict[str, Any]]:
        with self._db_lock:
            conn = self._connect()
            try:
                q = "SELECT id, title, completed FROM tasks"
                if not include_completed:
                    q += " WHERE completed = 0"
                q += " ORDER BY id ASC"
                return [dict(r) for r in conn.execute(q).fetchall()]
            finally:
                conn.close()

    def complete_task(self, keyword: str) -> Optional[str]:
        kw = keyword.strip().lower()
        with self._db_lock:
            conn = self._connect()
            try:
                rows = conn.execute("SELECT id, title FROM tasks WHERE completed = 0").fetchall()
                for row in rows:
                    if kw in row["title"].lower() or str(row["id"]) == kw:
                        conn.execute("UPDATE tasks SET completed = 1 WHERE id = ?", (row["id"],))
                        conn.commit()
                        return str(row["title"])
                return None
            finally:
                conn.close()

    def add_note(self, content: str) -> int:
        with self._db_lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(
                    "INSERT INTO personal_notes (content, created_at) VALUES (?, ?)",
                    (content.strip(), time.time()),
                )
                conn.commit()
                return int(cur.lastrowid)
            finally:
                conn.close()

    def list_notes(self, limit: int = 10) -> List[Dict[str, Any]]:
        with self._db_lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT id, content, created_at FROM personal_notes ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def clear_completed_tasks(self) -> int:
        with self._db_lock:
            conn = self._connect()
            try:
                cur = conn.execute("DELETE FROM tasks WHERE completed = 1")
                conn.commit()
                return int(cur.rowcount)
            finally:
                conn.close()

    def cancel_reminders(self, keyword: Optional[str] = None) -> int:
        """Cancels pending reminders matching keyword, or all pending reminders if keyword omitted."""
        with self._db_lock:
            conn = self._connect()
            try:
                if keyword and keyword.strip():
                    kw = f"%{keyword.strip().lower()}%"
                    cur = conn.execute(
                        "UPDATE reminders SET triggered = 1 WHERE triggered = 0 AND LOWER(message) LIKE ?",
                        (kw,),
                    )
                else:
                    cur = conn.execute("UPDATE reminders SET triggered = 1 WHERE triggered = 0")
                conn.commit()
                return int(cur.rowcount)
            finally:
                conn.close()

    # =========================================================================
    # CONTEXT INJECTION FOR LLM MEMORY
    # =========================================================================
    def get_assistant_context_summary(self) -> str:
        """Returns compact personal context (open tasks, upcoming reminders, notes) for LLM reasoning."""
        try:
            reminders = self.list_pending_reminders()[:5]
            tasks = self.list_tasks(include_completed=False)[:6]
            notes = self.list_notes(limit=6)
        except Exception:
            return ""

        parts: List[str] = []
        if reminders:
            rem_str = "; ".join(
                f"{r['message']} (at {datetime.fromtimestamp(r['due_at']).strftime('%I:%M %p')})"
                for r in reminders
            )
            parts.append(f"Upcoming Reminders: {rem_str}")
        if tasks:
            parts.append("Pending To-Do Tasks: " + "; ".join(t["title"] for t in tasks))
        if notes:
            parts.append("Saved Personal Notes: " + "; ".join(n["content"] for n in notes))

        return "\n".join(parts)

    # =========================================================================
    # NATURAL LANGUAGE PERSONAL ASSISTANT COMMAND PARSER
    # =========================================================================
    @staticmethod
    def _parse_relative_delay_sec(amount_str: str, unit_str: str) -> float:
        amt = float(amount_str)
        u = unit_str.lower()
        if u.startswith("sec"):
            return max(1.0, amt)
        if u.startswith("min"):
            return max(1.0, amt * 60.0)
        if u.startswith("h"):
            return max(1.0, amt * 3600.0)
        return max(1.0, amt * 60.0)

    def build_daily_briefing(self) -> str:
        """Generates a crisp spoken daily briefing of schedule, tasks, notes, and time."""
        now_dt = datetime.now()
        hour = now_dt.hour
        greet = "Good morning" if hour < 12 else ("Good afternoon" if hour < 17 else "Good evening")
        is_anime = persona.is_anime_mode()

        reminders = self.list_pending_reminders()
        tasks = self.list_tasks(include_completed=False)
        notes = self.list_notes(limit=3)

        lines: List[str] = [f"{greet}, Ishu! It's {now_dt.strftime('%I:%M %p')} on {now_dt.strftime('%A')}."]
        if reminders:
            next_r = reminders[0]
            due_str = datetime.fromtimestamp(next_r["due_at"]).strftime("%I:%M %p")
            lines.append(
                f"You have {len(reminders)} upcoming reminder{'s' if len(reminders) > 1 else ''}; next up is {next_r['message']} at {due_str}."
            )
        if tasks:
            top_titles = ", ".join(t["title"] for t in tasks[:3])
            lines.append(f"On your to-do list, you have {len(tasks)} pending item{'s' if len(tasks) > 1 else ''}: {top_titles}.")
        elif not reminders:
            lines.append("Your schedule and to-do list are completely clear right now.")
        if notes and not tasks:
            lines.append(f"Latest saved note: {notes[0]['content']}.")

        # Enrich with active remembered project & cached hardware status
        try:
            from core.episodic_memory import episodic_memory
            proj = episodic_memory.get_user_property("current_project", "")
            if proj:
                lines.append(f"Remembered active project: {proj}.")
        except Exception:
            pass

        try:
            import psutil
            from core.hardware_governor import hardware_governor
            vram = hardware_governor.get_rtx3050_vram_mb()
            ram_pct = psutil.virtual_memory().percent
            lines.append(
                f"System matrix is healthy at {ram_pct:.0f}% RAM and {vram.get('used_mb', 0):.0f} MB VRAM."
            )
        except Exception:
            pass

        if is_anime:
            lines.append("Let's make today awesome together!")
        else:
            lines.append("All systems are primed whenever you want to dive in.")
        return " ".join(lines)

    def parse_and_execute(self, user_text: str) -> Optional[str]:
        """
        Intercepts natural daily personal assistant directives cleanly before slower DAG/vision loops.
        Returns spoken reply string when handled, else None.
        """
        raw = user_text.strip()
        if not raw:
            return None
        low = raw.lower().rstrip(".?!,").strip()

        # 0. Focus / Pomodoro Timer: "start focus mode for 25 minutes" or "start study timer"
        m_focus = re.match(
            r"^(?:please\s+)?(?:start|enable)\s+(?:a\s+)?(?:focus|study|pomodoro|deep work)\s*(?:mode|session|timer)?(?:\s+(?:for\s+)?(\d+(?:\.\d+)?)\s*(minutes?|mins?|hours?|hrs?|seconds?|secs?))?$",
            low,
        )
        if m_focus:
            dur_val = m_focus.group(1) or "25"
            dur_unit = m_focus.group(2) or "minutes"
            delay = self._parse_relative_delay_sec(dur_val, dur_unit)
            self.add_reminder(f"Focus session ({dur_val} {dur_unit}) complete — time for a quick break!", time.time() + delay)
            return f"Deep focus session started for {dur_val} {dur_unit}, Ishu. Stay sharp—I'll chime in when it's break time."

        # 0b. Cancel / Clear Reminders or Timers
        m_rem_cancel = re.match(
            r"^(?:please\s+)?(?:cancel|clear|delete|remove)\s+(?:all\s+)?(?:my\s+)?(?:reminders|timers)(?:\s+(?:for|about)\s+(.+))?$",
            low,
        )
        if m_rem_cancel:
            removed = self.cancel_reminders(m_rem_cancel.group(1))
            if removed:
                return f"Cleared {removed} pending reminder{'s' if removed > 1 else ''}, Ishu."
            return "You didn't have any matching pending reminders, Ishu."

        # 0c. Clear completed tasks
        if re.match(r"^(?:please\s+)?(?:clear|clean|delete|remove)\s+completed\s+tasks$", low):
            cleared = self.clear_completed_tasks()
            return f"Cleared {cleared} completed task{'s' if cleared != 1 else ''}, Ishu."

        # 1. Countdown timers: "set a timer for 5 minutes [for tea]"
        def _slice_orig(fragment: str) -> str:
            idx = raw.lower().find(fragment.lower())
            if idx >= 0:
                return raw[idx:idx + len(fragment)].strip().rstrip(".?!")
            return fragment.strip()

        m_timer = re.match(
            r"^(?:please\s+)?(?:set|start)\s+(?:a\s+)?timer\s+(?:for\s+)?(\d+(?:\.\d+)?)\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?)(?:\s+(?:for|called|named)\s+(.+))?$",
            low,
        )
        if m_timer:
            delay = self._parse_relative_delay_sec(m_timer.group(1), m_timer.group(2))
            label = _slice_orig(m_timer.group(3)) if m_timer.group(3) else "your timer"
            self.add_reminder(f"Timer finished: {label}", time.time() + delay)
            return f"Timer set for {m_timer.group(1)} {m_timer.group(2)}, Ishu—I'll alert you when {label} is done."

        # 2. Relative reminder: "remind me in 10 minutes to stretch" OR "remind me to stretch in 10 minutes"
        m_rem_rel1 = re.match(
            r"^(?:please\s+)?remind\s+me\s+in\s+(\d+(?:\.\d+)?)\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?)\s+(?:to\s+)?(.+)$",
            low,
        )
        if m_rem_rel1:
            delay = self._parse_relative_delay_sec(m_rem_rel1.group(1), m_rem_rel1.group(2))
            what = _slice_orig(m_rem_rel1.group(3))
            self.add_reminder(what, time.time() + delay)
            return f"Got it, Ishu. I'll remind you in {m_rem_rel1.group(1)} {m_rem_rel1.group(2)} to {what}."

        m_rem_rel2 = re.match(
            r"^(?:please\s+)?remind\s+me\s+(?:to\s+)?(.+?)\s+in\s+(\d+(?:\.\d+)?)\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?)$",
            low,
        )
        if m_rem_rel2:
            what = _slice_orig(m_rem_rel2.group(1))
            delay = self._parse_relative_delay_sec(m_rem_rel2.group(2), m_rem_rel2.group(3))
            self.add_reminder(what, time.time() + delay)
            return f"Got it, Ishu. I'll remind you to {what} in {m_rem_rel2.group(2)} {m_rem_rel2.group(3)}."

        # 3. Clock-time reminder: "remind me at 7:30 pm to study" or "remind me at 8 am to wake up"
        m_rem_at = re.match(
            r"^(?:please\s+)?remind\s+me\s+at\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s+(?:to\s+)?(.+)$",
            low,
        )
        if m_rem_at:
            hr = int(m_rem_at.group(1))
            mn = int(m_rem_at.group(2) or 0)
            ampm = m_rem_at.group(3)
            what = _slice_orig(m_rem_at.group(4))
            if ampm == "pm" and hr < 12:
                hr += 12
            elif ampm == "am" and hr == 12:
                hr = 0
            if 0 <= hr <= 23 and 0 <= mn <= 59:
                now_dt = datetime.now()
                target = now_dt.replace(hour=hr, minute=mn, second=0, microsecond=0)
                if target <= now_dt:
                    target += timedelta(days=1)
                self.add_reminder(what, target.timestamp())
                return f"Reminder scheduled for {target.strftime('%I:%M %p')}, Ishu: {what}."

        # 4. List reminders
        if re.match(r"^(?:show|list|what are|read|check)\s+(?:my\s+)?reminders$", low):
            rems = self.list_pending_reminders()
            if not rems:
                return "You have no pending reminders right now, Ishu."
            summary = "; ".join(
                f"{r['message']} at {datetime.fromtimestamp(r['due_at']).strftime('%I:%M %p')}"
                for r in rems[:5]
            )
            return f"You have {len(rems)} reminder{'s' if len(rems) > 1 else ''}, Ishu: {summary}."

        # 5. Add To-Do task
        m_task_add = re.match(
            r"^(?:please\s+)?(?:add(?:\s+a)?\s+(?:task|to-?do)(?:\s+to\s+my\s+list)?\s*[:\-]?\s+(.+)|add\s+(.+?)\s+to\s+my\s+(?:to-?do|task)\s+list)$",
            low,
        )
        if m_task_add:
            title = _slice_orig(m_task_add.group(1) or m_task_add.group(2))
            self.add_task(title)
            return f"Added to your to-do list, Ishu: {title}."

        # 6. Complete To-Do task
        m_task_done = re.match(
            r"^(?:please\s+)?(?:complete|finish|check\s+off|mark\s+(?:done|complete)|done\s+with)\s+(?:task\s+)?(.+?)(?:\s+as\s+done)?$",
            low,
        )
        if m_task_done:
            matched = self.complete_task(m_task_done.group(1))
            if matched:
                return f"Nice work, Ishu! Marked '{matched}' as completed."
            return f"I couldn't find an open task matching '{m_task_done.group(1)}', Ishu."

        # 7. Show To-Do list
        if re.match(
            r"^(?:(?:show|list|read|check|what(?:'s| is| are))\s+(?:my\s+|on\s+my\s+)?(?:tasks|to-?dos?|to-?do\s+list)|what\s+do\s+i\s+need\s+to\s+do(?:\s+today)?)$",
            low,
        ):
            tasks = self.list_tasks(include_completed=False)
            if not tasks:
                return "Your to-do list is all clear right now, Ishu!"
            items = ", ".join(f"{idx + 1}: {t['title']}" for idx, t in enumerate(tasks[:6]))
            return f"You have {len(tasks)} pending task{'s' if len(tasks) > 1 else ''}, Ishu. {items}."

        # 8. Save personal note / remember fact
        m_note = re.match(
            r"^(?:please\s+)?(?:remember\s+that|save\s+(?:this\s+)?note|take\s+(?:a\s+)?note|add\s+note)\s*[:\-]?\s+(.+)$",
            low,
        )
        if m_note:
            note_text = raw[raw.lower().find(m_note.group(1)):].strip().rstrip(".?!")
            self.add_note(note_text)
            return f"Got it, Ishu—I'll remember that: {note_text}."

        # 9. List personal notes
        if re.match(r"^(?:show|list|read|recall)\s+(?:my\s+)?(?:personal\s+)?notes$", low):
            notes = self.list_notes(limit=5)
            if not notes:
                return "You haven't saved any personal notes yet, Ishu."
            return "Here are your latest notes, Ishu: " + "; ".join(n["content"] for n in notes) + "."

        # 10. Daily Briefing
        if re.match(r"^(?:(?:give\s+me\s+(?:my\s+)?)?(?:daily\s+)?briefing|brief\s+me|what(?:'s| is)\s+pending\s+today)$", low):
            return self.build_daily_briefing()

        return None


personal_assistant = PersonalAssistantEngine()
