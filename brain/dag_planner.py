"""
Project Ultron OMEGA-CORTEX v7.0 - Multi-Step Conversational DAG Task Compiler
Implements the strict Pydantic v2 schema (`ToolName`, `DAGNode`, `UltronExecutionPlan`)
and compiles single or compound voice commands (after non-destructive phonetic healing)
into verified Directed Acyclic Graphs via `OmegaCortex` + deterministic offline DAG fallback.
ZERO destructive sentence stripping before reaching the AI Brain.
"""

from __future__ import annotations

import logging
import re
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from brain.reflex_router import reflex_router
from config.persona import persona
from voice.phonetic_corrector import phonetic_corrector

logger = logging.getLogger("Ultron.BrainDAGPlanner")


class ToolName(str, Enum):
    APP_LAUNCH_OR_FOCUS = "app_launch_or_focus"
    BROWSER_OPEN_URL = "browser_open_url"
    BROWSER_SEARCH = "browser_search"
    BROWSER_YOUTUBE_ACTION = "browser_youtube_action"
    BROWSER_TAB_CONTROL = "browser_tab_control"
    BROWSER_DOM_INTERACT = "browser_dom_interact"
    BROWSER_DOM_ACTION = "browser_dom_action"
    WINDOW_MANAGE = "window_manage"
    UIA_CLICK_OR_TYPE = "uia_click_or_type"
    VISION_SOM_CLICK = "vision_som_click"
    SCREEN_CLICK_TARGET = "screen_click_target"
    SCREEN_TYPE_TARGET = "screen_type_target"
    GUI_AGENT_RUN = "gui_agent_run"
    KEYBOARD_HOTKEY_OR_TYPE = "keyboard_hotkey_or_type"
    KEYBOARD_SHORTCUT_OR_TYPE = "keyboard_shortcut_or_type"
    SCREEN_WRITE = "screen_write"
    SYSTEM_MEDIA_OR_VOLUME = "system_media_or_volume"
    SCREEN_READ_OR_SUMMARIZE = "screen_read_or_summarize"
    WAIT_DURATION = "wait_duration"
    WAIT_SECONDS = "wait_seconds"


class DAGNode(BaseModel):
    step_id: int = Field(..., description="1-based sequential or topological node ID")
    tool_name: ToolName
    args: Dict[str, Any] = Field(default_factory=dict)
    depends_on: List[int] = Field(default_factory=list, description="Step IDs that must succeed before this node runs")
    expected_postcondition: str = Field(
        default="",
        description="Machine-verifiable state check, e.g. 'foreground_exe:chrome.exe' or 'tab_changed'",
    )
    timeout_sec: float = Field(default=6.0)


class UltronExecutionPlan(BaseModel):
    thought_trace: str = Field(..., description="Concise 1-sentence decomposition of user intent")
    spoken_response: str = Field(..., description="Natural, punchy voice confirmation under 12 words")
    dag_nodes: List[DAGNode] = Field(default_factory=list)


_CLAUSE_SPLIT_RE = re.compile(r"\s*(?:,?\s*\band\s+then\b|,?\s*\bthen\b|,?\s*\bafter\s+that\b|,?\s*\band\b|,)\s*", re.I)
_TRAILING_PRONOUN_RE = re.compile(r"\s+(?:on\s+it|in\s+it|using\s+it|with\s+it|over\s+there|there|here)$", re.I)
_CLAUSE_POLITE_VIEW_RE = re.compile(
    r"^(?:(?:actually|okay|ok|alright|so|well|hey|hi)\s+)*(?:(?:ultron|ai(?:\s+hoshino)?)\s*,?\s*)?"
    r"(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?)?(?:please\s+)?",
    re.I,
)


def _persona_confirm(ultron_line: str, ai_line: str) -> str:
    return ai_line if persona.is_anime_mode() else ultron_line


class ConversationalDAGPlanner:
    """Compiles natural-language directives into strict Pydantic v2 `UltronExecutionPlan` DAGs."""

    _CANON_APPS = {
        "chrome": "chrome",
        "google chrome": "chrome",
        "edge": "edge",
        "microsoft edge": "edge",
        "firefox": "firefox",
        "brave": "brave",
        "notepad": "notepad",
        "calculator": "calculator",
        "calc": "calculator",
        "explorer": "explorer",
        "file explorer": "explorer",
        "terminal": "terminal",
        "windows terminal": "terminal",
        "powershell": "powershell",
        "cmd": "cmd",
        "task manager": "task manager",
        "vscode": "vscode",
        "vs code": "vscode",
        "blender": "blender",
        "spotify": "spotify",
        "discord": "discord",
        "whatsapp": "whatsapp",
        "paint": "paint",
        "settings": "settings",
        "steam": "steam",
    }

    def _compile_clause_to_nodes(
        self,
        clause: str,
        start_step_id: int,
        prev_step_id: Optional[int],
        context_browser: bool = False,
        target_browser: str = "",
    ) -> List[DAGNode]:
        c = clause.strip().rstrip(".!?")
        if not c:
            return []
        # Strip polite wrapper ONLY locally within an offline clause match (never mutating input sent to AI Brain)
        c_local = _CLAUSE_POLITE_VIEW_RE.sub("", c).strip() or c
        low = c_local.lower()
        deps = [prev_step_id] if prev_step_id is not None else []
        nodes: List[DAGNode] = []
        sid = start_step_id

        # 1. Wait / pause duration
        m_wait = re.match(r"^(?:wait|pause)\s+(?:for\s+)?(\d+(?:\.\d+)?)\s*(?:sec|secs|seconds|s)?$", low)
        if m_wait:
            nodes.append(
                DAGNode(
                    step_id=sid,
                    tool_name=ToolName.WAIT_SECONDS,
                    args={"seconds": float(m_wait.group(1))},
                    depends_on=deps,
                    expected_postcondition="waited",
                )
            )
            return nodes

        # 2. Combined "open youtube and play/search ..." or "open youtube"
        m_yt = re.match(
            r"^(?:open\s+youtube\s+(?:and\s+)?(?:play|search(?:\s+for)?)\s+|(?:on\s+youtube\s+)?(?:play|search\s+youtube\s+for)\s+)(.+)$",
            low,
        )
        if m_yt:
            query = m_yt.group(1).strip()
            action = "play" if "play" in low else "search"
            nodes.append(
                DAGNode(
                    step_id=sid,
                    tool_name=ToolName.BROWSER_YOUTUBE_ACTION,
                    args={"action": action, "query": query},
                    depends_on=deps,
                    expected_postcondition="tab_changed",
                )
            )
            return nodes

        low_clean_yt = _TRAILING_PRONOUN_RE.sub("", re.sub(r"^(?:that|the|open|go\s+to|launch)\s+", "", low)).strip()
        if low_clean_yt == "youtube" and (
            any(low.startswith(p) for p in ("open ", "go to ", "launch ", "that youtube", "the youtube")) or context_browser
        ):
            args: Dict[str, Any] = {"url": "https://www.youtube.com"}
            if target_browser:
                args["browser"] = target_browser
            nodes.append(
                DAGNode(
                    step_id=sid,
                    tool_name=ToolName.BROWSER_OPEN_URL,
                    args=args,
                    depends_on=deps,
                    expected_postcondition="tab_changed",
                )
            )
            return nodes

        # 3. Direct URL
        m_url = re.match(r"^(?:open|go\s+to|navigate\s+to|browse(?:\s+to)?)\s+(https?://\S+|[a-z0-9-]+\.(?:com|org|net|io|dev|ai)\S*)$", low)
        if m_url:
            url = m_url.group(1)
            if not url.startswith("http"):
                url = "https://" + url
            args = {"url": url}
            if target_browser:
                args["browser"] = target_browser
            nodes.append(
                DAGNode(
                    step_id=sid,
                    tool_name=ToolName.BROWSER_OPEN_URL,
                    args=args,
                    depends_on=deps,
                    expected_postcondition="tab_changed",
                )
            )
            return nodes

        # 4. Web / YouTube / Google search
        low_no_pronoun = _TRAILING_PRONOUN_RE.sub("", low).strip()
        m_search = re.match(
            r"^(?:search(?:\s+for)?|google|look\s+up|find)\s+(?:on\s+(youtube|google)\s+(?:for\s+)?)?(.+)$",
            low_no_pronoun,
        )
        if m_search:
            engine = (m_search.group(1) or ("youtube" if "youtube" in low_no_pronoun else "google")).lower()
            q = m_search.group(2).strip()
            if q == "youtube" or low_no_pronoun in ("search youtube", "search for youtube"):
                nodes.append(
                    DAGNode(
                        step_id=sid,
                        tool_name=ToolName.BROWSER_SEARCH,
                        args={"engine": "youtube", "query": ""},
                        depends_on=deps,
                        expected_postcondition="tab_changed",
                    )
                )
            elif engine == "youtube":
                q_clean = re.sub(r"^youtube(?:\s+for)?\s+", "", q).strip()
                nodes.append(
                    DAGNode(
                        step_id=sid,
                        tool_name=ToolName.BROWSER_YOUTUBE_ACTION,
                        args={"action": "search", "query": q_clean or q},
                        depends_on=deps,
                        expected_postcondition="tab_changed",
                    )
                )
            else:
                nodes.append(
                    DAGNode(
                        step_id=sid,
                        tool_name=ToolName.BROWSER_SEARCH,
                        args={"engine": engine, "query": q},
                        depends_on=deps,
                        expected_postcondition="tab_changed",
                    )
                )
            return nodes

        # 5. Browser tab control
        m_tab = re.match(
            r"^(?:open\s+(?:a\s+)?|please\s+)?(new\s+tab|close\s+tab|next\s+tab|change\s+tab|switch\s+tab|previous\s+tab|refresh\s+tab|reload\s+tab)$",
            low_no_pronoun,
        )
        if m_tab:
            act = m_tab.group(1).lower().replace(" ", "_")
            if act in ("change_tab", "switch_tab"):
                act = "next_tab"
            nodes.append(
                DAGNode(
                    step_id=sid,
                    tool_name=ToolName.BROWSER_TAB_CONTROL,
                    args={"action": act},
                    depends_on=deps,
                    expected_postcondition="tab_changed",
                )
            )
            return nodes

        # 6. Screen read / summarize
        if any(k in low for k in ("read my screen", "read screen", "what's on my screen", "what is on my screen", "summarize screen", "analyze screen")):
            nodes.append(
                DAGNode(
                    step_id=sid,
                    tool_name=ToolName.SCREEN_READ_OR_SUMMARIZE,
                    args={"prompt": c},
                    depends_on=deps,
                    expected_postcondition="screen_summarized",
                )
            )
            return nodes

        # 7. Volume / Media
        m_vol_set = re.match(r"^(?:set\s+)?(?:the\s+)?volume\s+(?:to\s+)?(\d{1,3})\s*%?$", low)
        if m_vol_set:
            nodes.append(
                DAGNode(
                    step_id=sid,
                    tool_name=ToolName.SYSTEM_MEDIA_OR_VOLUME,
                    args={"action": "volume_set", "level": max(0, min(100, int(m_vol_set.group(1))))},
                    depends_on=deps,
                    expected_postcondition="volume_updated",
                )
            )
            return nodes
        if any(k in low for k in ("lower volume", "volume down", "turn down volume", "decrease volume")):
            nodes.append(
                DAGNode(
                    step_id=sid,
                    tool_name=ToolName.SYSTEM_MEDIA_OR_VOLUME,
                    args={"action": "volume_down", "delta": 10},
                    depends_on=deps,
                    expected_postcondition="volume_updated",
                )
            )
            return nodes
        if any(k in low for k in ("volume up", "turn up volume", "increase volume", "louder")):
            nodes.append(
                DAGNode(
                    step_id=sid,
                    tool_name=ToolName.SYSTEM_MEDIA_OR_VOLUME,
                    args={"action": "volume_up", "delta": 10},
                    depends_on=deps,
                    expected_postcondition="volume_updated",
                )
            )
            return nodes
        if any(k in low for k in ("mute", "unmute", "pause", "play music", "next track", "previous track")):
            act = "unmute" if "unmute" in low else ("mute" if "mute" in low else ("next_track" if "next" in low else ("previous_track" if "previous" in low else "play_pause")))
            nodes.append(
                DAGNode(
                    step_id=sid,
                    tool_name=ToolName.SYSTEM_MEDIA_OR_VOLUME,
                    args={"action": act},
                    depends_on=deps,
                    expected_postcondition="media_updated",
                )
            )
            return nodes

        # 8. Window management
        m_win = re.match(r"^(minimize|maximize|close|snap\s+left|snap\s+right)(?:\s+(?:window|this|it|app))?$", low)
        if m_win:
            act = m_win.group(1).replace(" ", "_")
            nodes.append(
                DAGNode(
                    step_id=sid,
                    tool_name=ToolName.WINDOW_MANAGE,
                    args={"action": act},
                    depends_on=deps,
                    expected_postcondition=f"window_{act}",
                )
            )
            return nodes

        # 9. Typing or hotkeys
        m_click_type = re.match(
            r"^(?:click(?:\s+on)?|tap|select)\s+(?:the\s+)?(.+?)\s+(?:and\s+(?:write|type|enter)|with)\s+(.+)$",
            c_local,
            re.I,
        )
        if m_click_type:
            nodes.append(
                DAGNode(
                    step_id=sid,
                    tool_name=ToolName.SCREEN_TYPE_TARGET,
                    args={
                        "target_text": m_click_type.group(1).strip(),
                        "text": m_click_type.group(2).strip(),
                        "clear_first": True,
                        "submit_key": "enter",
                    },
                    depends_on=deps,
                    expected_postcondition="text_typed",
                )
            )
            return nodes

        m_type = re.match(r"^(?:type|write)\s+(.+)$", c_local, re.I)
        if m_type:
            nodes.append(
                DAGNode(
                    step_id=sid,
                    tool_name=ToolName.KEYBOARD_SHORTCUT_OR_TYPE,
                    args={"mode": "type", "text": m_type.group(1).strip()},
                    depends_on=deps,
                    expected_postcondition="text_typed",
                )
            )
            return nodes
        if low in ("save", "save it", "save file", "ctrl s", "ctrl+s"):
            nodes.append(
                DAGNode(
                    step_id=sid,
                    tool_name=ToolName.KEYBOARD_SHORTCUT_OR_TYPE,
                    args={"mode": "hotkey", "keys": ["ctrl", "s"]},
                    depends_on=deps,
                    expected_postcondition="hotkey_sent",
                )
            )
            return nodes
        m_hotkey = re.match(r"^(?:press\s+)(enter|escape|esc|tab|space|backspace|delete)$", low)
        if m_hotkey:
            nodes.append(
                DAGNode(
                    step_id=sid,
                    tool_name=ToolName.KEYBOARD_SHORTCUT_OR_TYPE,
                    args={"mode": "hotkey", "keys": [m_hotkey.group(1)]},
                    depends_on=deps,
                    expected_postcondition="hotkey_sent",
                )
            )
            return nodes

        # 10. Live-Screen / UIA / DOM Click or Cursor Hover Click
        if re.match(
            r"^(?:click|open|select)\s+(?:this|it|under\s+(?:the\s+)?cursor|what\s+my\s+mouse\s+is\s+pointing\s+at|what\s+i'?m\s+pointing\s+at)$",
            low,
        ):
            nodes.append(
                DAGNode(
                    step_id=sid,
                    tool_name=ToolName.SCREEN_CLICK_TARGET,
                    args={"target_text": "under_cursor"},
                    depends_on=deps,
                    expected_postcondition="screen_clicked",
                )
            )
            return nodes

        m_click = re.match(r"^(?:click(?:\s+on)?|tap|press)\s+(?:the\s+)?(.+)$", low)
        if m_click:
            target = m_click.group(1).strip()
            if context_browser:
                nodes.append(
                    DAGNode(
                        step_id=sid,
                        tool_name=ToolName.BROWSER_DOM_ACTION,
                        args={"action": "click", "target": target},
                        depends_on=deps,
                        expected_postcondition="dom_interacted",
                    )
                )
            else:
                nodes.append(
                    DAGNode(
                        step_id=sid,
                        tool_name=ToolName.SCREEN_CLICK_TARGET,
                        args={"target_text": target, "wait_timeout_sec": 6.0 if prev_step_id is not None else 0.0},
                        depends_on=deps,
                        expected_postcondition="screen_clicked",
                    )
                )
            return nodes

        # 10b. Live UI Field Change ("change email ID to ...", "open settings in YouTube")
        m_change_field = re.match(
            r"^(?:change|set|update)\s+(?:the\s+)?(.+?)\s+(?:to|as)\s+([^\s,;]+)$",
            c_local,
            re.I,
        )
        if m_change_field and not low.startswith(("set volume", "change tab", "change voice")):
            nodes.append(
                DAGNode(
                    step_id=sid,
                    tool_name=ToolName.SCREEN_TYPE_TARGET,
                    args={
                        "target_text": m_change_field.group(1).strip(),
                        "text": m_change_field.group(2).strip(),
                        "clear_first": True,
                        "submit_key": "enter",
                        "wait_timeout_sec": 3.0 if prev_step_id is not None else 0.0,
                    },
                    depends_on=deps,
                    expected_postcondition="text_typed",
                )
            )
            return nodes

        # 11. Canonical App launch / focus OR In-App Tab Click ("open Library in it")
        m_app = re.match(
            r"^(?:(?:open|launch|start|run|focus|switch\s+to)|(?:let'?s|lets)\s+(?:start(?:\s+with)?|open|launch|fire\s+up|boot\s+up)|fire\s+up|boot\s+up)\s+(.+)$",
            low_no_pronoun,
        )
        if m_app:
            raw_app = m_app.group(1).strip()
            # Handle "open settings in YouTube" -> launch/open youtube + click settings
            m_in_app_tab = re.match(r"^(?:the\s+)?([a-z0-9 _-]{2,28})\s+in\s+(?:the\s+)?([a-z0-9 _-]{2,28})$", raw_app, re.I)
            if m_in_app_tab:
                ui_item = m_in_app_tab.group(1).strip()
                host_app = m_in_app_tab.group(2).strip()
                if host_app == "youtube":
                    nodes.append(
                        DAGNode(
                            step_id=sid,
                            tool_name=ToolName.BROWSER_OPEN_URL,
                            args={"url": "https://www.youtube.com"},
                            depends_on=deps,
                            expected_postcondition="tab_changed",
                        )
                    )
                    nodes.append(
                        DAGNode(
                            step_id=sid + 1,
                            tool_name=ToolName.SCREEN_CLICK_TARGET,
                            args={"target_text": ui_item, "wait_timeout_sec": 5.0},
                            depends_on=[sid],
                            expected_postcondition="screen_clicked",
                        )
                    )
                    return nodes
                canon_host = self._CANON_APPS.get(host_app)
                if canon_host:
                    exe_hint = f"foreground_exe:{'msedge' if canon_host == 'edge' else canon_host.split()[0]}.exe"
                    nodes.append(
                        DAGNode(
                            step_id=sid,
                            tool_name=ToolName.APP_LAUNCH_OR_FOCUS,
                            args={"app_name": canon_host},
                            depends_on=deps,
                            expected_postcondition=exe_hint,
                        )
                    )
                    nodes.append(
                        DAGNode(
                            step_id=sid + 1,
                            tool_name=ToolName.SCREEN_CLICK_TARGET,
                            args={"target_text": ui_item, "wait_timeout_sec": 6.0},
                            depends_on=[sid],
                            expected_postcondition="screen_clicked",
                        )
                    )
                    return nodes

            app_name = self._CANON_APPS.get(raw_app)
            # Check if phrase refers to a live UI element currently visible or awaited after step 1 ("open Library in it")
            if not app_name:
                try:
                    from core.state_store import state_store
                    from rapidfuzz import fuzz, process

                    scene = state_store.live_screen_scene
                    if scene is not None and scene.label_index:
                        hit = process.extractOne(raw_app, list(scene.label_index.keys()), scorer=fuzz.WRatio, score_cutoff=84.0)
                        if hit:
                            nodes.append(
                                DAGNode(
                                    step_id=sid,
                                    tool_name=ToolName.SCREEN_CLICK_TARGET,
                                    args={"target_text": raw_app},
                                    depends_on=deps,
                                    expected_postcondition="screen_clicked",
                                )
                            )
                            return nodes
                except Exception:
                    pass
                if prev_step_id is not None and _TRAILING_PRONOUN_RE.search(low):
                    nodes.append(
                        DAGNode(
                            step_id=sid,
                            tool_name=ToolName.SCREEN_CLICK_TARGET,
                            args={"target_text": raw_app, "wait_timeout_sec": 6.0},
                            depends_on=deps,
                            expected_postcondition="screen_clicked",
                        )
                    )
                    return nodes
            if not app_name:
                try:
                    from automation.app_indexer import app_indexer
                    resolved = app_indexer.resolve(raw_app, score_cutoff=80.0)
                    if resolved is not None:
                        app_name = resolved.name.lower()
                except Exception:
                    app_name = None
            if app_name:
                exe_hint = f"foreground_exe:{'msedge' if app_name == 'edge' else app_name.split()[0]}.exe"
                nodes.append(
                    DAGNode(
                        step_id=sid,
                        tool_name=ToolName.APP_LAUNCH_OR_FOCUS,
                        args={"app_name": app_name},
                        depends_on=deps,
                        expected_postcondition=exe_hint,
                    )
                )
            return nodes

        return nodes

    def compile_clauses_offline(self, healed_utterance: str) -> List[DAGNode]:
        """Deterministic multi-clause DAG compiler used strictly when offline or `allow_llm=False`."""
        cleaned = (healed_utterance or "").strip()
        if not cleaned:
            return []
        low = cleaned.lower()

        target_browser = ""
        if "microsoft edge" in low or re.search(r"\bedge\b", low):
            target_browser = "edge"
        elif "chrome" in low:
            target_browser = "chrome"
        elif "firefox" in low:
            target_browser = "firefox"
        elif "brave" in low:
            target_browser = "brave"

        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(cleaned) if c and c.strip()]
        nodes: List[DAGNode] = []
        prev_id: Optional[int] = None
        next_id = 1
        in_browser = any(b in low for b in ("chrome", "edge", "firefox", "brave", "youtube", "google", "http", "tab"))

        for clause in clauses:
            built = self._compile_clause_to_nodes(
                clause,
                next_id,
                prev_id,
                context_browser=in_browser,
                target_browser=target_browser,
            )
            for node in built:
                # Merge adjacent "click <target>" + "type <text>" into single ballistic click_clear_and_write
                if (
                    nodes
                    and nodes[-1].tool_name == ToolName.SCREEN_CLICK_TARGET
                    and node.tool_name == ToolName.KEYBOARD_SHORTCUT_OR_TYPE
                    and str(node.args.get("mode", "")).lower() == "type"
                ):
                    prev_node = nodes.pop()
                    nodes.append(
                        DAGNode(
                            step_id=prev_node.step_id,
                            tool_name=ToolName.SCREEN_TYPE_TARGET,
                            args={
                                "target_text": str(prev_node.args.get("target_text", "")),
                                "text": str(node.args.get("text", "")),
                                "clear_first": True,
                                "submit_key": "enter",
                                "wait_timeout_sec": float(prev_node.args.get("wait_timeout_sec", 0.0) or 0.0),
                            },
                            depends_on=prev_node.depends_on,
                            expected_postcondition="text_typed",
                        )
                    )
                    prev_id = prev_node.step_id
                    next_id = prev_node.step_id + 1
                    continue
                nodes.append(node)
                prev_id = node.step_id
                next_id += 1
        return nodes

    def compile(self, raw_utterance: str, allow_llm: bool = True) -> UltronExecutionPlan:
        """
        Heals Whisper spelling typos without stripping words and compiles the full
        utterance into a strict `UltronExecutionPlan` DAG via `OmegaCortex` (when `allow_llm=True`)
        or deterministic offline DAG decomposition (when `allow_llm=False`).
        """
        healed = phonetic_corrector.heal(raw_utterance or "")

        # 1. Strict 1-3 word atomic reflex fast-path
        reflex = reflex_router.route_atomic(healed)
        if reflex is not None and reflex.tool_name in {t.value for t in ToolName}:
            node = DAGNode(
                step_id=1,
                tool_name=ToolName(reflex.tool_name),
                args=reflex.args or {},
                depends_on=[],
                expected_postcondition=reflex.intent,
            )
            reply = reflex.spoken_reply or _persona_confirm("On it, Ishu.", "On it right now, Ishu!")
            return UltronExecutionPlan(
                thought_trace=f"Atomic reflex matched '{reflex.intent}' in {reflex.latency_ms:.2f}ms.",
                spoken_response=reply,
                dag_nodes=[node],
            )

        # 2. When LLM is permitted, route the COMPLETE unstripped sentence through OmegaCortex
        if allow_llm:
            from brain.cognitive_cortex import omega_cortex

            brain_res = omega_cortex.think(healed, allow_llm=True, use_cache=True, allow_reflex=False)
            nodes = [
                DAGNode(
                    step_id=n.step_id,
                    tool_name=ToolName(n.tool_name),
                    args=dict(n.args),
                    depends_on=list(n.depends_on),
                    expected_postcondition=n.expected_postcondition,
                    timeout_sec=n.timeout_sec,
                )
                for n in brain_res.dag_nodes
            ]
            return UltronExecutionPlan(
                thought_trace=brain_res.internal_reasoning,
                spoken_response=brain_res.spoken_response,
                dag_nodes=nodes,
            )

        # 3. Offline / allow_llm=False deterministic multi-clause compilation
        nodes = self.compile_clauses_offline(healed)
        if nodes:
            confirm = _persona_confirm(
                f"Executing {len(nodes)}-step plan, Ishu.",
                f"Got it, Ishu—handling all {len(nodes)} steps now!",
            )
            return UltronExecutionPlan(
                thought_trace=f"Compiled '{healed}' into {len(nodes)} topological DAG node(s).",
                spoken_response=confirm,
                dag_nodes=nodes,
            )

        return UltronExecutionPlan(
            thought_trace="Handled as conversational voice interaction.",
            spoken_response=_persona_confirm("Ready when you are, Ishu.", "Right here with you, Ishu!"),
            dag_nodes=[],
        )


dag_planner = ConversationalDAGPlanner()
