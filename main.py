"""
Project Ultron v4.0 - Master Supervisor & System Orchestrator
Initializes all hardware governors, 5-layer security subsystems, dual-camera pipelines,
audio daemons, tactical HUD, and master autonomous agent loop.
"""

import sys
import gc
import re
import time
import signal
import logging
from logging.handlers import RotatingFileHandler
import threading
from typing import Optional
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from config.settings import settings
from config.persona import persona
from core.hardware_governor import hardware_governor
from core.storage_janitor import storage_janitor
from core.event_bus import event_bus
from core.state_machine import state_machine, AgentState
from core.audit_ledger import audit_ledger
from core.state_store import state_store
from core.task_manager import task_manager
from security.kill_switch import kill_switch
from audio.wake_word_daemon import wake_word_daemon
from audio.stt_whisper import whisper_stt
from audio.tts_ultron_voice import ultron_voice
from vision.dual_camera_manager import dual_camera_manager
from vision.hand_gesture_engine import hand_gesture_engine
from vision_gesture.gesture_controller import gesture_controller_manager
from voice.phonetic_corrector import phonetic_corrector
from agent.omni_orchestrator import omni_orchestrator
from agent.model_router import model_router
from agent.personal_assistant import personal_assistant
from ui.tactical_hud import TacticalHUD

# Configure structured logging with disk log file for silent pythonw.exe execution
log_dir = settings.DATA_ROOT / "runtime_cache"
log_dir.mkdir(parents=True, exist_ok=True)
log_file = log_dir / "ultron.log"

_main_log_handlers = [RotatingFileHandler(str(log_file), maxBytes=2 * 1024 * 1024, backupCount=2, encoding="utf-8")]
if sys.stdout is not None:
    _main_log_handlers.insert(0, logging.StreamHandler(sys.stdout))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s]: %(message)s",
    datefmt="%H:%M:%S",
    handlers=_main_log_handlers,
)
logger = logging.getLogger("Ultron.Master")


class UISignalBridge(QObject):
    """Thread-safe signal bridge for Qt GUI updates from background audio workers."""
    show_hud = Signal()
    hide_hud = Signal()
    minimize_hud = Signal()
    maximize_hud = Signal()

    # Convenience aliases
    show_hud_signal = show_hud
    hide_hud_signal = hide_hud
    minimize_hud_signal = minimize_hud
    maximize_hud_signal = maximize_hud


class UltronSupervisor:
    """Master supervisor managing lifecycles of all hardware, daemon threads, and UI."""

    def __init__(self) -> None:
        self.hud: Optional[TacticalHUD] = None
        self.app: Optional[QApplication] = None
        self.ui_bridge = UISignalBridge()
        self.is_running = False

    def wake_up_ultron(self, and_execute: str = "") -> None:
        """Awakens Ultron from SLEEP: displays HUD, starts camera, and vocalizes greeting."""
        logger.info("WAKING UP ULTRON from sleep mode...")
        if state_machine.is_aborted():
            state_machine.reset_abort()
        state_machine.transition_to(AgentState.STANDBY, reason="Vocal wake-up trigger")

        # 1. Show Tactical HUD on screen via thread-safe signal
        self.ui_bridge.show_hud.emit()
        if self.hud and self.hud.is_minimized:
            self.ui_bridge.maximize_hud.emit()

        # 2. Engage live screen observer (camera streams stay on-demand unless vision/gestures toggled)
        try:
            from automation.live_screen_observer import live_screen_observer

            live_screen_observer.start()
        except Exception as vis_err:
            logger.debug("LiveScreenObserver wake start skipped: %s", vis_err)

        # 3. Vocalize greeting in active persona
        wake_msg = persona.get_response("wake_up", "Hey Ishu! I'm online and ready.")
        event_bus.publish("ui/dialogue_update", {"user": "Wake up Ultron", "ultron": wake_msg}, source="main")
        ultron_voice.speak(wake_msg, block=False)

        if and_execute:
            time.sleep(0.5)
            self.execute_user_directive(and_execute)

    def sleep_ultron(self) -> None:
        """Puts Ultron to sleep: hides HUD, shuts down camera, evicts VRAM, and trims RAM."""
        logger.info("ENTERING ULTRON SLEEP MODE...")
        sleep_msg = persona.get_response("go_to_sleep", "Going to sleep, Ishu.")
        event_bus.publish("ui/dialogue_update", {"user": "Sleep Mode", "ultron": sleep_msg}, source="main")
        ultron_voice.speak(sleep_msg, block=False)

        # 1. Hide Tactical HUD via thread-safe signal
        self.ui_bridge.hide_hud.emit()

        # 2. Stop camera stream, live screen observer & gesture engine
        try:
            from automation.live_screen_observer import live_screen_observer

            live_screen_observer.stop()
        except Exception:
            pass
        hand_gesture_engine.stop_engine()
        try:
            gesture_controller_manager.stop()
        except Exception:
            pass
        dual_camera_manager.stop_streaming()

        # 3. Evict Ollama models from VRAM and trim RAM
        hardware_governor.unload_idle_ollama_models()
        hardware_governor.trim_working_set_ram()

        # 4. Set state to SLEEP
        state_machine.transition_to(AgentState.SLEEP, reason="Operator commanded sleep")
        logger.info("Ultron is now dormant in SLEEP mode. Listening only for 'Wake up Ultron'.")

    def execute_user_directive_async(self, directive_text: str) -> str:
        """Schedules `execute_user_directive` in parallel side-by-side on `task_manager`."""
        tid, _fut = omni_orchestrator.submit_directive_async(directive_text, origin_source="voice_stt")
        return tid

    def execute_user_directive(self, directive_text: str) -> None:
        """Runs the directive through the OmniOrchestrator."""
        if state_machine.is_aborted():
            state_machine.reset_abort()
        try:
            result = omni_orchestrator.execute_directive(directive_text, origin_source="voice_stt")
            if not result.success:
                ultron_voice.speak(f"Directive halted. {result.error or ''}", block=False)
            elif result.message and not ultron_voice.is_speaking:
                msg = result.message.strip()
                if msg and msg not in ("Directive executed to exact specification.", "Visual goal attained."):
                    event_bus.publish_sync(
                        topic="ui/dialogue_update",
                        payload={"user": directive_text, "ultron": msg},
                        source="main"
                    )
                    ultron_voice.speak(msg, block=False)
                elif msg == "Directive executed to exact specification.":
                    confirm_msg = persona.get_response("task_complete", "All done for you, Ishu.")
                    event_bus.publish_sync(
                        topic="ui/dialogue_update",
                        payload={"user": directive_text, "ultron": confirm_msg},
                        source="main"
                    )
                    ultron_voice.speak(confirm_msg, block=False)
        except Exception as exc:
            logger.error("Directive execution error: %s", exc)
            ultron_voice.speak("I encountered an internal exception processing your command.", block=False)
        finally:
            if not omni_orchestrator.is_busy() and state_machine.current_state in (AgentState.THINKING, AgentState.ACTING):
                state_machine.transition_to(AgentState.STANDBY, reason="Directive finished; returning to STANDBY")

    def handle_voice_utterance(self, audio_data, state_before=None) -> None:
        """Invoked when user finishes speaking into the microphone."""
        if state_machine.is_aborted():
            state_machine.reset_abort()

        if isinstance(audio_data, tuple):
            audio_data, state_before = audio_data[0], audio_data[1]

        logger.info("Processing voice utterance through Faster-Whisper...")
        raw_transcript = whisper_stt.transcribe_audio_array(audio_data)
        if not raw_transcript:
            state_store.update_audio(partial_transcript="")
            event_bus.publish("ui/live_caption", {"text": "", "is_final": True, "visible": False}, source="main")
            state_machine.transition_to(
                AgentState.SLEEP if (state_before == AgentState.SLEEP or state_machine.current_state == AgentState.SLEEP) else AgentState.STANDBY,
                reason="Empty transcription"
            )
            return

        # Heal phonetic STT typos immediately before routing ("crome"->"chrome", "serach"->"search", "yutube"->"youtube")
        transcript = phonetic_corrector.heal(raw_transcript)
        logger.info("Operator Directive Received (raw='%s' -> healed='%s')", raw_transcript, transcript)
        state_store.update_audio(partial_transcript=transcript, last_final_transcript=transcript)
        # Google-Voice-style caption: highlight finalized transcript in bright white briefly before command submission
        event_bus.publish("ui/live_caption", {"text": transcript, "is_final": True, "visible": True}, source="main")
        transcript_clean = transcript.strip().lower().rstrip(".?!,")

        # Voice Barge-In Wake-Phrase ("Ultron listen" / "Ai listen"): cancel active TTS & open fresh listening window
        listen_match = re.match(
            r"^(?:hey\s+)?(?:ultron|ai)\s*,?\s*listen(?:\s+(.*))?$|^listen\s*,?\s*(?:ultron|ai)(?:\s+(.*))?$",
            transcript_clean,
        )
        if listen_match:
            trailing_cmd = (listen_match.group(1) or listen_match.group(2) or "").strip(" ,.")
            ultron_voice.stop_playback_instant()
            omni_orchestrator.interrupt_speech_turn()
            if not trailing_cmd:
                logger.info("Wake barge-in '%s' -> stopping speech and switching straight to LISTENING.", transcript)
                wake_word_daemon.enter_active_listening_mode()
                return
            transcript = trailing_cmd
            transcript_clean = trailing_cmd.lower().rstrip(".?!,")
            event_bus.publish("ui/live_caption", {"text": transcript, "is_final": True, "visible": True}, source="main")

        # Helper to clear finalized live caption as soon as command is submitted for execution
        def _clear_live_caption() -> None:
            state_store.update_audio(partial_transcript="")
            event_bus.publish("ui/live_caption", {"text": "", "is_final": True, "visible": False}, source="main")

        # 0. Full-Duplex Multi-Task Speech Handling while tasks run side-by-side
        is_processing = omni_orchestrator.is_busy()
        parallel_spawn_only = False
        if is_processing:
            logger.info("Speech received while background task(s) active: '%s'", transcript_clean)

            # A1. Targeted task cancellation (e.g. "cancel task T-01" or "stop task 2")
            m_cancel_tid = re.search(r"\b(?:cancel|stop|kill)\s+task\s+(?:t-?)?(\d+)\b", transcript_clean)
            if m_cancel_tid:
                _clear_live_caption()
                tid = f"T-{int(m_cancel_tid.group(1)):02d}"
                ok_c = task_manager.cancel_task(tid)
                reply_c = f"Cancelled task {tid}, Ishu." if ok_c else f"Couldn't find active task {tid}, Ishu."
                event_bus.publish("ui/dialogue_update", {"user": transcript, "ultron": reply_c}, source="main")
                ultron_voice.speak(reply_c, block=False)
                return

            # A2. Explicit emergency vocal abort / kill all
            abort_phrases = ["stop all", "cancel all", "halt", "abort", "shut up", "never mind", "nevermind", "kill task", "kill all"]
            if transcript_clean in ("stop", "cancel") or any(ap in transcript_clean for ap in abort_phrases):
                _clear_live_caption()
                logger.warning("Vocal abort requested while processing: '%s'", transcript)
                omni_orchestrator.abort_active_directive()
                ultron_voice.stop_playback_instant()
                abort_reply = "All active directives halted immediately, Ishu."
                event_bus.publish("ui/dialogue_update", {"user": transcript, "ultron": abort_reply}, source="main")
                ultron_voice.speak(abort_reply, block=False)
                state_machine.transition_to(AgentState.STANDBY, reason="Vocal abort command")
                return

            # B. Live multi-task status / progress inquiry without stopping background jobs
            status_phrases = ["status", "what are you doing", "what are you processing", "what is happening", "progress", "update", "how long", "are you done", "what's going on", "what's up", "still there", "running tasks", "active tasks"]
            if any(sp in transcript_clean for sp in status_phrases):
                _clear_live_caption()
                if task_manager.active_count() > 0:
                    status_reply = task_manager.describe_active_tasks()
                else:
                    stat = omni_orchestrator.get_active_status()
                    status_reply = f"Hey Ishu, I'm currently working on {stat['goal']}. Elapsed time is {int(stat['elapsed_sec'])} seconds, and all neural pipelines are active."
                logger.info("Vocal multi-task status report provided: '%s'", status_reply)
                event_bus.publish("ui/dialogue_update", {"user": transcript, "ultron": status_reply}, source="main")
                ultron_voice.speak(status_reply, block=False)
                return

            # C. Non-Destructive Full-Duplex Barge-In: Silence ONLY active TTS speech & run new request side-by-side!
            logger.info("Full-duplex barge-in: silencing TTS and dispatching '%s' alongside running tasks.", transcript)
            omni_orchestrator.interrupt_speech_turn()
            parallel_spawn_only = True

        is_sleeping = (
            state_before == AgentState.SLEEP or
            state_machine.current_state == AgentState.SLEEP or
            (self.hud is not None and not self.hud.isVisible())
        )

        wake_phrases = [
            "wake up ultron", "ultron wake up", "wake up ai", "ai wake up",
            "wake up", "hey ultron", "hey ai", "ultron", "open ultron", "show ultron",
        ]
        is_wake_match = any(wp in transcript_clean for wp in wake_phrases) or bool(re.match(r"^(?:hey\s+)?ai\b", transcript_clean))

        # 1. Wake up if sleeping
        if is_sleeping:
            if not is_wake_match:
                _clear_live_caption()
                logger.debug("Speech ignored: Ultron is sleeping and transcript did not match wake phrase.")
                state_machine.transition_to(AgentState.SLEEP, reason="Ignored background speech while sleeping")
                return

            # Extract any command following wake-up phrase e.g. "Wake up Ultron, open notepad"
            directive_after_wake = transcript.strip().rstrip(".?!,")
            for wp in [
                "wake up ultron, and", "wake up ultron and", "wake up ultron,", "wake up ultron",
                "wake up ai, and", "wake up ai and", "wake up ai,", "wake up ai",
                "ultron wake up,", "ultron wake up", "open ultron,", "open ultron",
                "show ultron,", "show ultron",
                "wake up,", "wake up", "hey ultron,", "hey ultron", "hey ai,", "hey ai"
            ]:
                if directive_after_wake.lower().startswith(wp):
                    directive_after_wake = directive_after_wake[len(wp):].strip().lstrip(",").strip()
                    break

            _clear_live_caption()
            self.wake_up_ultron(and_execute=directive_after_wake)
            return

        # 2. Open / Maximize command while awake
        open_phrases = ["open ultron", "wake up ultron", "show ultron", "restore ultron", "unhide ultron", "maximize ultron", "wake up ai", "show ai"]
        if any(op in transcript_clean for op in open_phrases):
            _clear_live_caption()
            if self.hud and self.hud.is_minimized:
                self.ui_bridge.maximize_hud.emit()
            elif self.hud and not self.hud.isVisible():
                self.ui_bridge.show_hud.emit()
            ultron_voice.speak(persona.get_response("wake_up", "Hey Ishu! I'm online."), block=False)
            state_machine.transition_to(AgentState.STANDBY, reason="Interface opened via voice")
            return

        # 3. Sleep command check while awake (strict command phrases so questions like "why can't I sleep" never trigger sleep)
        sleep_phrases = (
            "go to sleep", "sleep ultron", "ultron sleep", "sleep ai", "ai sleep",
            "sleep mode", "enter sleep", "stand down", "hibernate"
        )
        if transcript_clean == "sleep" or any(sp in transcript_clean for sp in sleep_phrases):
            _clear_live_caption()
            self.sleep_ultron()
            return

        # 4. Minimize HUD to corner command (scoped strictly to HUD/self so browser/app minimize isn't hijacked)
        minimize_exact = {
            "minimize", "minimize yourself", "minimize ultron", "minimize ai",
            "minimize hud", "shrink", "shrink hud", "corner mode", "dock to corner", "dock"
        }
        if transcript_clean in minimize_exact or any(p in transcript_clean for p in ("minimize ultron", "minimize hud", "minimize yourself", "minimize ui", "dock to corner", "corner mode")):
            _clear_live_caption()
            self.ui_bridge.minimize_hud.emit()
            event_bus.publish("ui/minimize_hud", {"action": "minimize"}, source="main")
            ultron_voice.speak(persona.get_response("minimized", "Minimizing to the corner, Ishu."), block=False)
            state_machine.transition_to(AgentState.STANDBY, reason="Interface minimized")
            return

        # 5. Maximize / Return HUD from corner Orb mode command
        maximize_exact = {
            "maximize", "maximize yourself", "maximize ultron", "maximize ai", "maximize ui",
            "return ultron", "return ai", "return", "restore ui", "open ui",
            "maximize hud", "expand", "expand hud", "restore", "restore hud", "full size", "unfold"
        }
        if transcript_clean in maximize_exact or any(
            p in transcript_clean
            for p in ("maximize ultron", "maximize hud", "maximize ui", "maximize yourself", "restore ultron", "restore hud", "restore ui", "return ultron", "return ai")
        ):
            _clear_live_caption()
            self.ui_bridge.maximize_hud.emit()
            event_bus.publish("ui/maximize_hud", {"action": "maximize"}, source="main")
            ultron_voice.speak(persona.get_response("maximized", "Restored to full screen, Ishu."), block=False)
            state_machine.transition_to(AgentState.STANDBY, reason="Interface maximized")
            return

        # 6. Wake word only check while already awake
        if transcript_clean in ["ultron", "hey ultron", "hello ultron", "ok ultron", "ai", "hey ai", "hello ai", "ok ai"]:
            _clear_live_caption()
            ultron_voice.speak(persona.get_response("wake_acknowledged", "Listening, Ishu."), block=False)
            state_machine.transition_to(AgentState.LISTENING, reason="Awaiting directive")
            wake_word_daemon.is_recording_speech = True
            return

        # 7. Check for Voice / Persona Switch Directive ("change voice", "female voice", "switch to ai", etc.)
        voice_switch_phrases = [
            "change voice", "switch voice", "toggle voice",
            "female voice", "girl voice", "cute girl voice", "anime voice",
            "switch to girl", "switch to female", "switch to aiko", "switch to ai", "ai voice", "ai hoshino", "oshinoko",
            "male voice", "ultron voice", "switch to ultron"
        ]
        if any(vsp in transcript_clean for vsp in voice_switch_phrases):
            _clear_live_caption()
            if re.search(r"\b(?:female|girl|aiko|ai|hoshino|oshinoko|cute|anime)\b", transcript_clean):
                new_p = persona.set_persona("anime_girl")
            elif re.search(r"\b(?:male|ultron|robot|guy)\b", transcript_clean):
                new_p = persona.set_persona("ultron")
            else:
                new_p = persona.toggle_persona()

            ultron_voice.set_persona(new_p)
            event_bus.publish("ui/persona_switched", {"persona": new_p}, source="main")
            reply = persona.get_response("switch_to_girl" if new_p == "anime_girl" else "switch_to_ultron")
            event_bus.publish("ui/dialogue_update", {"user": transcript, "ultron": reply}, source="main")
            ultron_voice.speak(reply, block=False)
            state_machine.transition_to(AgentState.STANDBY, reason="Voice persona switched")
            return

        # 8. Check for Special Cache Purge Directive
        if "purge cache" in transcript_clean or "optimize memory" in transcript_clean:
            _clear_live_caption()
            savings = storage_janitor.purge_cache_and_optimize()
            ultron_voice.speak(persona.get_response("cache_purged", "Memory buffers purged, Ishu."), block=False)
            state_machine.transition_to(AgentState.STANDBY, reason="Cache purge executed")
            return

        # Preserve complete sentence & trailing question mark ('?') for Omega-Cortex Brain
        clean_goal = transcript.strip()
        for prefix in ["hey ultron,", "hey ultron", "ultron,", "hey ai,", "hey ai", "ok ai,"]:
            if clean_goal.lower().startswith(prefix) and len(clean_goal) > len(prefix) + 1:
                clean_goal = clean_goal[len(prefix):].strip().lstrip(",").strip()
                break

        if not clean_goal:
            _clear_live_caption()
            state_machine.transition_to(AgentState.STANDBY, reason="Empty goal after wake word")
            return

        # Execute Directive via OmniOrchestrator (run side-by-side when background tasks already active)
        _clear_live_caption()
        if parallel_spawn_only:
            self.execute_user_directive_async(clean_goal)
        else:
            self.execute_user_directive(clean_goal)

    def start_all_subsystems(self, start_as_dormant: bool = False) -> None:
        """Launches all threads, hardware affinities, and event loops in sequence."""
        logger.info("=== Booting Project Ultron v4.0 (ASUS TUF A15 Architecture) ===")

        # 1. Hardware Optimization & NVML VRAM Guard
        hardware_governor.optimize_process_priority()
        hardware_governor.start_background_watchdog()
        try:
            from core.vram_guard import vram_guard
            vram_guard.start()
        except Exception as exc:
            logger.debug("VRAMGuard start note: %s", exc)

        # 2. Storage Janitor (5.0 GB SSD Quota)
        storage_janitor.start_background_janitor()

        # 3. Priority EventBus
        event_bus.start_dispatcher()
        event_bus.subscribe("ui/show_hud", lambda p: self.ui_bridge.show_hud.emit())
        event_bus.subscribe("ui/hide_hud", lambda p: self.ui_bridge.hide_hud.emit())
        event_bus.subscribe("ui/minimize_hud", lambda p: self.ui_bridge.minimize_hud.emit())
        event_bus.subscribe("ui/maximize_hud", lambda p: self.ui_bridge.maximize_hud.emit())

        # 4. Security Kill-Switch Listeners
        kill_switch.start_listeners()

        # 5. Continuous Live Screen Observer (camera & hand gestures start on-demand to save ~7% CPU & 200MB RAM when idle)
        if not start_as_dormant:
            try:
                from automation.live_screen_observer import live_screen_observer

                live_screen_observer.start()
            except Exception as vis_err:
                logger.debug("LiveScreenObserver startup deferred: %s", vis_err)

        # 6. Audio Ring-Buffer & Wake-Word Daemon (Always-On Listener)
        wake_word_daemon.start_daemon(on_utterance=self.handle_voice_utterance)

        # 6b. Non-blocking Neural Voice & HTTP/2 Pool Warmup (eliminates cold-start latency on first turn)
        def _warmup_voice_pipeline() -> None:
            from brain.model_arbitrator import model_arbitrator
            for warm_fn in (
                model_arbitrator.prewarm_connections,
                wake_word_daemon.prewarm_vad,
                whisper_stt.prewarm,
                ultron_voice.prewarm,
                model_router.prewarm,
            ):
                try:
                    warm_fn()
                except Exception as exc:
                    logger.debug("Voice warmup step skipped: %s", exc)
            try:
                hardware_governor.trim_working_set_ram(force=True)
            except Exception:
                pass

        threading.Thread(target=_warmup_voice_pipeline, name="VoicePipelineWarmup", daemon=True).start()

        # 6c. Proactive Daily Personal Assistant Monitor (Reminders & Timers)
        personal_assistant.start_monitor(on_due_callback=self._on_reminder_due)

        # 6d. HYPERION-CORE Event-Driven OS Hooks & Proactive Sentinel
        try:
            from automation.win_event_interceptor import win_event_interceptor
            from agent.proactive_sentinel import proactive_sentinel

            win_event_interceptor.start()
            proactive_sentinel.start()
        except Exception as exc:
            logger.debug("Hyperion sentinel/winevent startup note: %s", exc)

        # 7. Audit Genesis Verification
        audit_ledger.record_entry("BOOT_COMPLETE", "main.py", 0, {"version": "4.0", "dormant": start_as_dormant})

        if start_as_dormant:
            state_machine.transition_to(AgentState.SLEEP, reason="Background dormant start")
            hardware_governor.trim_working_set_ram()
            logger.info("Ultron initialized in background SLEEP mode. Awaiting 'Wake up Ultron' vocal trigger.")
        else:
            state_machine.transition_to(AgentState.STANDBY, reason="System Booted Successfully")
            ultron_voice.speak(persona.RESPONSES["boot_complete"], block=False)

        self.is_running = True
        logger.info("All Ultron subsystems synchronized.")

    def shutdown(self) -> None:
        """Gracefully and deterministically terminates all hardware and threads."""
        if not self.is_running:
            return
        logger.info("Initiating Ultron clean shutdown sequence...")
        self.is_running = False

        # Stop audio and vocalization
        personal_assistant.stop_monitor()
        ultron_voice.stop_playback_instant()
        wake_word_daemon.stop_daemon()

        # Stop gesture engine, screen vision, live observer, and camera
        try:
            from automation.live_screen_observer import live_screen_observer

            live_screen_observer.stop()
        except Exception:
            pass
        try:
            from vision.live_screen_vision import live_screen_vision
            live_screen_vision.stop()
        except Exception:
            pass
        hand_gesture_engine.stop_engine()
        try:
            gesture_controller_manager.stop()
        except Exception:
            pass
        dual_camera_manager.stop_streaming()

        # Stop parallel tasks, kill switch listeners & release physical inputs
        task_manager.shutdown()
        kill_switch.stop_listeners()
        kill_switch.release_all_physical_inputs()

        # Stop background storage and hardware watchdogs
        storage_janitor.stop_background_janitor()
        hardware_governor.stop_background_watchdog()
        try:
            from core.vram_guard import vram_guard
            vram_guard.stop()
        except Exception:
            pass

        # Stop EventBus & close persistent HTTP/2 pools
        try:
            from agent.proactive_sentinel import proactive_sentinel
            from automation.win_event_interceptor import win_event_interceptor
            from audio.predictive_prewarmer import predictive_prewarmer
            from vision_gesture.deictic_resolver import deictic_spatial_buffer
            from agent.blender_visual_critic import blender_telemetry_bridge
            from brain.aether_memory_graph import aether_memory_graph

            proactive_sentinel.stop()
            win_event_interceptor.stop()
            predictive_prewarmer.shutdown()
            deictic_spatial_buffer.close()
            blender_telemetry_bridge.close()
            aether_memory_graph.close()
        except Exception:
            pass
        event_bus.stop_dispatcher()
        try:
            from brain.model_arbitrator import model_arbitrator
            model_arbitrator.close_http_pools()
        except Exception:
            pass

        # Final working-set trim
        hardware_governor.trim_working_set_ram()
        logger.info("Project Ultron v4.0 shutdown complete.")

    def _on_reminder_due(self, reminder_msg: str) -> None:
        """Speaks due personal assistant reminders & countdown timers proactively."""
        spoken = f"Hey Ishu, reminder: {reminder_msg}."
        event_bus.publish("ui/dialogue_update", {"user": "", "ultron": spoken}, source="personal_assistant")
        ultron_voice.speak(spoken, block=False)


def main() -> None:
    dormant_mode = any(arg in sys.argv for arg in ["--dormant", "--sleep", "--startup", "-s"])
    supervisor = UltronSupervisor()

    # Register OS Signal Handlers
    def sig_handler(sig, frame):
        logger.info("Termination signal received.")
        supervisor.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    # Initialize PySide6 Application for Tactical HUD with main-thread-only cyclic GC safety
    gc.disable()
    app = QApplication.instance()
    if not app:
        app = QApplication(sys.argv)

    supervisor.app = app
    supervisor.hud = TacticalHUD()
    from PySide6.QtCore import QTimer
    _hud_gc_timer = QTimer(supervisor.hud)
    _hud_gc_timer.timeout.connect(lambda: gc.collect())
    _hud_gc_timer.start(15000)

    # Connect thread-safe UI signals to HUD methods on main thread
    supervisor.ui_bridge.show_hud.connect(supervisor.hud.show)
    supervisor.ui_bridge.hide_hud.connect(supervisor.hud.hide)
    supervisor.ui_bridge.minimize_hud.connect(supervisor.hud.animate_to_minimized)
    supervisor.ui_bridge.maximize_hud.connect(supervisor.hud.animate_to_maximized)

    if not dormant_mode:
        supervisor.hud.show()
    else:
        supervisor.hud.hide()

    # Start all background subsystems
    supervisor.start_all_subsystems(start_as_dormant=dormant_mode)

    # Enter Qt Event Loop
    try:
        sys.exit(app.exec())
    except KeyboardInterrupt:
        supervisor.shutdown()


if __name__ == "__main__":
    main()
