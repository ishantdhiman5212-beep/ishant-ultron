"""
Comprehensive Verification Suite for Project Ultron v4.0:
- Hybrid ONNX Silero VAD & Adaptive Noise-Floor Calibration
- True Full-Duplex Vocal Barge-In (including zero post-tail buffer loss!)
- Token-to-Spoken-Clause Streaming + Abort Cancellation
- Free-Tier ElevenLabs Credit Conservation, Reserve Floor, & 401/402/429 Cooldown
- Persistent SSD WAV Cache & Local Offline Kokoro-82M Neural TTS
- Personal Assistant Engine (Timers, Reminders, Tasks, Notes, Briefings)
"""

import os
import sys
import time
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import settings
from config.persona import persona
from core.state_machine import state_machine, AgentState
from audio.wake_word_daemon import wake_word_daemon
from audio.stt_whisper import whisper_stt, HALLUCINATION_PHRASES
from audio.tts_ultron_voice import ultron_voice
from agent.model_router import model_router
from agent.emotion_engine import emotion_engine
from agent.personal_assistant import PersonalAssistantEngine
from agent.omni_orchestrator import omni_orchestrator


class TestFullDuplexVoiceAndAssistant(unittest.TestCase):
    """Verifies real-time full-duplex voice, credit safety, and personal assistant workflows."""

    def setUp(self):
        persona.set_persona("ultron")
        state_machine.reset_abort()
        state_machine.transition_to(AgentState.STANDBY, reason="Test setup")
        ultron_voice.stop_playback_instant()
        ultron_voice.set_tts_mode(settings.TTS_MODE)
        wake_word_daemon.is_muted = False
        wake_word_daemon.is_recording_speech = False
        wake_word_daemon.speech_buffer.clear()
        wake_word_daemon.preroll_buffer.clear()
        wake_word_daemon._barge_in_streak = 0
        wake_word_daemon._barge_in_chunks.clear()
        wake_word_daemon.silence_frames_count = 0
        wake_word_daemon.speech_active_frames = 0

    def tearDown(self):
        wake_word_daemon._stop_event.set()
        ultron_voice.stop_playback_instant()
        persona.set_persona("ultron")
        state_machine.reset_abort()
        state_machine.transition_to(AgentState.STANDBY, reason="Test teardown")

    def test_01_silero_vad_and_noise_floor(self):
        """Verify ONNX Silero VAD warms up, tracks quiet floor, and accepts speech/synthetic tones."""
        ok = wake_word_daemon.prewarm_vad()
        self.assertTrue(ok, "ONNX Silero VAD should warm up cleanly from faster_whisper")

        quiet_chunk = np.zeros(1280, dtype=np.float32)
        is_sp_q, prob_q = wake_word_daemon._compute_speech_probability(quiet_chunk, 0.0)
        self.assertFalse(is_sp_q)
        self.assertEqual(prob_q, 0.0)

        synth_chunk = np.ones(1280, dtype=np.float32) * 0.03
        is_sp_s, prob_s = wake_word_daemon._compute_speech_probability(synth_chunk, 0.03)
        self.assertTrue(is_sp_s)
        self.assertGreaterEqual(prob_s, 0.85)
        print("[PASS] Silero hybrid VAD & adaptive noise floor verified.")

    def test_02_full_duplex_barge_in_captures_interruption(self):
        """Verify speaking over AI playback aborts TTS instantly and retains all interruption chunks."""
        dispatched = []
        done_evt = threading.Event()

        def on_utt(audio, state_before):
            dispatched.append((audio, state_before))
            done_evt.set()

        orig_cb = wake_word_daemon.utterance_callback
        wake_word_daemon.utterance_callback = on_utt
        try:
            with patch.object(wake_word_daemon, "_compute_speech_probability", return_value=(True, 0.88)):
                # Simulate AI actively speaking while user barges in with strong voice
                ultron_voice.is_speaking = True
                wake_word_daemon._stop_event.clear()
                worker = threading.Thread(target=wake_word_daemon._processing_loop, daemon=True)
                worker.start()

                loud_chunk = np.ones(1280, dtype=np.float32) * 0.05
                for _ in range(5):
                    wake_word_daemon.audio_queue.put(loud_chunk.copy())
                time.sleep(0.08)

                # Barge-in must halt playback AND keep recording without tripping emergency kill-switch!
                self.assertFalse(ultron_voice.is_speaking)
                self.assertFalse(state_machine.is_aborted())
                self.assertEqual(state_machine.current_state, AgentState.LISTENING)
                self.assertTrue(wake_word_daemon.is_recording_speech)
                self.assertGreaterEqual(len(wake_word_daemon.speech_buffer), 4)

                # Feed sustained silence (>1.44s) to complete the barge-in utterance cleanly
                wake_word_daemon._compute_speech_probability = lambda c, r: (False, 0.0)
                silence_chunk = np.zeros(1280, dtype=np.float32)
                for _ in range(19):
                    wake_word_daemon.audio_queue.put(silence_chunk.copy())

                self.assertTrue(done_evt.wait(timeout=2.0), "Barge-in utterance did not finish dispatching")
                self.assertEqual(len(dispatched), 1)
                self.assertGreaterEqual(len(dispatched[0][0]), 1280 * 5)

                wake_word_daemon._stop_event.set()
                worker.join(timeout=1.0)
        finally:
            wake_word_daemon.utterance_callback = orig_cb
        print("[PASS] Full-duplex vocal barge-in + zero post-tail buffer loss verified.")

    def test_03_whisper_silence_and_hallucination_guards(self):
        """Verify silence rejection and hallucination phrases without invoking live audio."""
        self.assertEqual(whisper_stt.transcribe_audio_array(np.zeros(1600, dtype=np.float32)), "")
        self.assertIn("thanks for watching", HALLUCINATION_PHRASES)
        print("[PASS] Whisper silence guard & hallucination filter verified.")

    def test_04_token_to_clause_and_stream_abort(self):
        """Verify token streaming avoids splitting abbreviations/numbers and honors abort_event."""
        tokens = ["U.S. ", "v4.0 ", "costs ", "1,000 ", "credits! ", "Wait—", "let's ", "keep ", "going ", "fast."]
        clauses = list(model_router._iter_spoken_clauses(iter(tokens)))
        joined = " ".join(clauses)
        self.assertIn("U.S.", joined)
        self.assertIn("1,000", joined)
        self.assertGreaterEqual(len(clauses), 2, f"Expected multi-clause streaming split, got {clauses}")
        self.assertNotIn("*", "".join(list(model_router._iter_spoken_clauses(iter(["**Hello** ", "`Ishu`!"])))))

        abort_evt = threading.Event()
        with patch.object(model_router, "fast_voice_mode", "cloud"), \
             patch.object(model_router, "gemini_key", "fake-key"), \
             patch.object(model_router, "stream_gemini_tokens", return_value=iter(["First sentence here. ", "Second sentence here."])):
            abort_evt.set()
            aborted_out = list(model_router.stream_brain("Explain neural streaming architecture", abort_event=abort_evt))
            self.assertEqual(aborted_out, [])
        print("[PASS] Clause boundary segmentation & immediate stream abort verified.")

    def test_05_elevenlabs_free_tier_credit_guard_and_cooldown(self):
        """Verify strict ElevenLabs credit conservation, reserve floor, and 402/429 cooldown."""
        # Test runtime auto-blocks ElevenLabs by default
        self.assertFalse(ultron_voice._should_use_elevenlabs("Hey Ishu!"))

        with patch.object(ultron_voice, "_is_test_runtime", return_value=False), \
             patch.object(settings, "ELEVENLABS_API_KEY", "fake-el-key"):
            ultron_voice._el_exhausted_until = 0.0
            ultron_voice._el_remaining_credits = 3500

            # Ultron stays strictly on signature Edge-TTS ChristopherNeural + Metallic DSP (0 paid credits!)
            persona.set_persona("ultron")
            self.assertFalse(ultron_voice._should_use_elevenlabs("Hey Ishu!"))

            # Switch to Ai (uses ElevenLabs Jessica when credits allow)
            persona.set_persona("anime_girl")

            # 1. free_unlimited always blocks ElevenLabs
            ultron_voice.set_tts_mode("free_unlimited")
            self.assertFalse(ultron_voice._should_use_elevenlabs("Hey Ishu!"))

            # 2. smart_hybrid allows emotional dialogue under char cap while skipping routine/long
            ultron_voice.set_tts_mode("smart_hybrid")
            emotion_engine.set_emotion("happy", 0.75, "Test", is_anime=True)
            self.assertTrue(ultron_voice._should_use_elevenlabs("Hey Ishu, great to see you!"))
            self.assertFalse(ultron_voice._should_use_elevenlabs("Reminder scheduled for 07:30 PM, Ishu."))
            self.assertFalse(ultron_voice._should_use_elevenlabs("A" * 500))

            # 3. Auto-protects when balance hits reserve floor
            ultron_voice._el_remaining_credits = 200
            self.assertFalse(ultron_voice._should_use_elevenlabs("Hey Ishu!"))

            # 4. 402 quota exceeded enters 30m instant bypass cooldown
            ultron_voice._el_remaining_credits = 3500
            ultron_voice._record_elevenlabs_response(402, "quota_exceeded", 20)
            self.assertGreater(ultron_voice._el_exhausted_until, time.time() + 1000.0)
            self.assertFalse(ultron_voice._should_use_elevenlabs("Hey Ishu!"))
        print("[PASS] ElevenLabs free-tier credit guard & instant cooldown verified.")

    def test_06_persistent_disk_wav_cache_and_kokoro(self):
        """Verify SSD WAV cache round-trip and offline Kokoro-82M neural synthesis in DDR5 RAM."""
        tmp_dir = Path(tempfile.mkdtemp(prefix="ultron_tts_cache_"))
        try:
            with patch.object(ultron_voice, "_disk_cache_dir", tmp_dir):
                ultron_voice._pcm_cache.clear()
                sample_pcm = (np.sin(2 * np.pi * 440.0 * np.linspace(0, 0.25, 6000)) * 0.2).astype(np.float32)
                phrase = "__unit_test_persistent_cache_phrase__"
                ultron_voice._cache_store(phrase, 24000, sample_pcm)

                # Clear RAM cache to force SSD WAV reload
                ultron_voice._pcm_cache.clear()
                loaded = ultron_voice._cache_lookup(phrase)
                self.assertIsNotNone(loaded)
                sr_loaded, pcm_loaded = loaded
                self.assertEqual(sr_loaded, 24000)
                self.assertEqual(len(pcm_loaded), len(sample_pcm))
                self.assertEqual(ultron_voice.last_engine_used, "cache")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        # Verify Offline Kokoro-82M ONNX Neural TTS for both Ultron and Ai
        ultron_voice._abort_playback_event.clear()
        with ultron_voice._epoch_lock:
            ep = ultron_voice._speech_epoch
        persona.set_persona("ultron")
        sr_u, pcm_u = ultron_voice._synthesize_kokoro_pcm("Ready, Ishu.", ep)
        self.assertEqual(sr_u, 24000)
        self.assertIsNotNone(pcm_u)
        self.assertGreater(len(pcm_u), 4000)

        persona.set_persona("anime_girl")
        sr_a, pcm_a = ultron_voice._synthesize_kokoro_pcm("Hey Ishu!", ep)
        self.assertEqual(sr_a, 24000)
        self.assertIsNotNone(pcm_a)
        self.assertGreater(len(pcm_a), 4000)
        print("[PASS] Persistent disk WAV cache & dual-persona Kokoro-82M neural TTS verified.")

    def test_07_voice_stream_session_pipeline_and_abort(self):
        """Verify pipelined VoiceStreamSession synthesizes/plays clauses and aborts via epoch."""
        played_chunks = []

        def fake_synth(txt, ep):
            return 24000, np.ones(1200, dtype=np.float32) * 0.05

        def fake_play(pcm, sr, ep):
            played_chunks.append(len(pcm))

        with patch.object(ultron_voice, "_synthesize_clause_pcm", side_effect=fake_synth), \
             patch.object(ultron_voice, "_play_pcm_buffer", side_effect=fake_play):
            sess = ultron_voice.begin_stream_session()
            sess.push("First clause ready.")
            sess.push("Second clause ready.")
            sess.finish(block=True)

        self.assertEqual(len(played_chunks), 2)
        self.assertFalse(ultron_voice.is_speaking)
        self.assertLess(time.time() - ultron_voice.last_speech_time, 1.0)
        print("[PASS] Pipelined VoiceStreamSession verified.")

    def test_08_personal_assistant_workflows_and_voice_commands(self):
        """Verify isolated SQLite Personal Assistant timers, reminders, tasks, notes, briefings & orchestrator hooks."""
        tmp_dir = Path(tempfile.mkdtemp(prefix="ultron_pa_test_"))
        try:
            pa = object.__new__(PersonalAssistantEngine)
            pa._initialized = False
            pa.db_path = tmp_dir / "pa_test.db"
            pa._db_lock = threading.Lock()
            pa._stop_event = threading.Event()
            pa._monitor_thread = None
            pa._on_due_callback = None
            pa._init_db()
            pa._initialized = True

            # Case preservation & trailing punctuation test on reminder
            r_msg = pa.parse_and_execute("Remind me in 10 minutes to call Rohan.")
            self.assertIn("call Rohan", r_msg)
            rems = pa.list_pending_reminders()
            self.assertEqual(rems[0]["message"], "call Rohan")

            # Timer & Tasks & Personal Notes
            t_msg = pa.parse_and_execute("Set a timer for 2 seconds for tea.")
            self.assertIn("2 seconds", t_msg)
            pa.parse_and_execute("Add task finish physics notes")
            self.assertIn("finish physics notes", pa.parse_and_execute("show my tasks"))
            done_msg = pa.parse_and_execute("complete physics notes")
            self.assertIn("completed", done_msg.lower())
            note_msg = pa.parse_and_execute("Remember that my exam is Friday.")
            self.assertIn("exam is Friday", note_msg)

            brief = pa.parse_and_execute("daily briefing")
            self.assertIn("2 upcoming reminders", brief)
            self.assertIn("call Rohan", pa.parse_and_execute("show my reminders"))

            # Due claim test
            due_now = pa.pop_due_reminders(now_ts=time.time() + 10.0)
            self.assertTrue(any("tea" in m for m in due_now))
            self.assertEqual(pa.pop_due_reminders(now_ts=time.time() + 10.0), [])
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        # Voice mode switch via omni_orchestrator
        with patch.object(ultron_voice, "speak"):
            res = omni_orchestrator.execute_directive("use free voice", origin_source="voice_stt")
            self.assertTrue(res.success)
            self.assertEqual(ultron_voice.tts_mode, "free_unlimited")
        print("[PASS] Personal assistant persistence & voice budget orchestrator commands verified.")

    def test_09_unified_routing_blender_screen_vision_and_compound(self):
        """Verify unified DAGPlanner + OmniOrchestrator routing (Blender, universal apps, 3-step chains, QA)."""
        from agent.dag_planner import dag_planner

        non_conv = [
            "Refine the 3D model in Blender to look more real",
            "use telegram to send hello",
            "pc health",
            "set brightness to 70",
            "purge cache and optimize memory",
            "what is on my screen",
        ]
        for cmd in non_conv:
            self.assertFalse(
                omni_orchestrator._is_conversational_directive(cmd),
                f"Action directive '{cmd}' must NOT be swallowed by conversational fast-path",
            )

        self.assertTrue(omni_orchestrator._is_conversational_directive("What is the distance to Mars?"))
        self.assertTrue(omni_orchestrator._is_conversational_directive("Calculate 15 * 8"))

        steps = dag_planner._split_compound_directive("open notepad and type hello then save it")
        self.assertEqual(len(steps), 3)
        self.assertEqual(steps, ["open notepad", "type hello", "save it"])
        print("[PASS] Unified routing & multi-step DAG compound planning verified.")

    def test_10_screen_vision_qa_and_privacy_gate(self):
        """Verify multimodal screen Q&A respects banking/secret privacy windows and answers screen queries."""
        with patch.object(ultron_voice, "speak"), \
             patch("control.win32_kernel.win32_kernel.get_foreground_window_info", return_value={"hwnd": 1, "title": "Login - Chase Bank"}):
            res_priv = omni_orchestrator.execute_directive("What is on my screen right now?", origin_source="voice_stt")
            self.assertFalse(res_priv.success)
            self.assertEqual(res_priv.error, "PRIVACY_REDACTED")

        fake_img = Path(tempfile.gettempdir()) / "ultron_fake_screen.webp"
        fake_img.write_bytes(b"fake")
        try:
            with patch.object(ultron_voice, "speak"), \
                 patch("control.win32_kernel.win32_kernel.get_foreground_window_info", return_value={"hwnd": 2, "title": "Visual Studio Code"}), \
                 patch("vision.screen_grabber.screen_grabber.capture_screen_to_disk", return_value=(fake_img, 123)), \
                 patch("agent.model_router.model_router.query_brain_with_image", return_value="You have Visual Studio Code open with main.py active, Ishu."):
                res_vis = omni_orchestrator.execute_directive("Look at my screen and tell me what's open", origin_source="voice_stt")
                self.assertTrue(res_vis.success)
                self.assertIn("Visual Studio Code", res_vis.message)
        finally:
            fake_img.unlink(missing_ok=True)
        print("[PASS] Multimodal Screen Vision Q&A + Privacy Redactor verified.")

    def test_11_cross_session_dialogue_persistence_and_focus_mode(self):
        """Verify cross-session dialogue history SQLite persistence plus Focus Mode & reminder cancellation."""
        from core.episodic_memory import EpisodicMemory

        tmp_dir = Path(tempfile.mkdtemp(prefix="ultron_em_test_"))
        try:
            em = object.__new__(EpisodicMemory)
            em._initialized = False
            em.db_path = tmp_dir / "em_test.db"
            em._db_lock = threading.Lock()
            em._init_db()
            em._initialized = True

            em.record_dialogue_turn("USER", "I am building a turbine in Blender.")
            em.record_dialogue_turn("CORE", "Got it, Ishu—let's design the turbine rotor next.")
            turns = em.get_recent_dialogue_turns(limit=4)
            self.assertEqual(len(turns), 2)
            self.assertEqual(turns[0]["speaker"], "USER")
            self.assertIn("turbine", turns[1]["text"])

            pa = object.__new__(PersonalAssistantEngine)
            pa._initialized = False
            pa.db_path = tmp_dir / "pa_focus.db"
            pa._db_lock = threading.Lock()
            pa._stop_event = threading.Event()
            pa._monitor_thread = None
            pa._on_due_callback = None
            pa._init_db()
            pa._initialized = True

            f_msg = pa.parse_and_execute("start focus mode for 25 minutes")
            self.assertIn("Deep focus session started for 25 minutes", f_msg)
            c_msg = pa.parse_and_execute("cancel all reminders")
            self.assertIn("Cleared 1 pending reminder", c_msg)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        print("[PASS] Cross-session dialogue persistence, focus mode, and reminder cancel verified.")

    def test_12_orchestrator_bugfixes_and_health_report(self):
        """Verify fixed pyautogui fallback, full-token dynamic code synthesis, and PC health report."""
        from control.laptop_controller import laptop_controller

        with patch.object(ultron_voice, "speak"), \
             patch("control.laptop_controller.laptop_controller.mouse_move", return_value=(True, "Moved mouse, Ishu.")):
            res_move = omni_orchestrator.execute_directive("move mouse", origin_source="voice_stt")
            self.assertTrue(res_move.success)

        captured_kw = {}

        def fake_gemini(prompt, image_path=None, system_instruction=None, max_tokens=None, concise=True, extra_images=None):
            captured_kw["max_tokens"] = max_tokens
            captured_kw["concise"] = concise
            return "```python\nprint('ok')\n```"

        with patch.object(model_router, "gemini_key", "fake"), \
             patch.object(model_router, "query_gemini_multimodal", side_effect=fake_gemini):
            code = model_router.synthesize_dynamic_code("sort a csv file")
            self.assertEqual(captured_kw["max_tokens"], 2048)
            self.assertFalse(captured_kw["concise"])
            self.assertEqual(code, "print('ok')")

        ok_h, msg_h = laptop_controller.get_system_health_report()
        self.assertTrue(ok_h)
        self.assertIn("DDR5 RAM", msg_h)
        print("[PASS] Runtime bugfixes & live PC health report verified.")

    def test_13_restored_ultron_and_ai_clarity_and_stateful_dsp(self):
        """Verify original signature Ultron/Ai voice profiles, pure Ai clarity, and click-free stateful streaming DSP."""
        persona.set_persona("ultron")
        u_prof = persona.get_active_dsp_profile()
        self.assertEqual(u_prof.get("voice_model"), "en-US-ChristopherNeural")
        self.assertEqual(u_prof.get("pitch"), "-14Hz")
        self.assertNotIn("elevenlabs_voice_id", u_prof)

        # Verify chunked stateful metallic DSP matches continuous DSP with zero boundary clicks
        sr = 24000
        tone = (np.sin(2.0 * np.pi * 180.0 * np.linspace(0, 0.5, sr // 2)) * 0.4).astype(np.float32)
        y_full = ultron_voice.apply_metallic_dsp(tone, sr)
        stream_dsp = ultron_voice._create_stream_dsp(sr)
        y_chunked = np.concatenate([stream_dsp(tone[i:i + 576]) for i in range(0, len(tone), 576)])
        self.assertLess(float(np.max(np.abs(y_full - y_chunked))), 1e-5)

        # Verify Ai mode uses alluring yet cute 18yo voice (AvaNeural +6Hz, -1% / Jessica) with pure passthrough clarity
        persona.set_persona("anime_girl")
        a_prof = persona.get_active_dsp_profile()
        self.assertEqual(a_prof.get("voice_model"), "en-US-AvaNeural")
        self.assertEqual(a_prof.get("pitch"), "+6Hz")
        self.assertEqual(a_prof.get("elevenlabs_voice_id"), "cgSgspJ2msm6clMCkdW9")
        y_ai = ultron_voice.apply_dsp(tone, sr)
        self.assertLess(float(np.max(np.abs(tone - y_ai))), 1e-6)

        # Regression test: PyAV planar int16 (s16p) frame (1, 576) MUST normalize to [-1.0, 1.0], NEVER unscaled int16
        class _FakeFmt:
            is_planar = True
        class _FakeLayout:
            channels = (0,)
        class _FakeFrame:
            format = _FakeFmt()
            layout = _FakeLayout()
            def to_ndarray(self):
                return (np.sin(np.linspace(0, 4 * np.pi, 576)) * 18000.0).astype(np.int16).reshape(1, 576)

        norm_pcm = ultron_voice._pyav_frame_to_float32_mono(_FakeFrame())
        self.assertEqual(norm_pcm.shape, (576,))
        self.assertLessEqual(float(np.max(np.abs(norm_pcm))), 0.60)
        self.assertGreater(float(np.max(np.abs(norm_pcm))), 0.45)

        # Verify native output resampler & ring-player continuous 24k -> 44.1kHz output has zero NaN/clipping
        from audio.tts_ultron_voice import _StreamingRingPlayer
        ring = _StreamingRingPlayer(ultron_voice, src_sr=24000, epoch=ultron_voice._speech_epoch, prebuffer_ms=100)
        res_chunks = [ring._resample_continuous(tone[i:i + 576]) for i in range(0, len(tone), 576)]
        res_full = np.concatenate(res_chunks)
        self.assertGreater(len(res_full), int(len(tone) * 1.7))
        self.assertTrue(np.all(np.isfinite(res_full)))
        self.assertLessEqual(float(np.max(np.abs(res_full))), 0.96)
        print("[PASS] Restored Ultron & cute 18yo Ai voices, normalized PyAV decoding, and zero-crackle DSP verified.")

    def test_14_advanced_brain_and_command_guards(self):
        """Verify dynamic complexity cloud tiering, user fact learning, question routing guards, and clean Ai replies."""
        from agent.model_router import model_router
        from agent.dag_planner import dag_planner
        from core.episodic_memory import episodic_memory
        from agent.in_ram_cortex import in_ram_cortex

        # 1. Dynamic cloud tiering chooses flagship gemini-3.5-flash for complex reasoning & lite for fast casual queries
        deep_cands = model_router._select_cloud_candidates("Explain step by step how asyncio event loop scheduling works in detail")
        self.assertEqual(deep_cands[0], "gemini-3.5-flash")
        fast_cands = model_router._select_cloud_candidates("hey there")
        self.assertEqual(fast_cands[0], "gemini-3.5-flash-lite")

        # 2. Conversational questions containing words like 'run' or 'start' stay CONVERSATIONAL
        self.assertTrue(dag_planner.is_conversational_intent("Should I start learning Rust this year?"))
        self.assertTrue(dag_planner.is_conversational_intent("Can you explain how to run Python async tasks?"))

        # 3. Durable user fact extraction into episodic_memory + enriched prompt injection
        learned = episodic_memory.learn_user_fact_from_utterance("My favorite language is Python and I am learning shaders")
        self.assertIsNotNone(learned)
        enriched = model_router._build_enriched_system_prompt(is_anime=True)
        self.assertIn("KNOWN FACTS ABOUT ISHU", enriched)

        # 4. Dedicated Ai persona lookup in InRamNeuralCortex
        ai_greet = in_ram_cortex.lookup_fast_path("who are you", is_anime=True)
        self.assertIn("Ai", ai_greet)
        self.assertNotIn("I am Ultron", ai_greet)
        print("[PASS] Dynamic cloud tiering, persistent user fact memory, question guards, and Ai replies verified.")

    def test_15_voice_mode_upgrades_speed_captions_and_listen_barge_in(self):
        """Verify TTS speed cycle (1.0x-2.0x), WSOLA live speed-up, Google-Voice live captions, and 'Ultron listen' barge-in."""
        from audio.tts_ultron_voice import _StreamingRingPlayer, PLAYBACK_SPEED_LEVELS
        from core.event_bus import event_bus

        # 1. Verify TTS Playback Speed cycle across 1.0x -> 1.25x -> 1.5x -> 1.75x -> 2.0x -> 1.0x
        ultron_voice.set_playback_speed(1.0)
        cycled = [ultron_voice.cycle_playback_speed() for _ in range(len(PLAYBACK_SPEED_LEVELS))]
        self.assertEqual(cycled, [1.25, 1.5, 1.75, 2.0, 1.0])

        # 2. Verify pitch-preserving WSOLA time-stretch & live mid-stream speed switch on _StreamingRingPlayer
        sr = 24000
        tone = (np.sin(2.0 * np.pi * 220.0 * np.linspace(0, 2.0, sr * 2)) * 0.35).astype(np.float32)
        fast_2x = ultron_voice._time_stretch_wsola(tone, sr, 2.0)
        self.assertLess(len(fast_2x), int(len(tone) * 0.62))
        self.assertGreater(len(fast_2x), int(len(tone) * 0.42))
        self.assertLessEqual(float(np.max(np.abs(fast_2x))), 0.96)

        ultron_voice._abort_playback_event.clear()
        ring = _StreamingRingPlayer(ultron_voice, src_sr=sr, epoch=ultron_voice._speech_epoch, prebuffer_ms=5000)
        ring.push(tone, is_single_batch=True)
        before_q = ring._queued_samples
        self.assertGreater(before_q, 40000)
        ring.set_live_speed(2.0)
        after_q = ring._queued_samples
        self.assertLess(after_q, int(before_q * 0.65))
        ring.close()
        ultron_voice.set_playback_speed(1.0)

        # 3. Verify UI Live Captions (muted gray interim -> bright white final -> cleared) & Speed Button
        from PySide6.QtWidgets import QApplication
        from desktop_app import UltronDesktopApp
        from main import UltronSupervisor

        app = QApplication.instance() or QApplication([])
        sup = UltronSupervisor()
        win = UltronDesktopApp(sup)
        try:
            win._cycle_playback_speed()
            self.assertEqual(win.btn_speed.text(), "🔊 1.25x")
            self.assertEqual(win.ai_view.btn_speed.text(), "🔊 1.25x")

            win._on_live_caption_ui("open blender and", False, True)
            self.assertFalse(win.current_view.live_caption_label.isHidden())
            self.assertIn("#9aa0a6", win.current_view.live_caption_label.styleSheet())
            self.assertIn("open blender and", win.current_view.live_caption_label.text())

            win._on_live_caption_ui("open blender and make cube", True, True)
            self.assertFalse(win.current_view.live_caption_label.isHidden())
            self.assertIn("#ffffff", win.current_view.live_caption_label.styleSheet())

            win._on_live_caption_ui("", True, False)
            self.assertTrue(win.current_view.live_caption_label.isHidden())
        finally:
            ultron_voice.set_playback_speed(1.0)
            win.close()

        # 4. Verify "Ultron listen" voice barge-in stops ongoing TTS & switches straight to LISTENING
        import time as _time
        event_bus.start_dispatcher()
        caption_events = []
        on_cap = lambda e: caption_events.append(e.payload if hasattr(e, "payload") else e)
        event_bus.subscribe("ui/live_caption", on_cap)
        orig_model = getattr(whisper_stt, "_model", None)
        try:
            ultron_voice.is_speaking = True
            with patch.object(whisper_stt, "transcribe_audio_array", return_value="Ultron listen"):
                sup.handle_voice_utterance(np.ones(3200, dtype=np.float32) * 0.05)
            deadline = _time.time() + 1.5
            while _time.time() < deadline and not any(ev.get("is_final") is True and "Ultron listen" in ev.get("text", "") for ev in caption_events):
                _time.sleep(0.01)
            self.assertFalse(ultron_voice.is_speaking)
            self.assertEqual(state_machine.current_state, AgentState.LISTENING)
            self.assertTrue(wake_word_daemon.is_recording_speech)
            self.assertTrue(any(ev.get("is_final") is True and "Ultron listen" in ev.get("text", "") for ev in caption_events))

            # 5. Verify live speaking-state wake spotter & interim live-caption emitter directly
            whisper_stt._model = object()
            wake_word_daemon.is_recording_speech = True
            wake_word_daemon._interim_inflight = False
            wake_word_daemon._last_interim_text = ""
            with patch.object(whisper_stt, "transcribe_audio_array", return_value="open youtube"):
                wake_word_daemon._emit_interim_caption_async(
                    np.ones(6400, dtype=np.float32) * 0.04,
                    wake_word_daemon._capture_session_id,
                )
                deadline = _time.time() + 2.0
                while _time.time() < deadline and (wake_word_daemon._interim_inflight or not any(ev.get("is_final") is False and "open youtube" in ev.get("text", "") for ev in caption_events)):
                    _time.sleep(0.01)
            self.assertTrue(any(ev.get("is_final") is False and ev.get("visible") is True and "open youtube" in ev.get("text", "") for ev in caption_events))

            ultron_voice.is_speaking = True
            wake_word_daemon.is_recording_speech = False
            wake_word_daemon._wake_probe_inflight = False
            state_machine.transition_to(AgentState.ACTING, reason="test speaking state")
            with patch.object(whisper_stt, "transcribe_audio_array", return_value="Ultron listen"):
                wake_word_daemon._probe_speaking_wake_phrase_async(np.ones(8000, dtype=np.float32) * 0.04)
                deadline = _time.time() + 2.0
                while wake_word_daemon._wake_probe_inflight and _time.time() < deadline:
                    _time.sleep(0.01)
            self.assertFalse(ultron_voice.is_speaking)
            self.assertEqual(state_machine.current_state, AgentState.LISTENING)
            self.assertTrue(wake_word_daemon.is_recording_speech)
        finally:
            whisper_stt._model = orig_model
            wake_word_daemon.is_recording_speech = False
            state_machine.transition_to(AgentState.STANDBY, reason="test cleanup")
            event_bus.unsubscribe("ui/live_caption", on_cap)
        print("[PASS] TTS speed toggle, WSOLA live speed-up, Google-Voice live captions, and 'Ultron listen' barge-in verified.")

    def test_16_tts_comma_and_punctuation_pause_reduction(self):
        """Verify comma/ellipsis pause compaction in text cleaning, clause splitting, and PCM audio."""
        from audio.tts_ultron_voice import _StreamingRingPlayer

        # 1. Clause splitter keeps normal comma sentences together instead of breaking every comma into a pause
        tokens = ["Hey Ishu, ", "first open Notepad, ", "then save it! ", "All done now."]
        clauses = list(model_router._iter_spoken_clauses(iter(tokens)))
        self.assertEqual(len(clauses), 2, f"Comma clauses should stay fluent inside one sentence: {clauses}")
        self.assertIn("first open Notepad, then save it!", clauses[0])

        # 2. Punctuation cleaner softens heavy ellipsis / semicolon / em-dash pauses while preserving numbers
        cleaned = ultron_voice._clean_text_for_speech("Wait... check 1,000 items; then—go fast at 3.14...")
        self.assertNotIn("...", cleaned)
        self.assertNotIn(";", cleaned)
        self.assertNotIn("—", cleaned)
        self.assertIn("1,000", cleaned)
        self.assertIn("3.14.", cleaned)

        # 3. Static PCM pause compactor trims excess lead/trail & collapses 450ms internal silence to <=95ms
        sr = 24000
        speech_a = (np.sin(2.0 * np.pi * 240.0 * np.linspace(0, 0.25, int(sr * 0.25))) * 0.30).astype(np.float32)
        long_pause = np.zeros(int(sr * 0.45), dtype=np.float32)
        speech_b = (np.sin(2.0 * np.pi * 280.0 * np.linspace(0, 0.25, int(sr * 0.25))) * 0.30).astype(np.float32)
        lead_sil = np.zeros(int(sr * 0.20), dtype=np.float32)
        trail_sil = np.zeros(int(sr * 0.25), dtype=np.float32)
        raw = np.concatenate([lead_sil, speech_a, long_pause, speech_b, trail_sil])

        compacted = ultron_voice._compact_pauses_pcm(raw, sr)
        # Raw = 1.40s (0.50s speech + 0.90s silence). Compacted <= ~0.62s (~0.50s speech + <=0.12s lead/mid/trail)
        self.assertLess(len(compacted), int(sr * 0.65))
        self.assertGreater(len(compacted), int(sr * 0.50))

        # 4. Real-time _StreamingRingPlayer silence compactor trims streaming silence past 85ms cleanly
        ultron_voice._abort_playback_event.clear()
        ring = _StreamingRingPlayer(ultron_voice, src_sr=sr, epoch=ultron_voice._speech_epoch, prebuffer_ms=5000)
        try:
            stream_compacted = ring._compact_streaming_chunk(raw)
            self.assertLess(len(stream_compacted), int(sr * 0.72))
            self.assertGreater(len(stream_compacted), int(sr * 0.50))
        finally:
            ring.close()
        print("[PASS] Comma/ellipsis pause compaction & streaming silence cap verified.")

    def test_17_four_state_orb_mini_mode_autoscroll_unified_tools_and_failsafe(self):
        """Verify Listening Bar removal, 4-state 3D Orb lerp, auto-scroll, Mini-Orb + Live Vision, Return Ultron, unified tools & FailSafe."""
        import pyautogui
        from PySide6.QtWidgets import QApplication
        from core.event_bus import event_bus
        from desktop_app import UltronDesktopApp
        from main import UltronSupervisor
        from security.kill_switch import kill_switch
        from vision.live_screen_vision import live_screen_vision

        # 1. FailSafe arming & unified tool registry parity across Ultron & Oshi no Ko (Ai)
        orig_failsafe = pyautogui.FAILSAFE
        self.assertTrue(kill_switch.arm_failsafe(force=True))
        self.assertTrue(pyautogui.FAILSAFE)
        pyautogui.FAILSAFE = orig_failsafe
        self.assertEqual(
            omni_orchestrator.get_tool_registry("ultron"),
            omni_orchestrator.get_tool_registry("anime_girl"),
        )
        self.assertIn("blender_hybrid_3d", omni_orchestrator.get_tool_registry("anime_girl"))
        self.assertIn("live_screen_vision", omni_orchestrator.get_tool_registry("anime_girl"))

        app = QApplication.instance() or QApplication([])
        sup = UltronSupervisor()
        win = UltronDesktopApp(sup)
        try:
            # 2. Listening Bar removed: empty Listening event never displays 2D "Listening..." pill
            win._on_live_caption_ui("", False, True)
            self.assertTrue(win.current_view.live_caption_label.isHidden())

            # 3. 4 Distinct 3D Orb states + 0.3s smooth lerp transitions + persona-specific speaking glow
            orb_u = win.ultron_view.orb_widget
            orb_a = win.ai_view.character_widget

            state_machine.transition_to(AgentState.STANDBY, reason="test idle")
            ultron_voice.is_speaking = False
            orb_u.step_state_animation(dt=0.35)
            orb_u.step_state_animation(dt=0.35)
            self.assertEqual(orb_u.visual_state, "IDLE")
            self.assertGreater(orb_u._cur_p_rgb[2], orb_u._cur_p_rgb[0])  # Dark-blue / cyan glow

            state_machine.transition_to(AgentState.LISTENING, reason="test listen")
            orb_u.step_state_animation(dt=0.10)  # Intermediate lerp check (< 0.3s)
            self.assertEqual(orb_u.visual_state, "LISTENING")
            self.assertGreaterEqual(len(orb_u._shockwaves), 1)
            win._on_stream_tick()
            self.assertIn("LISTENING", win.ultron_view.lbl_status_badge.text())
            self.assertGreater(orb_u._cur_zoom, 1.03)
            self.assertLess(orb_u._cur_zoom, 1.15)
            orb_u.step_state_animation(dt=0.45)
            self.assertGreater(orb_u._cur_p_rgb[1], 180.0)  # Emerald-green/cyan

            state_machine.transition_to(AgentState.THINKING, reason="test processing")
            orb_u.step_state_animation(dt=0.45)
            orb_u.step_state_animation(dt=0.45)
            self.assertEqual(orb_u.visual_state, "PROCESSING")
            self.assertGreater(orb_u._cur_vortex, 0.7)
            self.assertGreater(orb_u._cur_speed, 2.0)

            ultron_voice.is_speaking = True
            orb_u.step_state_animation(dt=0.45)
            orb_u.step_state_animation(dt=0.45)
            self.assertEqual(orb_u.visual_state, "SPEAKING")
            self.assertGreater(orb_u._cur_p_rgb[0], 200.0)  # Crimson for Ultron

            orb_a.step_state_animation(dt=0.45)
            orb_a.step_state_animation(dt=0.45)
            self.assertEqual(orb_a.visual_state, "SPEAKING")
            self.assertGreater(orb_a._cur_p_rgb[2], 120.0)  # Magenta/starlight for Ai

            # 4. Auto-scroll keeps chat pinned to bottom on new dialogue
            for i in range(18):
                win._add_dialogue_entry("ISHU", f"Test directive number {i} for scroll verification")
            app.processEvents()
            sb = win.ultron_view.dialogue_view.verticalScrollBar()
            self.assertEqual(sb.value(), sb.maximum())

            # 5. Mini-Orb Mode (120x120) + dock button + Async Live Screen Vision + "Return Ultron" restore
            self.assertTrue(hasattr(win.ultron_view, "btn_mini_orb"))
            self.assertTrue(hasattr(win.ai_view, "btn_mini_orb"))
            self.assertEqual(win.mini_orb.width(), 120)
            self.assertEqual(win.mini_orb.height(), 120)
            with patch.object(live_screen_vision, "start") as mock_vis_start, \
                 patch.object(live_screen_vision, "stop") as mock_vis_stop:
                win.enter_mini_orb_mode()
                self.assertTrue(win.is_mini_orb_mode)
                mock_vis_start.assert_called_once_with(mini_orb_mode=True)

                event_bus.start_dispatcher()
                with patch.object(whisper_stt, "transcribe_audio_array", return_value="Return Ultron"):
                    sup.handle_voice_utterance(np.ones(3200, dtype=np.float32) * 0.05)
                app.processEvents()
                deadline = time.time() + 1.0
                while win.is_mini_orb_mode and time.time() < deadline:
                    app.processEvents()
                    time.sleep(0.01)
                self.assertFalse(win.is_mini_orb_mode)
                mock_vis_stop.assert_called()
        finally:
            ultron_voice.is_speaking = False
            state_machine.transition_to(AgentState.STANDBY, reason="test cleanup")
            win.close()
        print("[PASS] 4-State 3D Orb, Listening Bar removal, auto-scroll, Mini-Orb, Return Ultron, Unified Tools & FailSafe verified.")

    def test_18_cognitive_copilot_dual_memory_and_confirmations(self):
        """
        Verifies the full Cognitive Co-Pilot integration end-to-end:
        - Semantic Equivalence & Multi-Step Chaining
        - Tier-1 4-5 turn pronoun/follow-up resolution
        - Tier-2 Deep Archive SQLite recall (recall_past_memory -> synthesis)
        - Tier-2 Hypothetical confirmation + confirm_pending / cancel_pending
        - Tier-3 Missing critical target clarification
        - Tier-4 Destructive close_app guard on blender/vscode/unreal + force close bypass
        - All 10 intents + Dual Persona support (Ultron & Oshi no Ko / Ai)
        """
        import sqlite3
        import tempfile
        from pathlib import Path
        from agent.omni_orchestrator import omni_orchestrator
        from agent.model_router import model_router
        from agent.in_ram_cortex import in_ram_cortex
        from control.laptop_controller import laptop_controller
        from core.episodic_memory import EpisodicMemory, episodic_memory
        from config.persona import persona

        orig_persona = persona.active_persona
        orig_entity = omni_orchestrator._copilot_active_entity
        orig_pending = omni_orchestrator._pending_confirmation
        orig_hist = list(in_ram_cortex._conversation_history)

        tmp_dir = tempfile.mkdtemp(prefix="ultron_mem_test_")
        test_db = Path(tmp_dir) / "test_episodic.db"
        orig_db_path = episodic_memory.db_path

        try:
            in_ram_cortex._conversation_history.clear()
            omni_orchestrator._copilot_active_entity = None
            omni_orchestrator._pending_confirmation = None

            # Point singleton episodic_memory to clean temp DB
            episodic_memory.db_path = test_db
            episodic_memory._init_db()

            # 1. Semantic Equivalence + Multi-Step Chaining (offline deterministic Co-Pilot)
            p_sem = model_router.plan_cognitive_turn("Time to work on my 3D character", use_cloud=False)
            self.assertGreaterEqual(p_sem["confidence"], 0.82)
            self.assertFalse(p_sem["needs_confirmation"])
            self.assertEqual(p_sem["actions"][0]["intent"], "open_app")
            self.assertEqual(p_sem["actions"][0]["target"], "blender")

            with patch.object(laptop_controller, "resolve_and_launch_app", return_value=(True, "Launched blender.")) as m_launch, \
                 patch.object(laptop_controller, "search_youtube", return_value=(True, "Playing lofi music.")) as m_yt:
                res_chain = omni_orchestrator.execute_directive("Let's start with Blender and put on some lofi music")
                self.assertTrue(res_chain.success)
                m_launch.assert_called_once_with("blender")
                m_yt.assert_called_once()
                self.assertEqual(omni_orchestrator._copilot_active_entity, "blender")

                # 2. Tier-1 Pronoun + Follow-up Resolution
                res_tut = omni_orchestrator.execute_directive("Search tutorials for it")
                self.assertTrue(res_tut.success)
                self.assertIn("blender", m_yt.call_args_list[-1][0][0].lower())

                res_same = omni_orchestrator.execute_directive("Do the same for VS Code")
                self.assertTrue(res_same.success)
                self.assertEqual(m_launch.call_args_list[-1][0][0], "vscode")

            # 3. Tier-2 Deep Memory Recall (SQLite Archive + Yesterday timestamp)
            yesterday_ts = time.time() - 86400.0
            conn = sqlite3.connect(str(test_db))
            conn.execute(
                "INSERT INTO dialogue_history (speaker, message, timestamp) VALUES (?, ?, ?);",
                ("USER", "I am building a custom cyberpunk helmet shader in Blender", yesterday_ts),
            )
            conn.commit()
            conn.close()

            persona.set_persona("anime_girl")  # Also verify Oshi no Ko (Ai) shares 100% Co-Pilot + tools
            res_recall = omni_orchestrator.execute_directive("Do you remember what project I was working on yesterday?")
            self.assertTrue(res_recall.success)
            self.assertIn("cyberpunk helmet shader", res_recall.message.lower())

            # 4. Tier-2 Ambiguous / Thinking Out Loud + Confirmation + Cancellation
            with patch.object(laptop_controller, "resolve_and_launch_app", return_value=(True, "Launched chrome.")) as m_launch2:
                res_hyp = omni_orchestrator.execute_directive("Maybe I should check Chrome soon")
                self.assertTrue(res_hyp.success)
                self.assertIsNotNone(omni_orchestrator._pending_confirmation)
                m_launch2.assert_not_called()

                res_cancel = omni_orchestrator.execute_directive("Nevermind")
                self.assertTrue(res_cancel.success)
                self.assertIsNone(omni_orchestrator._pending_confirmation)
                m_launch2.assert_not_called()

                omni_orchestrator.execute_directive("I might open Blender soon")
                self.assertIsNotNone(omni_orchestrator._pending_confirmation)
                res_yes = omni_orchestrator.execute_directive("Yes, go ahead")
                self.assertTrue(res_yes.success)
                self.assertIsNone(omni_orchestrator._pending_confirmation)
                m_launch2.assert_called_once_with("blender")

            # 5. Tier-3 Missing Critical Target Clarification
            in_ram_cortex._conversation_history.clear()
            omni_orchestrator._copilot_active_entity = None
            omni_orchestrator._pending_confirmation = None
            res_missing = omni_orchestrator.execute_directive("close it")
            self.assertTrue(res_missing.success)
            self.assertIn("which app", res_missing.message.lower())

            # 6. Tier-4 Destructive / Unsaved Work Guard on close_app + force close bypass
            with patch.object(laptop_controller, "close_app_by_name", return_value=(True, "Closed Blender.")) as m_close:
                res_guard = omni_orchestrator.execute_directive("Close Blender")
                self.assertTrue(res_guard.success)
                self.assertIn("unsaved work", res_guard.message.lower())
                self.assertIsNotNone(omni_orchestrator._pending_confirmation)
                m_close.assert_not_called()

                res_conf_close = omni_orchestrator.execute_directive("Yes")
                self.assertTrue(res_conf_close.success)
                m_close.assert_called_once_with("blender")

                res_force = omni_orchestrator.execute_directive("Force close VS Code")
                self.assertTrue(res_force.success)
                self.assertEqual(m_close.call_args_list[-1][0][0], "vscode")

            # 7. Remaining Intents: in_app_action, window_control, system_control
            with patch.object(laptop_controller, "focus_app_by_name", return_value=(True, "Focused.")), \
                 patch.object(laptop_controller, "press_hotkey", return_value=(True, "Hotkey sent.")) as m_hk, \
                 patch.object(laptop_controller, "snap_window", return_value=(True, "Snapped left.")) as m_snap, \
                 patch.object(laptop_controller, "take_screenshot", return_value=(True, "Screenshot captured.")) as m_ss:
                omni_orchestrator._copilot_active_entity = "blender"
                omni_orchestrator.execute_cognitive_copilot_turn("New scene in blender", use_cloud=False)
                m_hk.assert_called_with("ctrl+n")
                omni_orchestrator.execute_cognitive_copilot_turn("Snap window left", use_cloud=False)
                m_snap.assert_called_with("left")
                omni_orchestrator.execute_cognitive_copilot_turn("Take screenshot", use_cloud=False)
                m_ss.assert_called_once()
        finally:
            persona.set_persona(orig_persona)
            omni_orchestrator._copilot_active_entity = orig_entity
            omni_orchestrator._pending_confirmation = orig_pending
            in_ram_cortex._conversation_history = orig_hist
            episodic_memory.db_path = orig_db_path
            try:
                if os.path.exists(tmp_dir):
                    import shutil
                    shutil.rmtree(tmp_dir, ignore_errors=True)
            except Exception:
                pass
        print("[PASS] Cognitive Co-Pilot: 10 Intents, Dual-Tier Memory, 4-Tier Safety Guard & Dual Persona verified.")

    def test_19_female_ai_3d_model_and_advanced_macros(self):
        """
        Verifies Female AI's Ultron-grade Astral 3D Model + UI quick controls + advanced Co-Pilot macros:
        - Female AI 3D Orb geometry (astral_ribbons, constellation stars, Hoshino Starlight core) + sakura IDLE glow
        - Clickable header persona switch & briefing buttons on BOTH UltronCockpitView and AiAssistantView
        - Enriched [SYSTEM_STATE] (vision + hardware telemetry), enriched daily briefing, & proactive workspace macros
        """
        from PySide6.QtWidgets import QApplication
        from desktop_app import UltronDesktopApp
        from main import UltronSupervisor
        from agent.omni_orchestrator import omni_orchestrator
        from control.laptop_controller import laptop_controller
        from config.persona import persona

        app = QApplication.instance() or QApplication([])
        sup = UltronSupervisor()
        orig_persona = persona.active_persona
        win = UltronDesktopApp(sup)
        try:
            orb_u = win.ultron_view.orb_widget
            orb_a = win.ai_view.character_widget

            # 1. Both orbs share dense 3D neural core + Female Ai adds Astral Ribbons & Constellation Star Web
            self.assertGreaterEqual(len(orb_a.nodes), len(orb_u.nodes))
            self.assertGreaterEqual(len(orb_a.astral_ribbons), 2)
            self.assertGreaterEqual(len(orb_a.astral_constellation_stars), 12)
            self.assertGreater(orb_a._cur_p_rgb[0], 180.0)  # Sakura-magenta IDLE glow
            self.assertGreater(orb_u._cur_p_rgb[2], orb_u._cur_p_rgb[0])  # Stark blue/cyan IDLE primary

            # Render both 3D widgets cleanly to QPixmap (zero paint exceptions)
            win.show()
            app.processEvents()
            pm_u = orb_u.grab()
            self.assertFalse(pm_u.isNull())
            win.ultron_view.btn_persona.click()
            app.processEvents()
            self.assertTrue(persona.is_anime_mode())
            self.assertEqual(win.master_stack.currentIndex(), 1)
            pm_a = orb_a.grab()
            self.assertFalse(pm_a.isNull())

            # Toggle back cleanly via Ai's clickable btn_persona
            win.ai_view.btn_persona.click()
            app.processEvents()
            self.assertFalse(persona.is_anime_mode())
            self.assertEqual(win.master_stack.currentIndex(), 0)

            # 2. Enriched [SYSTEM_STATE] & Daily Briefing
            sys_st = omni_orchestrator._build_copilot_system_state()
            self.assertIn("vision_window", sys_st)
            self.assertIn("vram_used_mb", sys_st)
            res_brief = omni_orchestrator.execute_directive("daily briefing")
            self.assertTrue(res_brief.success)
            self.assertIn("ram", res_brief.message.lower())

            # 3. Proactive Workspace Macros (Coding Mode, 3D Studio, Desktop Clean)
            with patch.object(laptop_controller, "resolve_and_launch_app", return_value=(True, "Launched.")) as m_launch, \
                 patch.object(laptop_controller, "focus_app_by_name", return_value=(True, "Focused.")), \
                 patch.object(laptop_controller, "maximize_active_window", return_value=(True, "Maximized.")) as m_max, \
                 patch.object(laptop_controller, "minimize_all_windows", return_value=(True, "Minimized all.")) as m_min_all:
                res_code = omni_orchestrator.execute_directive("Start coding mode")
                self.assertTrue(res_code.success)
                launched_targets = [c[0][0] for c in m_launch.call_args_list]
                self.assertEqual(launched_targets, ["vscode", "terminal"])

                res_3d = omni_orchestrator.execute_directive("3d studio mode")
                self.assertTrue(res_3d.success)
                self.assertEqual(m_launch.call_args_list[-1][0][0], "blender")
                m_max.assert_called_once()

                res_clean = omni_orchestrator.execute_directive("Clean up my screen")
                self.assertTrue(res_clean.success)
                m_min_all.assert_called_once()
        finally:
            persona.set_persona(orig_persona)
            win.close()
        print("[PASS] Female Ai Ultron-Grade 3D Model, Persona Header Switch, Enriched Briefing & Workspace Macros verified.")

    def test_20_continuous_stream_player_parallel_prefetch_and_no_10char_split(self):
        """Verify VoiceStreamSession reuses one continuous player with parallel prefetch and avoids 10-char splits."""
        from audio import tts_ultron_voice as tts_mod

        # 1. Short ~10-char fragments stay bundled with the next sentence instead of separate TTS round-trips
        short_tokens = ["Oh really? ", "Let's build that clean architecture right now! ", "Got it! ", "Everything is ready to go."]
        clauses = list(model_router._iter_spoken_clauses(iter(short_tokens)))
        self.assertEqual(len(clauses), 2, f"Expected 2 bundled clauses, got {clauses}")
        self.assertTrue(clauses[0].startswith("Oh really? Let's build"))
        self.assertTrue(clauses[1].startswith("Got it! Everything is ready"))

        # 2. VoiceStreamSession opens ONE continuous _StreamingRingPlayer and runs clause synthesis in parallel
        player_creations = []
        pushed_batches = []
        orig_player_cls = tts_mod._StreamingRingPlayer

        class _SpyRingPlayer(orig_player_cls):
            def __init__(self, tts, src_sr, epoch, prebuffer_ms=100):
                super().__init__(tts, src_sr, epoch, prebuffer_ms=prebuffer_ms)
                player_creations.append(prebuffer_ms)

            def push(self, pcm_src, is_single_batch=False):
                pushed_batches.append(len(pcm_src))
                self._has_audio_pushed = True

            def finish_and_wait(self):
                self.close()

        synth_windows = []

        def slow_synth(txt, ep):
            ts = time.perf_counter()
            time.sleep(0.12)
            te = time.perf_counter()
            synth_windows.append((ts, te))
            tone = (np.sin(2.0 * np.pi * 220.0 * np.linspace(0, 0.25, 6000)) * 0.25).astype(np.float32)
            return 24000, tone

        # Ensure any background TTS thread from prior tests has released _playback_lock before timing
        ultron_voice.stop_playback_instant()
        with ultron_voice._playback_lock:
            pass

        with patch.object(tts_mod, "_StreamingRingPlayer", _SpyRingPlayer), \
             patch.object(ultron_voice, "_synthesize_clause_pcm", side_effect=slow_synth):
            t0 = time.perf_counter()
            sess = ultron_voice.begin_stream_session()
            sess.push("First spoken sentence ready here.")
            sess.push("Second spoken sentence right behind it.")
            sess.push("Third spoken sentence finishing smoothly.")
            sess.finish(block=True)
            elapsed = time.perf_counter() - t0

        self.assertEqual(len(player_creations), 1, f"Expected single continuous player, got {len(player_creations)}")
        self.assertLessEqual(player_creations[0], 100)
        self.assertEqual(len(pushed_batches), 3)
        self.assertEqual(len(synth_windows), 3)
        parallel_span = max(te for _, te in synth_windows) - min(ts for ts, _ in synth_windows)
        self.assertLess(parallel_span, 0.25, f"3x0.12s parallel synth span should overlap (<0.25s), got {parallel_span:.3f}s")
        self.assertLess(elapsed, 0.35, f"Parallel prefetch session for 3x0.12s clauses should be <0.35s, took {elapsed:.3f}s")
        print(f"[PASS] Continuous single-player VoiceStreamSession + parallel prefetch ({elapsed*1000:.0f}ms) + fragment bundling verified.")


if __name__ == "__main__":
    unittest.main()
