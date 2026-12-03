"""
Tests for Ultron & Ai Emotional Intelligence Engine, Prosody Modulation,
Episodic Context Memory, In-RAM Cortex Accuracy, and Live HUD Mood Sync.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.persona import persona
from agent.emotion_engine import emotion_engine
from agent.in_ram_cortex import in_ram_cortex
from agent.model_router import model_router
from audio.tts_ultron_voice import ultron_voice


class TestEmotionAndIntelligence(unittest.TestCase):
    """Verifies persistent emotions, vocal prosody shifts, episodic memory, and cortex precision."""

    def setUp(self):
        persona.set_persona("ultron")
        emotion_engine.set_emotion("calm", 0.55, "Test reset", is_anime=False)

    def tearDown(self):
        persona.set_persona("ultron")
        emotion_engine.set_emotion("calm", 0.55, "Test cleanup", is_anime=False)

    def test_01_emotion_detection_both_personas(self):
        """Verify emotion transitions for empathy, excitement, pride, and persona-safe flirting."""
        em_tired = emotion_engine.analyze_user_input("I'm really stressed and exhausted today", is_anime=False)
        self.assertEqual(em_tired, "empathetic")

        em_win = emotion_engine.analyze_user_input("Awesome! Everything finally worked!!", is_anime=False)
        self.assertEqual(em_win, "excited")

        # Ultron maps romantic flirting to playful banter; Ai shifts to flustered
        em_flirt_u = emotion_engine.analyze_user_input("You are so cute, blush for me", is_anime=False)
        self.assertEqual(em_flirt_u, "playful")

        em_flirt_a = emotion_engine.analyze_user_input("You are so cute, blush for me", is_anime=True)
        self.assertEqual(em_flirt_a, "flustered")
        print("[PASS] Dual-persona emotional state transitions verified.")

    def test_02_voice_prosody_modulation_and_cleaning(self):
        """Verify EdgeTTS/ElevenLabs parameters modulate with emotion and strip markdown."""
        emotion_engine.set_emotion("empathetic", 0.85, "Comforting", is_anime=True)
        mod_emp = emotion_engine.get_voice_modulation(is_anime=True)
        self.assertEqual(mod_emp["rate"], "-4%")
        self.assertEqual(mod_emp["pitch"], "+3Hz")

        emotion_engine.set_emotion("excited", 0.90, "Celebrating", is_anime=True)
        mod_exc = emotion_engine.get_voice_modulation(is_anime=True)
        self.assertEqual(mod_exc["rate"], "+6%")
        self.assertEqual(mod_exc["pitch"], "+10Hz")
        self.assertGreater(mod_exc["style"], mod_emp["style"])

        cleaned = ultron_voice._clean_text_for_speech("**Hello** `Ishu`! #Ready")
        self.assertEqual(cleaned, "Hello Ishu! Ready")
        print("[PASS] Emotion-driven voice prosody and speech cleaner verified.")

    def test_03_in_ram_cortex_no_substring_hijack(self):
        """Verify 'hi' or 'pi' do not hijack sentences like 'think about this' or 'what is an API'."""
        self.assertIsNone(in_ram_cortex.lookup_fast_path("Can you think about this machine architecture?"))
        self.assertIsNone(in_ram_cortex.lookup_fast_path("Explain how a REST API works cleanly"))
        self.assertIsNotNone(in_ram_cortex.lookup_fast_path("What is the distance to Mars?"))
        self.assertIsNotNone(in_ram_cortex.lookup_fast_path("hi ultron", is_anime=False))
        print("[PASS] In-RAM Cortex boundary matching eliminated false substring hijacks.")

    def test_04_episodic_memory_and_emotion_injected_into_llm(self):
        """Verify query_brain passes recent conversation turns + emotion guidance to Gemini/LLM."""
        in_ram_cortex.record_interaction("USER", "My favorite color is electric blue.")
        in_ram_cortex.record_interaction("CORE", "Noted, Ishu—electric blue is sharp.")

        captured = {}

        def fake_gemini(prompt, image_path=None, system_instruction=None, max_tokens=None, concise=True, extra_images=None):
            captured["system_instruction"] = system_instruction
            captured["max_tokens"] = max_tokens
            captured["concise"] = concise
            return "You're exhausted, Ishu, so take a short break with some electric blue lighting around."

        with patch.object(model_router, "gemini_key", "fake-key"), \
             patch.object(model_router, "fast_voice_mode", "cloud"), \
             patch.object(model_router, "query_gemini_multimodal", side_effect=fake_gemini):
            reply = model_router.query_brain("I feel super tired right now, what should I do?")

        self.assertIn("EMPATHETIC", captured["system_instruction"])
        self.assertIn("electric blue", captured["system_instruction"])
        self.assertEqual(captured["max_tokens"], 420)
        self.assertFalse(captured["concise"])
        self.assertIn("electric blue", reply)
        print("[PASS] Episodic memory and live emotion guidance verified in query_brain.")

    def test_05_hud_emotion_profile_shifts(self):
        """Verify HUD holographic colors & animation speed dynamically shift per emotion."""
        emotion_engine.set_emotion("protective", 0.90, "Threat detected", is_anime=False)
        prof_alert = emotion_engine.get_hud_emotion_profile("gold")
        self.assertEqual(prof_alert["label"], "PROTECTIVE")
        self.assertGreater(prof_alert["speed_mult"], 1.3)

        emotion_engine.set_emotion("empathetic", 0.85, "Comforting Ishu", is_anime=True)
        prof_care = emotion_engine.get_hud_emotion_profile("pink")
        self.assertEqual(prof_care["label"], "CARING")
        self.assertLess(prof_care["speed_mult"], 0.9)
        print("[PASS] HUD emotion color & pulse profile shifts verified.")

    def test_06_richer_ai_feelings_stage_direction_strip_and_ultron_prosody(self):
        """Verify stage-direction cleaning, disclaimer stripping, and expressive dual-persona prosody."""
        from agent.ai_quality_enhancer import ai_quality_enhancer

        cleaned_ai = ai_quality_enhancer.refine_spoken_dialogue(
            "*blushes* As an AI, I am happy to help Ishant!",
            is_anime_mode=True,
            emotion="flustered",
        )
        self.assertNotIn("blushes", cleaned_ai.lower())
        self.assertNotIn("as an ai", cleaned_ai.lower())
        self.assertIn("Ishu", cleaned_ai)

        cleaned_u = ai_quality_enhancer.refine_spoken_dialogue(
            "*nods* As an AI language model, How may I assist you Ishant?",
            is_anime_mode=False,
        )
        self.assertNotIn("nods", cleaned_u.lower())
        self.assertNotIn("language model", cleaned_u.lower())
        self.assertIn("Ishu", cleaned_u)

        emotion_engine.set_emotion("flustered", 0.85, "Teased", is_anime=True)
        mod_flust = emotion_engine.get_voice_modulation(is_anime=True)
        self.assertIn("volume", mod_flust)
        self.assertIn("kokoro_speed", mod_flust)
        self.assertGreater(mod_flust["style"], 0.7)

        emotion_engine.set_emotion("proud", 0.85, "Win", is_anime=False)
        mod_u_proud = emotion_engine.get_voice_modulation(is_anime=False)
        self.assertIn("volume", mod_u_proud)
        self.assertGreater(mod_u_proud["style"], 0.45)
        print("[PASS] Richer Ai feelings, stage-direction cleaning & expressive dual-persona prosody verified.")


if __name__ == "__main__":
    unittest.main()
