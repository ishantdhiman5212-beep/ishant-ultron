"""
Test Suite: Aiko Cute Anime Girl Persona & Dual Voice Switching Verification
Validates:
1. Dynamic voice switching between Ultron (Male) and Aiko (Cute 18yo Anime Girl)
2. Edge-TTS acoustic DSP switching (Soft Air vs Metallic Sub-Bass)
3. Polite, shy personality with cute jokes & puns for Ishu
4. Desktop App 3D Anime Avatar Widget initialization and image asset presence
5. Voice command directive interception ('change voice', 'switch voice')
"""

import os
import sys
import unittest
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.persona import persona
from audio.tts_ultron_voice import ultron_voice
from agent.model_router import model_router
from agent.omni_orchestrator import omni_orchestrator


class TestAnimeGirlPersona(unittest.TestCase):
    """Verifies all aspects of the cute anime assistant persona and voice system."""

    def setUp(self):
        persona.set_persona("ultron")

    def tearDown(self):
        persona.set_persona("ultron")

    def test_01_persona_profile_switching(self):
        """Verifies persona attributes change dynamically upon switching."""
        self.assertEqual(persona.active_persona, "ultron")
        self.assertEqual(persona.get_active_name(), "Ultron")
        self.assertFalse(persona.is_anime_mode())

        # Switch to Anime Girl
        persona.set_persona("anime_girl")
        self.assertEqual(persona.active_persona, "anime_girl")
        self.assertIn(persona.get_active_name(), ("Ai", "Aiko"))
        self.assertTrue(persona.is_anime_mode())

        # Check DSP profile (playfully alluring, cute 18yo female voice)
        dsp = persona.get_active_dsp_profile()
        self.assertEqual(dsp["voice_model"], "en-US-AvaNeural")
        self.assertEqual(dsp["pitch"], "+6Hz")
        self.assertTrue(dsp.get("is_anime", False))

    def test_02_voice_tts_dsp_synchronization(self):
        """Verifies UltronVoiceTTS synchronizes acoustic parameters with active persona."""
        ultron_voice.set_persona("anime_girl")
        self.assertEqual(ultron_voice.voice_model, "en-US-AvaNeural")
        self.assertEqual(ultron_voice.pitch_mod, "+6Hz")

        ultron_voice.set_persona("ultron")
        self.assertEqual(ultron_voice.voice_model, "en-US-ChristopherNeural")
        self.assertEqual(ultron_voice.pitch_mod, "-14Hz")

    def test_03_shy_polite_dialogue_and_jokes(self):
        """Verifies shy, polite mannerisms and humorous responses in anime mode."""
        persona.set_persona("anime_girl")
        who_am_i = model_router.query_brain("who are you")
        self.assertTrue(any(n in who_am_i for n in ("Ai", "Aiko")), f"Name not in {who_am_i}")
        self.assertIn("Ishu", who_am_i)

        # Test joke generation
        joke = model_router.query_brain("tell me a joke")
        self.assertIn("Ishu", joke)
        self.assertTrue(len(joke) > 10, "Joke response should be non-empty")
        print(f"Verified Aiko Joke: {joke}")

    def test_04_avatar_assets_exist(self):
        """Verifies all cropped and full-resolution anime avatar assets exist on disk."""
        assets = [
            "ui/assets/avatar/anime_3d_front.jpg",
            "ui/assets/avatar/anime_face_cute.jpg",
            "ui/assets/avatar/anime_face_stars.jpg",
            "ui/assets/avatar/anime_3d_sheet.jpg"
        ]
        for a in assets:
            self.assertTrue(Path(a).exists(), f"Missing avatar asset: {a}")
        print("Verified all 4 anime 3D model and portrait assets present.")

    def test_05_orchestrator_voice_switch_directives(self):
        """Verifies 'change voice' directives toggle persona through OmniOrchestrator."""
        # 1. Voice switch to female
        res1 = omni_orchestrator.execute_directive("change voice to female")
        self.assertTrue(res1.success)
        self.assertEqual(persona.active_persona, "anime_girl")
        self.assertTrue(any(n in res1.message for n in ("Ai", "Aiko")), f"Name not in {res1.message}")
        print(f"Verified Switch to Girl Directive: {res1.message}")

        # 2. Voice switch back to ultron
        res2 = omni_orchestrator.execute_directive("switch voice to ultron")
        self.assertTrue(res2.success)
        self.assertEqual(persona.active_persona, "ultron")
        self.assertIn("Ultron", res2.message)
        print(f"Verified Switch to Ultron Directive: {res2.message}")


if __name__ == "__main__":
    unittest.main()
