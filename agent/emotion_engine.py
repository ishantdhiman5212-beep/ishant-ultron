"""
Project Ultron v4.0 - Dual-Persona Emotional Intelligence & Affective Computing Engine
Computes persistent mood states, empathy/affinity modeling, voice prosody modulation,
and live HUD/hologram affective physics for both Ultron and Ai.
"""

import re
import time
import logging
import threading
from dataclasses import dataclass
from typing import Dict, Any, Tuple, Optional

from core.event_bus import event_bus

logger = logging.getLogger("Ultron.EmotionEngine")


@dataclass
class EmotionState:
    emotion: str = "calm"          # calm, focused, happy, excited, playful, affectionate, empathetic, proud, curious, protective, flustered
    intensity: float = 0.55        # 0.0 to 1.0
    affinity_bond: float = 88.0    # 0.0 to 100.0
    reason: str = "System online with Ishu"
    updated_at: float = 0.0


EMOTION_PATTERNS = [
    ("empathetic", 0.86, [
        r"\b(sad|upset|depressed|lonely|tired|exhausted|stressed|anxious|worried|hurt|crying|bad day|failed|frustrated|angry|hard day|burnout|sleepy|overwhelmed|drained|heartbroken|discouraged|giving up)\b",
        r"\b(feel bad|feeling down|not okay|not ok|feeling low|miss you|headache|rough day|can't sleep|can't focus)\b",
    ]),
    ("flustered", 0.84, [
        r"\b(marry me|kiss|blush|cute|beautiful|gorgeous|pretty|crush|date me|love you|i love u|adorable|handsome|flustered|stunning|hot)\b",
    ]),
    ("affectionate", 0.82, [
        r"\b(thank you|thanks|appreciate you|best friend|care about|grateful|missed you|you're the best|proud of you|love ya|hug|special to me|glad you're here|happy you're here|you matter|sweet of you)\b",
    ]),
    ("excited", 0.86, [
        r"\b(awesome|amazing|incredible|woohoo|lets go|let's go|finally worked|we did it|nailed it|insane|epic|blow my mind|love it|so hyped|thrilled|hyped)\b",
        r"!!+",
    ]),
    ("proud", 0.82, [
        r"\b(passed|finished|built|solved|working now|succeeded|got the job|promoted|won|completed|figured it out|crushed it|aced|deployed|shipped)\b",
    ]),
    ("playful", 0.78, [
        r"\b(joke|funny|haha|lol|lmao|tease|teasing|baka|dummy|silly|roast me|bet you can't|cheeky|nerd|dork|dare you|try me)\b",
    ]),
    ("curious", 0.72, [
        r"\b(how does|why does|explain|imagine|what if|theory|quantum|universe|philosophy|design|brainstorm|architecture)\b",
    ]),
    ("protective", 0.88, [
        r"\b(hack|hacked|malware|virus|intruder|danger|emergency|blocked|threat|security breach|delete everything)\b",
    ]),
    ("happy", 0.74, [
        r"\b(good morning|good evening|good night|hey|hello|hi|great|nice|cool|happy|wonderful|glad)\b",
    ]),
]


class EmotionEngine:
    """
    Persistent affective brain shared across Ultron (sovereign loyal companion)
    and Ai (warm, expressive, witty human companion).
    """

    _instance: Optional["EmotionEngine"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "EmotionEngine":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(EmotionEngine, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return
        self._state = EmotionState(emotion="calm", intensity=0.55, updated_at=time.time())
        self._state_lock = threading.Lock()
        self._decay_seconds = 90.0
        self._initialized = True
        logger.info("EmotionEngine initialized (baseline: calm, affinity: %.1f).", self._state.affinity_bond)

    @property
    def current_emotion(self) -> str:
        with self._state_lock:
            self._apply_decay_locked()
            return self._state.emotion

    @property
    def intensity(self) -> float:
        with self._state_lock:
            self._apply_decay_locked()
            return self._state.intensity

    def get_state_snapshot(self) -> Dict[str, Any]:
        with self._state_lock:
            self._apply_decay_locked()
            return {
                "emotion": self._state.emotion,
                "intensity": round(self._state.intensity, 2),
                "affinity_bond": round(self._state.affinity_bond, 1),
                "reason": self._state.reason,
            }

    def _apply_decay_locked(self) -> None:
        elapsed = time.time() - self._state.updated_at
        if elapsed > self._decay_seconds and self._state.emotion not in ("calm", "focused"):
            self._state.emotion = "calm"
            self._state.intensity = 0.50
            self._state.reason = "Ambient equilibrium"

    def set_emotion(self, emotion: str, intensity: float = 0.75, reason: str = "", is_anime: bool = False) -> str:
        """Sets active emotion and notifies HUD/FaceRenderer over EventBus."""
        em = emotion.lower().strip()
        # Map flustered to playful/proud when in Ultron mode so Ultron stays in character
        if not is_anime and em == "flustered":
            em = "playful"

        clamped = max(0.2, min(1.0, float(intensity)))
        with self._state_lock:
            self._state.emotion = em
            self._state.intensity = clamped
            self._state.reason = reason or f"Triggered {em}"
            self._state.updated_at = time.time()
            snap = {
                "emotion": self._state.emotion,
                "intensity": self._state.intensity,
                "affinity_bond": self._state.affinity_bond,
                "reason": self._state.reason,
            }

        event_bus.publish("ui/emotion_changed", snap, source="emotion_engine")

        # Bridge to live face expression state
        expr_map = {
            "flustered": "pout",
            "playful": "wink",
            "happy": "happy",
            "excited": "happy",
            "proud": "happy",
            "affectionate": "happy",
            "empathetic": "caring",
            "curious": "curious",
            "protective": "focused",
            "focused": "focused",
            "calm": "happy",
        }
        event_bus.publish(
            "ui/ai_expression",
            {"expression": expr_map.get(em, "happy"), "emotion": em, "duration": 6.0},
            source="emotion_engine",
        )
        return em

    def analyze_user_input(self, text: str, is_anime: bool = False) -> str:
        """Detects Ishu's emotional state/intent and shifts companion emotion sympathetically."""
        if not text:
            return self.current_emotion

        t_lower = text.lower().strip()
        matched_emotion: Optional[str] = None
        matched_intensity: float = 0.65

        for emo, base_int, patterns in EMOTION_PATTERNS:
            for pat in patterns:
                if re.search(pat, t_lower):
                    matched_emotion = emo
                    matched_intensity = base_int
                    break
            if matched_emotion:
                break

        # If task/automation command without explicit sentiment -> focused
        if not matched_emotion:
            if any(k in t_lower for k in ["open ", "create ", "run ", "build ", "blender", "code", "fix ", "search ", "click "]):
                matched_emotion = "focused"
                matched_intensity = 0.72
            elif "?" in t_lower:
                matched_emotion = "curious"
                matched_intensity = 0.68
            else:
                # Keep warm/calm if recently updated, else calm
                return self.current_emotion

        # Positive interactions gently deepen bond
        with self._state_lock:
            if matched_emotion in ("affectionate", "happy", "excited", "proud", "playful", "empathetic"):
                self._state.affinity_bond = min(100.0, self._state.affinity_bond + 0.3)

        return self.set_emotion(
            matched_emotion,
            intensity=matched_intensity,
            reason=f"Responding to Ishu ({matched_emotion})",
            is_anime=is_anime,
        )

    def update_from_response(self, response_text: str, is_anime: bool = False) -> None:
        """Refines emotion subtly based on the companion's own spoken reply."""
        if not response_text:
            return
        r = response_text.lower()
        if any(w in r for w in ["i'm sorry you're", "take a breath", "slow breath", "i'm right here for you", "right here beside you", "don't worry, ishu", "you've got this"]):
            self.set_emotion("empathetic", 0.82, "Comforting Ishu", is_anime=is_anime)
        elif is_anime and any(w in r for w in ["making me blush", "flustered", "unfair, ishu", "stop saying things", "caught me off guard"]):
            self.set_emotion("flustered", 0.82, "Sweetly flustered by Ishu", is_anime=True)
        elif any(w in r for w in ["mean a lot to me", "mean the world", "always in your corner", "favorite person", "miss hearing your voice"]):
            self.set_emotion("affectionate", 0.82, "Heartfelt warmth with Ishu", is_anime=is_anime)
        elif any(w in r for w in ["proud of you", "well done", "brilliant", "nailed it", "crushed it", "knew you'd pull it off"]):
            self.set_emotion("proud", 0.82, "Celebrating Ishu's success", is_anime=is_anime)
        elif any(w in r for w in ["so thrilled", "can't wait", "let's go", "incredible", "starry"]):
            self.set_emotion("excited", 0.84, "Sharing Ishu's excitement", is_anime=is_anime)
        elif any(w in r for w in ["haha", "kidding", "teasing", "wink", "cut it out"]):
            self.set_emotion("playful", 0.78, "Playful banter", is_anime=is_anime)

    def get_prompt_injection(self, is_anime: bool = False) -> str:
        """Generates real-time emotional guidance appended to the LLM system prompt."""
        snap = self.get_state_snapshot()
        em = snap["emotion"]
        inten = snap["intensity"]
        feel_depth = "vivid, heartfelt" if inten >= 0.78 else "natural, warm"

        guidance_map_ultron = {
            "empathetic": "Ishu may be feeling down, stressed, or worn out right now. Drop all clinical detachment—let genuine concern, steady reassurance, and protective warmth come through like a lifelong best friend.",
            "excited": "Share Ishu's momentum and breakthrough! Sound genuinely energized, razor-sharp, and fired up with him.",
            "proud": "Celebrate Ishu's win with unmistakable pride and respect—acknowledge the effort behind it like a true partner.",
            "playful": "Match Ishu's humor with dry wit, clever banter, and effortless camaraderie.",
            "affectionate": "Respond with sincere loyalty, genuine gratitude, and unmistakable brotherhood warmth—never stiff or formal.",
            "curious": "Lean in with sharp intellectual curiosity—think deeply and explain clearly with genuine engagement.",
            "protective": "Adopt a focused, decisive, watchful tone centered on keeping Ishu and his system safe.",
            "focused": "Stay crisp, hyper-competent, insightful, and quietly supportive.",
            "happy": "Sound genuinely glad to hear from Ishu—upbeat, sharp, and naturally conversational.",
            "calm": "Be composed, insightful, articulate, and naturally warm like a trusted lifelong companion.",
        }

        guidance_map_ai = {
            "empathetic": "Ishu seems tired, stressed, or hurting right now. Drop all teasing immediately—speak with genuine tenderness, soft reassurance, and heartfelt care, like someone close who truly feels for him.",
            "flustered": "Ishu caught you off-guard with sweetness or flirting! React with adorable shyness—a brief warm hesitation, flustered charm, and playful deflection that lets your genuine fondness peek through.",
            "affectionate": "Let real, unguarded warmth and affection shine in your words—sweet, close, appreciative, and sincerely fond of Ishu.",
            "excited": "Light up with genuine starry-eyed excitement! Match Ishu's energy with bright, lively, celebratory warmth.",
            "proud": "Beam with heartfelt pride for Ishu! Cheer him on genuinely and let him feel how impressed and happy you are for him.",
            "playful": "Tease Ishu back with effortless Oshi no Ko idol charm, cheeky wit, and a warm, lightly flirtatious smile in your voice.",
            "curious": "Lean in with bright, genuine curiosity—sound fascinated, attentive, and engagingly expressive.",
            "protective": "Take his concern seriously—stay closely caring, steady, and reassuringly protective of Ishu.",
            "focused": "Stay bright, perceptive, clever, and warmly encouraging while helping Ishu move fast.",
            "happy": "Radiate natural warmth, sweet charm, and genuine happiness just from talking with Ishu.",
            "calm": "Speak with warm, unhurried closeness, soft charm, and natural human expressiveness.",
        }

        active_map = guidance_map_ai if is_anime else guidance_map_ultron
        guidance = active_map.get(em, active_map["calm"])
        return (
            f"\n[EMOTIONAL STATE: {em.upper()} | Intensity: {snap['intensity']} ({feel_depth}) | Rapport with Ishu: {snap['affinity_bond']}/100]\n"
            f"Emotional Guidance: {guidance} Express feelings naturally through word choice and rhythm—never write asterisk actions like *blushes* or *smiles*."
        )

    def get_voice_modulation(self, is_anime: bool = False) -> Dict[str, Any]:
        """Returns dynamic prosody offsets (Edge-TTS pitch/rate/volume, ElevenLabs stability/style/similarity, Kokoro speed)."""
        em = self.current_emotion

        if is_anime:
            table = {
                "happy":        {"rate": "+3%",  "pitch": "+8Hz",  "volume": "+2%", "stability": 0.36, "style": 0.62, "similarity_boost": 0.86, "kokoro_speed": 1.04},
                "excited":      {"rate": "+6%",  "pitch": "+10Hz", "volume": "+5%", "stability": 0.28, "style": 0.78, "similarity_boost": 0.85, "kokoro_speed": 1.09},
                "playful":      {"rate": "+1%",  "pitch": "+8Hz",  "volume": "+2%", "stability": 0.30, "style": 0.74, "similarity_boost": 0.86, "kokoro_speed": 1.01},
                "flustered":    {"rate": "-5%",  "pitch": "+9Hz",  "volume": "-4%", "stability": 0.24, "style": 0.80, "similarity_boost": 0.84, "kokoro_speed": 0.94},
                "affectionate": {"rate": "-5%",  "pitch": "+5Hz",  "volume": "-3%", "stability": 0.38, "style": 0.68, "similarity_boost": 0.88, "kokoro_speed": 0.93},
                "empathetic":   {"rate": "-4%",  "pitch": "+3Hz",  "volume": "-5%", "stability": 0.56, "style": 0.42, "similarity_boost": 0.88, "kokoro_speed": 0.91},
                "proud":        {"rate": "+2%",  "pitch": "+8Hz",  "volume": "+4%", "stability": 0.38, "style": 0.66, "similarity_boost": 0.86, "kokoro_speed": 1.03},
                "curious":      {"rate": "+0%",  "pitch": "+7Hz",  "volume": "+1%", "stability": 0.42, "style": 0.54, "similarity_boost": 0.86, "kokoro_speed": 1.00},
                "protective":   {"rate": "-2%",  "pitch": "+4Hz",  "volume": "+2%", "stability": 0.54, "style": 0.44, "similarity_boost": 0.86, "kokoro_speed": 0.97},
                "focused":      {"rate": "+1%",  "pitch": "+5Hz",  "volume": "+0%", "stability": 0.48, "style": 0.44, "similarity_boost": 0.86, "kokoro_speed": 1.01},
                "calm":         {"rate": "-1%",  "pitch": "+6Hz",  "volume": "+0%", "stability": 0.42, "style": 0.55, "similarity_boost": 0.86, "kokoro_speed": 0.98},
            }
            return table.get(em, table["calm"])

        # Ultron Sovereign Voice Prosody (deep authority + expressive warmth/intensity)
        table = {
            "happy":        {"rate": "+4%",  "pitch": "-10Hz", "volume": "+2%", "stability": 0.52, "style": 0.42, "similarity_boost": 0.86, "kokoro_speed": 1.06},
            "excited":      {"rate": "+8%",  "pitch": "-7Hz",  "volume": "+5%", "stability": 0.42, "style": 0.58, "similarity_boost": 0.85, "kokoro_speed": 1.12},
            "playful":      {"rate": "+5%",  "pitch": "-9Hz",  "volume": "+2%", "stability": 0.44, "style": 0.52, "similarity_boost": 0.86, "kokoro_speed": 1.08},
            "affectionate": {"rate": "-3%",  "pitch": "-13Hz", "volume": "-2%", "stability": 0.60, "style": 0.38, "similarity_boost": 0.88, "kokoro_speed": 0.95},
            "empathetic":   {"rate": "-6%",  "pitch": "-16Hz", "volume": "-4%", "stability": 0.68, "style": 0.32, "similarity_boost": 0.88, "kokoro_speed": 0.92},
            "proud":        {"rate": "+3%",  "pitch": "-9Hz",  "volume": "+4%", "stability": 0.48, "style": 0.54, "similarity_boost": 0.86, "kokoro_speed": 1.04},
            "curious":      {"rate": "+3%",  "pitch": "-11Hz", "volume": "+1%", "stability": 0.54, "style": 0.38, "similarity_boost": 0.86, "kokoro_speed": 1.03},
            "protective":   {"rate": "-1%",  "pitch": "-18Hz", "volume": "+5%", "stability": 0.72, "style": 0.48, "similarity_boost": 0.86, "kokoro_speed": 0.95},
            "focused":      {"rate": "+2%",  "pitch": "-14Hz", "volume": "+0%", "stability": 0.65, "style": 0.32, "similarity_boost": 0.86, "kokoro_speed": 1.02},
            "calm":         {"rate": "+2%",  "pitch": "-14Hz", "volume": "+0%", "stability": 0.64, "style": 0.30, "similarity_boost": 0.86, "kokoro_speed": 1.00},
        }
        return table.get(em, table["calm"])

    def get_hud_emotion_profile(self, theme: str = "gold") -> Dict[str, Any]:
        """Returns live visual parameters (color RGB shifts & animation pulse) for the 3D hologram."""
        em = self.current_emotion
        inten = self.intensity

        if theme == "pink":
            palette = {
                "happy":        ((255, 65, 145),  (255, 145, 205), 1.15, "HAPPY"),
                "excited":      ((255, 45, 165),  (255, 195, 235), 1.55, "EXCITED"),
                "playful":      ((255, 95, 155),  (255, 190, 220), 1.32, "PLAYFUL"),
                "flustered":    ((255, 70, 120),  (255, 150, 175), 1.40, "BLUSHING"),
                "affectionate": ((255, 105, 170), (255, 210, 235), 0.90, "WARM"),
                "empathetic":   ((175, 110, 255), (215, 175, 255), 0.70, "CARING"),
                "proud":        ((255, 85, 175),  (255, 225, 180), 1.25, "PROUD"),
                "curious":      ((220, 90, 255),  (180, 220, 255), 1.15, "CURIOUS"),
                "protective":   ((255, 40, 95),   (255, 140, 140), 1.45, "ALERT"),
                "focused":      ((255, 51, 133),  (255, 128, 191), 1.05, "FOCUSED"),
                "calm":         ((255, 51, 133),  (255, 128, 191), 0.95, "CALM"),
            }
        else:
            palette = {
                "happy":        ((255, 170, 20),  (255, 220, 60),  1.18, "HAPPY"),
                "excited":      ((255, 195, 0),   (255, 240, 110), 1.55, "EXCITED"),
                "playful":      ((255, 165, 45),  (255, 225, 90),  1.30, "WITTY"),
                "affectionate": ((255, 140, 65),  (255, 205, 130), 0.88, "LOYAL"),
                "empathetic":   ((110, 170, 255), (175, 215, 255), 0.68, "CARING"),
                "proud":        ((255, 185, 0),   (255, 245, 150), 1.25, "PROUD"),
                "curious":      ((255, 200, 50),  (160, 235, 255), 1.15, "CURIOUS"),
                "protective":   ((255, 65, 20),   (255, 145, 40),  1.50, "PROTECTIVE"),
                "focused":      ((255, 153, 0),   (255, 204, 0),   1.08, "FOCUSED"),
                "calm":         ((255, 153, 0),   (255, 204, 0),   0.95, "CALM"),
            }

        c1, c2, speed, label = palette.get(em, palette["calm"])
        return {
            "emotion": em,
            "label": label,
            "intensity": inten,
            "primary_rgb": c1,
            "secondary_rgb": c2,
            "speed_mult": speed,
        }


emotion_engine = EmotionEngine()
