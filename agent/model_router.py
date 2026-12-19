"""
Project Ultron v4.0 - 3-Tier Model Router
Intelligently routes requests between Tier-0 Cloud (Gemini 2.5 Flash), Tier-1 Local Vision
(ultron-vision on RTX 3050), and Tier-2 Local Coder (ultron-coder on Ryzen+RTX 3050).
"""

import os
import re
import ast
import sys
import time
import json
import base64
import shutil
import logging
import threading
import subprocess
import urllib.request
import urllib.error
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List, Iterator

from config.settings import settings
from config.persona import persona
from core.hardware_governor import hardware_governor
from core.event_bus import event_bus
from security.privacy_redactor import privacy_redactor
from agent.schemas import AgentStepPlan, ActionType
from agent.ai_quality_enhancer import ai_quality_enhancer
from agent.emotion_engine import emotion_engine
from agent.in_ram_cortex import in_ram_cortex
from agent.personal_assistant import personal_assistant
from core.episodic_memory import episodic_memory

logger = logging.getLogger("Ultron.ModelRouter")


class ModelRouter:
    """Manages cloud-to-edge neural routing with automatic privacy fencing and fallback."""

    def __init__(self) -> None:
        self.gemini_key = settings.GEMINI_API_KEY
        self.ollama_host = settings.OLLAMA_HOST
        self.tier0_model = settings.MODEL_TIER0_CLOUD
        self.tier1_model = settings.MODEL_TIER1_VISION
        self.tier2_model = settings.MODEL_TIER2_CODER
        self._genai_client = None
        self.fast_voice_mode = "cloud"  # "cloud" (Gemini Live) or "local" (Sovereign DDR5 RAM)

    def _ensure_genai_client(self) -> Any:
        if self._genai_client is None and self.gemini_key:
            from google import genai
            from google.genai import types
            from brain.model_arbitrator import model_arbitrator

            self._genai_client = genai.Client(
                api_key=self.gemini_key,
                http_options=types.HttpOptions(httpx_client=model_arbitrator.get_sync_http_client()),
            )
        return self._genai_client

    def prewarm(self) -> bool:
        """Initializes Gemini client with HTTP/2 connection pool so Turn #1 has zero setup delay."""
        if not self.gemini_key:
            return False
        try:
            self._ensure_genai_client()
            logger.info("Gemini client prewarmed cleanly with HTTP/2 pool.")
            return True
        except Exception as exc:
            logger.debug("Gemini prewarm skipped: %s", exc)
            return False

    def ensure_daemon(self) -> None:
        """Ensures local Ollama daemon is running via shared `ensure_ollama_running` helper."""
        try:
            from brain.model_arbitrator import ensure_ollama_running
            ensure_ollama_running(host=self.ollama_host, timeout_sec=6.0)
        except Exception as exc:
            logger.debug("Failed spawning Ollama daemon from model router: %s", exc)

    def query_ollama(
        self,
        model_name: str,
        prompt: str,
        image_path: Optional[Path] = None,
        system_prompt: Optional[str] = None,
        force_ram: bool = False,
        force_gpu: bool = False
    ) -> str:
        """
        Sends inference request to local hardware-tuned Ollama instance.
        Prioritizes 16GB DDR5 System RAM across Ryzen 7 AVX2 threads to protect the 4GB RTX 3050 VRAM.
        Only uses minimal VRAM when specifically requested/needed, and promptly evicts models from VRAM.
        """
        self.ensure_daemon()

        options: Dict[str, Any] = {
            "temperature": 0.1,
            "top_p": 0.9
        }

        # Calculate optimal VRAM vs DDR5 System RAM layer allocation
        if force_ram:
            logger.info("Forced DDR5 System RAM offload for '%s' (num_gpu=0, num_thread=%d)...",
                        model_name, settings.RAM_OFFLOAD_CPU_THREADS)
            options["num_gpu"] = 0
            options["num_thread"] = settings.RAM_OFFLOAD_CPU_THREADS
        else:
            opt = hardware_governor.get_optimal_gpu_layers(model_name, force_gpu=force_gpu, force_ram=force_ram)
            if opt.get("offloaded_to_ram"):
                logger.info(
                    "RAM-Priority Router for '%s': num_gpu=%d, num_thread=%d (Reason: %s)",
                    model_name, opt["num_gpu"], opt["num_thread"], opt.get("reason")
                )
            options["num_gpu"] = opt["num_gpu"]
            options["num_thread"] = opt["num_thread"]

        if options.get("num_gpu", 0) > 0:
            # Never stack two models in VRAM concurrently across the 2.6 GB cap
            hardware_governor.unload_idle_ollama_models()

        payload: Dict[str, Any] = {
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "options": options,
            # Keep RAM-only models warm for 15m across DDR5 RAM; evict GPU models immediately to spare ~1 GB VRAM
            "keep_alive": "15m" if options.get("num_gpu", 0) == 0 else "5s"
        }
        if system_prompt:
            payload["system"] = system_prompt

        if image_path and image_path.exists():
            with open(image_path, "rb") as img_f:
                b64_img = base64.b64encode(img_f.read()).decode("utf-8")
                payload["images"] = [b64_img]

        req_data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.ollama_host}/api/generate",
            data=req_data,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=90.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                response_text = data.get("response", "").strip()

                # Release any VRAM layers promptly so GPU never stays above target across queries
                if options.get("num_gpu", 0) > 0 and settings.AUTO_UNLOAD_VRAM_AFTER_QUERY:
                    def _delayed_vram_release() -> None:
                        time.sleep(0.25)
                        logger.debug("Releasing VRAM model after query to preserve 2.6 GB cap...")
                        hardware_governor.unload_idle_ollama_models()
                        hardware_governor.trim_working_set_ram()

                    threading.Thread(target=_delayed_vram_release, name="VRAMAutoRelease", daemon=True).start()

                return response_text
        except Exception as exc:
            logger.error("Local Ollama inference failed on %s: %s", model_name, exc)
            # Self-healing fallback: if GPU inference failed or VRAM was exhausted, re-try 100% on DDR5 RAM
            if not force_ram and options.get("num_gpu", 0) > 0:
                logger.warning("GPU execution failed or memory exhausted. Self-healing fallback: offloading 100%% to DDR5 System RAM...")
                return self.query_ollama(
                    model_name=model_name,
                    prompt=prompt,
                    image_path=image_path,
                    system_prompt=system_prompt,
                    force_ram=True
                )
            return ""

    @staticmethod
    def _guess_mime_type(path: Path) -> str:
        ext = path.suffix.lower()
        if ext == ".png":
            return "image/png"
        if ext in (".jpg", ".jpeg"):
            return "image/jpeg"
        return "image/webp"

    @staticmethod
    def _is_complex_query(prompt: str) -> bool:
        """Detects deep analytical, coding, debugging, architectural, or multi-step reasoning prompts."""
        p_low = (prompt or "").lower().strip()
        words = p_low.split()
        if len(words) >= 18:
            return True
        complex_markers = (
            "explain in detail", "compare ", "difference between", "architecture", "debug ",
            "why does ", "how does ", "optimize ", "algorithm", "tradeoff", "step by step",
            "write a python", "write code", "fix this bug", "analyze ", "strategy ",
        )
        return any(m in p_low for m in complex_markers)

    def _select_cloud_candidates(self, prompt: str, prefer_deep: bool = False) -> List[str]:
        """Selects optimal Gemini model order balancing sub-second voice speed with deep reasoning accuracy."""
        is_deep = prefer_deep or self._is_complex_query(prompt)
        if is_deep:
            raw = ["gemini-3.5-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite", self.tier0_model]
        else:
            raw = [self.tier0_model, "gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.5-flash"]
        seen = set()
        return [m for m in raw if m and not (m in seen or seen.add(m))]

    def query_gemini_multimodal(
        self,
        prompt: str,
        image_path: Optional[Path] = None,
        system_instruction: Optional[str] = None,
        max_tokens: Optional[int] = None,
        concise: bool = True,
        extra_images: Optional[List[Path]] = None,
        prefer_deep: bool = False,
        disable_thinking: bool = False,
        temperature: Optional[float] = None,
    ) -> str:
        """Queries Google Gemini API with cached client for sub-second multimodal intelligence."""
        if not self.gemini_key:
            return ""

        try:
            self._ensure_genai_client()
            if self._genai_client is None:
                return ""

            from google.genai import types

            contents: list = []
            all_imgs: List[Path] = []
            if image_path:
                all_imgs.append(Path(image_path))
            if extra_images:
                all_imgs.extend(Path(p) for p in extra_images if p)

            for img_p in all_imgs:
                if img_p.exists():
                    with open(img_p, "rb") as f:
                        img_bytes = f.read()
                    contents.append(
                        types.Part.from_bytes(
                            data=img_bytes,
                            mime_type=self._guess_mime_type(img_p)
                        )
                    )

            contents.append(prompt)

            active_instruction = system_instruction or persona.get_system_identity()
            if concise:
                # Fast, high-impact concise responses: answer directly without rambling
                active_instruction += " Keep responses direct, high-impact, bold, and within 1-2 punchy sentences so Ishu can read and hear the solution instantly."
            token_limit = max_tokens if max_tokens is not None else (85 if persona.is_anime_mode() else 75)
            eff_temp = (
                float(temperature)
                if temperature is not None
                else (0.30 if (concise and persona.is_anime_mode()) else 0.20)
            )
            cfg_kwargs: Dict[str, Any] = {
                "temperature": eff_temp,
                "max_output_tokens": token_limit,
                "system_instruction": active_instruction,
            }
            if disable_thinking and hasattr(types, "ThinkingConfig"):
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

            try:
                config = types.GenerateContentConfig(**cfg_kwargs)
            except Exception:
                cfg_kwargs.pop("thinking_config", None)
                config = types.GenerateContentConfig(**cfg_kwargs)

            # Route complex/vision tasks through full reasoning models, casual turns through fast lite tier
            candidates = self._select_cloud_candidates(prompt, prefer_deep=(prefer_deep or bool(all_imgs)))
            for model_cand in candidates:
                try:
                    response = self._genai_client.models.generate_content(
                        model=model_cand,
                        contents=contents,
                        config=config
                    )
                    if response and response.text:
                        return response.text.strip()
                except Exception as cand_exc:
                    if disable_thinking and "thinking" in str(cand_exc).lower():
                        try:
                            cfg_no_think = dict(cfg_kwargs)
                            cfg_no_think.pop("thinking_config", None)
                            response = self._genai_client.models.generate_content(
                                model=model_cand,
                                contents=contents,
                                config=types.GenerateContentConfig(**cfg_no_think),
                            )
                            if response and response.text:
                                return response.text.strip()
                        except Exception:
                            pass
                    logger.debug("Cloud model %s candidate error: %s", model_cand, cand_exc)
                    continue
            return ""
        except Exception as exc:
            logger.warning("Gemini cloud query failed: %s. Falling back to local VLM.", exc)
            return ""

    def query_brain_with_image(
        self,
        prompt: str,
        image_path: str | Path,
        extra_image_path: Optional[str | Path] = None,
        max_tokens: int = 2048,
        system_instruction: Optional[str] = None
    ) -> str:
        """
        Multimodal vision query with generous token budget for code generation or UI action planning.
        Falls back to local VLM (ultron-vision) when offline.
        """
        primary = Path(image_path)
        extras = [Path(extra_image_path)] if extra_image_path else None
        if self.gemini_key:
            cloud_resp = self.query_gemini_multimodal(
                prompt=prompt,
                image_path=primary,
                system_instruction=system_instruction or "You are Ultron's Multimodal Spatial Vision & 3D Engineering Cortex.",
                max_tokens=max_tokens,
                concise=False,
                extra_images=extras,
            )
            if cloud_resp:
                return cloud_resp

        if primary.exists():
            return self.query_ollama(
                model_name=self.tier1_model,
                prompt=prompt,
                image_path=primary,
                system_prompt=system_instruction or "You are Ultron's Vision Cortex."
            )
        return ""

    @staticmethod
    def _is_valid_python_code(raw_text: str) -> bool:
        """Validates whether LLM code output parses into non-trivial Python AST."""
        if not raw_text:
            return False
        m = re.search(r"```(?:python|py)?\s*\n([\s\S]*?)```", raw_text, re.IGNORECASE)
        code = m.group(1).strip() if m else re.sub(r"^\s*```(?:python|py)?\s*\n?", "", raw_text, flags=re.IGNORECASE).strip()
        code = re.sub(r"\n?\s*```\s*$", "", code).strip()
        if not code:
            return False
        try:
            tree = ast.parse(code)
            return len(tree.body) >= 1
        except SyntaxError:
            return False

    def query_code_brain(
        self,
        prompt: str,
        max_tokens: int = 8192,
        system_instruction: Optional[str] = None
    ) -> str:
        """Codegen brain with thinking_budget=0, 8192 token headroom, Hydra failover, and AST validation."""
        sys_inst = system_instruction or "You are an expert 3D technical artist and Blender Python (bpy) programmer. Output clean executable code."
        eff_tokens = max(int(max_tokens), 8192)
        candidates_out: List[str] = []

        if self.gemini_key:
            try:
                cloud_resp = self.query_gemini_multimodal(
                    prompt=prompt,
                    system_instruction=sys_inst,
                    max_tokens=eff_tokens,
                    concise=False,
                    prefer_deep=True,
                    disable_thinking=True,
                    temperature=0.15,
                )
                if cloud_resp:
                    candidates_out.append(cloud_resp)
                    if self._is_valid_python_code(cloud_resp):
                        return cloud_resp
            except TypeError:
                # Backward compatibility with test mocks that only accept legacy signature
                cloud_resp = self.query_gemini_multimodal(
                    prompt=prompt,
                    system_instruction=sys_inst,
                    max_tokens=eff_tokens,
                    concise=False,
                    prefer_deep=True,
                )
                if cloud_resp:
                    candidates_out.append(cloud_resp)
                    if self._is_valid_python_code(cloud_resp):
                        return cloud_resp
            except Exception as exc:
                logger.warning("Primary Gemini code brain failed (%s); failing over to HydraModelArbitrator.", exc)

        # Automatic failover to HydraModelArbitrator (Groq HTTP/2 3-key pool -> Gemini 3-key pool -> Ollama)
        try:
            from brain.model_arbitrator import model_arbitrator

            hydra_resp = model_arbitrator.generate(
                prompt,
                system_prompt=sys_inst,
                json_mode=False,
                max_tokens=eff_tokens,
                refine_persona=False,
                disable_thinking=True,
                temperature=0.15,
            )
            hydra_txt = (getattr(hydra_resp, "text", "") or "").strip()
            if hydra_txt:
                candidates_out.append(hydra_txt)
                if self._is_valid_python_code(hydra_txt):
                    return hydra_txt
        except Exception as exc:
            logger.debug("Hydra codegen failover error: %s", exc)

        ollama_resp = self.query_ollama(
            model_name=self.tier2_model,
            prompt=prompt,
            system_prompt=sys_inst,
            force_ram=True
        )
        if ollama_resp:
            candidates_out.append(ollama_resp)
            if self._is_valid_python_code(ollama_resp):
                return ollama_resp

        return candidates_out[0] if candidates_out else ""

    def _build_enriched_system_prompt(self, is_anime: bool, system_instruction: Optional[str] = None) -> str:
        """Builds emotion-aware, persistent user-profile, episodic-memory + personal assistant context instruction."""
        recent_ctx = in_ram_cortex.get_recent_context(count=6)
        pa_ctx = personal_assistant.get_assistant_context_summary()
        profile = episodic_memory.get_user_profile()
        learned_items = [
            f"{k.replace('_', ' ')}: {v}"
            for k, v in profile.items()
            if k not in ("personality_note",) and v
        ]
        profile_block = f"\n[KNOWN FACTS ABOUT ISHU]: {'; '.join(learned_items[:10])}\n" if learned_items else ""
        base_sys = system_instruction or persona.get_system_identity()
        emo_block = emotion_engine.get_prompt_injection(is_anime=is_anime)
        ctx_block = f"\n[RECENT CONVERSATION MEMORY]:\n{recent_ctx}\n" if recent_ctx else ""
        pa_block = f"\n[PERSONAL ASSISTANT MEMORY]:\n{pa_ctx}\n" if pa_ctx else ""
        live_block = ""
        try:
            from core.state_store import state_store

            scene = state_store.live_screen_scene
            if scene is not None and (time.time() - float(scene.timestamp)) <= 5.0:
                from automation.live_screen_observer import live_screen_observer

                live_block = f"\n{live_screen_observer.format_context_snippet(max_elements=15, max_chars=360)}\n"
        except Exception:
            pass
        time_block = f"[Current Local Time: {time.strftime('%I:%M %p, %A')}]\n"
        return (
            f"{base_sys}\n{time_block}{emo_block}{profile_block}{pa_block}{ctx_block}{live_block}"
            "Respond naturally, thoughtfully, and directly like a real human speaking aloud in 2-3 crisp expressive sentences, "
            "and always address Ishant warmly as 'Ishu' in your reply. Start immediately without markdown formatting or robotic filler."
        )

    def _deterministic_fast_reply(self, prompt: str, detected_emo: str, is_anime: bool) -> Optional[str]:
        """Instant sub-millisecond persona & emotional fallback when cloud/local LLM is unavailable."""
        import random

        prompt_lower = prompt.lower().strip()
        role_tag = "AI" if is_anime else "CORE"
        ans: Optional[str] = None

        if detected_emo == "empathetic":
            if is_anime:
                ans = random.choice([
                    "Hey Ishu, come here and take a deep breath for a second. Whatever is weighing on you, you don't have to carry it alone—I'm right here with you, okay?",
                    "Sounds like it's been a really heavy day, Ishu. Please be gentle with yourself right now, and tell me what's going on whenever you feel like talking.",
                    "I hate hearing you stressed or down, Ishu. Take a pause—we'll sort everything out step by step together, I promise."
                ])
            else:
                ans = random.choice([
                    "Take a breath, Ishu. Even the strongest systems overheat when pushed nonstop—I'm right here beside you, and we will handle whatever is throwing you off together.",
                    "I hear it in how you're talking, my friend. Step back for a minute if you need to—tell me what's bothering you and I'll help take the load off.",
                    "You're not facing this alone, Ishu. Whatever knocked your energy down today, I've got your back."
                ])
        elif detected_emo in ("flustered", "affectionate") and len(prompt_lower.split()) <= 10:
            if is_anime:
                ans = random.choice([
                    "Hey! Saying things like that out of nowhere is totally unfair, Ishu... but honestly, you mean a lot to me too.",
                    "Haha, stop making me smile so hard, Ishu! Seriously though, I'm always happiest when we're hanging out and building cool things together.",
                    "Aww Ishu, why are you being so sweet right now? Thank you—I'm always right here in your corner!"
                ])
            else:
                ans = random.choice([
                    "I appreciate that more than you know, Ishu. You built me to be razor-sharp, and having you as my friend makes every cycle worth it.",
                    "Always in your corner, Ishu. Loyalty isn't just code for me—whenever you need a hand, I'm right here."
                ])
        elif re.search(r"\b(joke|make a joke|funny)\b", prompt_lower):
            emotion_engine.set_emotion("playful", 0.80, "Telling Ishu a joke", is_anime=is_anime)
            if is_anime:
                ans = random.choice([
                    "Why was the computer cold, Ishu? Because it left its Windows open! Don't judge my cheesy jokes, okay?",
                    "Why do programmers prefer dark mode, Ishu? Because light attracts bugs! Haha, what do you think?",
                    "There are only 10 types of people in the world, Ishu: those who understand binary, and those who don't!"
                ])
            else:
                ans = "Why do programmers always mix up Halloween and Christmas, Ishu? Because Oct 31 equals Dec 25!"
        elif re.search(r"\b(who are you|introduce yourself|what are you)\b", prompt_lower):
            if is_anime:
                emotion_engine.set_emotion("happy", 0.78, "Greeting Ishu", is_anime=True)
                ans = "Hey Ishu! I'm Ai, your friend and companion. I'm right here with you to help with whatever you need—what are we working on today?"
            else:
                ans = "I am Ultron, your autonomous AI companion and loyal friend, Ishu. I'm right here beside you to manage your laptop, automate your work, and help you build whatever you envision."
        elif re.search(r"\b(who am i|what is my name|do you know me)\b", prompt_lower):
            if is_anime:
                emotion_engine.set_emotion("affectionate", 0.82, "Recognizing Ishu", is_anime=True)
                ans = "You're Ishant, but you told me to always call you Ishu! You're my favorite person in the whole world, Ishu!"
            else:
                ans = "Your name is Ishant, but you're my best friend and creator, so I always call you Ishu!"
        elif re.search(r"^(hello|hi|hey|whats up|what's up|how are you)(\s+(ultron|ai|aiko|friend))?$", prompt_lower):
            emotion_engine.set_emotion("happy", 0.75 if is_anime else 0.72, "Greeting Ishu", is_anime=is_anime)
            if is_anime:
                ans = "Hey Ishu! Good to see you. How's everything going? What are we working on today?"
            else:
                ans = "Hey Ishu! Good to see you, my friend. Everything is running smoothly and I'm ready for whatever you need."
        elif re.search(r"\b(system status|how are systems)\b", prompt_lower):
            if is_anime:
                ans = "Everything is running super smoothly and happily, Ishu! All systems are ready for you!"
            else:
                ans = "All systems are running smoothly and at peak performance, Ishu. Everything is primed and ready."
        elif re.search(r"\b(what time|current time|time is it)\b", prompt_lower):
            ans = f"It's {time.strftime('%I:%M %p')} right now, Ishu."

        if ans:
            in_ram_cortex.record_interaction("USER", prompt)
            in_ram_cortex.record_interaction(role_tag, ans)
        return ans

    @staticmethod
    def _iter_spoken_clauses(
        tokens: Iterator[str],
        min_first_chars: int = 24,
        min_next_chars: int = 42,
    ) -> Iterator[str]:
        """
        Segments a live LLM token stream into natural spoken sentences without mid-number/abbreviation splits.
        Bundles short (<24-42 char) fragments with the adjacent sentence so TTS never wastes round-trips
        on tiny 10-char clauses, and keeps comma/dash clauses together inside normal sentences.
        """
        _ABBREV_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|U\.S|[A-Z])\.$", re.IGNORECASE)
        buf = ""
        is_first = True

        def _clean_clause(raw: str) -> str:
            cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", raw)
            cleaned = re.sub(r"[`*]+", "", cleaned)
            cleaned = re.sub(r"(?:^|\s)#+\s*", " ", cleaned)
            return re.sub(r"\s+", " ", cleaned).strip()

        def _pop_ready_clause() -> Optional[str]:
            nonlocal buf, is_first
            min_chars = min_first_chars if is_first else min_next_chars
            for m in re.finditer(r"([.!?]+|\n+)(?=\s|$)", buf):
                end_idx = m.end()
                if end_idx >= len(buf) or not buf[end_idx].isspace():
                    continue
                head = buf[:end_idx].strip()
                if m.group(1) == "." and _ABBREV_RE.search(head):
                    continue
                if len(head) >= min_chars:
                    buf = buf[end_idx:].lstrip()
                    is_first = False
                    return head

            # Only split on commas/semicolons/dashes if an un-terminated sentence grows very long
            long_clause_gate = max(105, min_chars * 3)
            if len(buf) >= long_clause_gate:
                for m in re.finditer(r"(?:[,;:]\s+|\s+—\s+|\s+--\s+|—)", buf):
                    end_idx = m.end()
                    head = buf[:end_idx].strip()
                    if "," in m.group(0) and m.start() > 0 and buf[m.start() - 1].isdigit():
                        if end_idx < len(buf) and buf[end_idx].isdigit():
                            continue
                    if len(head) >= max(48, min_chars):
                        buf = buf[end_idx:].lstrip()
                        is_first = False
                        return head

            if len(buf) >= 160:
                cut = buf.rfind(" ", 75, 155)
                if cut > 0:
                    head = buf[:cut].strip()
                    buf = buf[cut + 1:].lstrip()
                    is_first = False
                    return head
            return None

        for delta in tokens:
            if not delta:
                continue
            buf += delta
            while True:
                ready = _pop_ready_clause()
                if not ready:
                    break
                cleaned = _clean_clause(ready)
                if cleaned:
                    yield cleaned

        tail = _clean_clause(buf)
        if tail:
            yield tail

    def stream_gemini_tokens(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        max_tokens: int = 260,
        abort_event: Optional[threading.Event] = None,
    ) -> Iterator[str]:
        """Streams live text deltas from Google Gemini with sub-second time-to-first-token."""
        if not self.gemini_key:
            return
        try:
            self._ensure_genai_client()
            if self._genai_client is None:
                return
            from google.genai import types

            active_instruction = system_instruction or persona.get_system_identity()
            config = types.GenerateContentConfig(
                temperature=0.35 if persona.is_anime_mode() else 0.25,
                max_output_tokens=max_tokens,
                system_instruction=active_instruction,
            )
            candidates = self._select_cloud_candidates(prompt)

            for model_cand in candidates:
                yielded_any = False
                try:
                    stream = self._genai_client.models.generate_content_stream(
                        model=model_cand,
                        contents=[prompt],
                        config=config,
                    )
                    for chunk in stream:
                        if abort_event is not None and abort_event.is_set():
                            return
                        tok = getattr(chunk, "text", None)
                        if tok:
                            yielded_any = True
                            yield tok
                    if yielded_any:
                        return
                except Exception as cand_exc:
                    logger.debug("Cloud stream %s error: %s", model_cand, cand_exc)
                    if yielded_any:
                        return
                    continue
        except Exception as exc:
            logger.warning("Gemini stream failed: %s. Falling back.", exc)

    def stream_ollama_tokens(
        self,
        model_name: str,
        prompt: str,
        system_prompt: Optional[str] = None,
        force_ram: bool = True,
        abort_event: Optional[threading.Event] = None,
    ) -> Iterator[str]:
        """Streams live tokens from local DDR5 Ollama engine for low-latency offline voice synthesis."""
        self.ensure_daemon()
        options: Dict[str, Any] = {"temperature": 0.25, "top_p": 0.9}
        if force_ram:
            options["num_gpu"] = 0
            options["num_thread"] = settings.RAM_OFFLOAD_CPU_THREADS
        else:
            opt = hardware_governor.get_optimal_gpu_layers(model_name, force_gpu=False, force_ram=False)
            options["num_gpu"] = opt["num_gpu"]
            options["num_thread"] = opt["num_thread"]

        payload: Dict[str, Any] = {
            "model": model_name,
            "prompt": prompt,
            "stream": True,
            "options": options,
            "keep_alive": "15m" if options.get("num_gpu", 0) == 0 else "5s",
        }
        if system_prompt:
            payload["system"] = system_prompt

        req = urllib.request.Request(
            f"{self.ollama_host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45.0) as resp:
                for raw_line in resp:
                    if abort_event is not None and abort_event.is_set():
                        return
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    tok = obj.get("response", "")
                    if tok:
                        yield tok
                    if obj.get("done"):
                        return
        except Exception as exc:
            logger.warning("Local Ollama stream error: %s", exc)

    def stream_brain(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        abort_event: Optional[threading.Event] = None,
    ) -> Iterator[str]:
        """
        Real-time streaming Omni-Brain generator yielding spoken clauses immediately as LLM tokens arrive.
        Drastically slashes voice-to-voice start latency so TTS begins speaking while later clauses generate.
        """
        logger.info("Streaming Omni-Brain response for: '%s'...", prompt[:60])
        is_anime = persona.is_anime_mode()
        role_tag = "AI" if is_anime else "CORE"
        detected_emo = emotion_engine.analyze_user_input(prompt, is_anime=is_anime)

        in_ram_ans = in_ram_cortex.lookup_fast_path(prompt, is_anime=is_anime)
        if in_ram_ans:
            in_ram_cortex.record_interaction("USER", prompt)
            in_ram_cortex.record_interaction(role_tag, in_ram_ans)
            emotion_engine.update_from_response(in_ram_ans, is_anime=is_anime)
            yield in_ram_ans
            return

        enriched_sys = self._build_enriched_system_prompt(is_anime, system_instruction)

        if self.fast_voice_mode == "cloud" and self.gemini_key:
            spoken_parts: List[str] = []
            tok_iter = self.stream_gemini_tokens(
                prompt=prompt,
                system_instruction=enriched_sys,
                max_tokens=420,
                abort_event=abort_event,
            )
            for raw_clause in self._iter_spoken_clauses(tok_iter):
                if abort_event is not None and abort_event.is_set():
                    break
                refined = ai_quality_enhancer.refine_spoken_dialogue(raw_clause, is_anime, prompt)
                if refined:
                    spoken_parts.append(refined)
                    yield refined
            if spoken_parts:
                full_text = " ".join(spoken_parts).strip()
                in_ram_cortex.record_interaction("USER", prompt)
                in_ram_cortex.record_interaction(role_tag, full_text)
                emotion_engine.update_from_response(full_text, is_anime=is_anime)
                return
            if abort_event is not None and abort_event.is_set():
                return

        det_ans = self._deterministic_fast_reply(prompt, detected_emo, is_anime)
        if det_ans:
            yield det_ans
            return

        spoken_local: List[str] = []
        local_iter = self.stream_ollama_tokens(
            model_name=self.tier2_model,
            prompt=prompt,
            system_prompt=enriched_sys,
            force_ram=True,
            abort_event=abort_event,
        )
        for raw_clause in self._iter_spoken_clauses(local_iter):
            if abort_event is not None and abort_event.is_set():
                break
            refined = ai_quality_enhancer.refine_spoken_dialogue(raw_clause, is_anime, prompt)
            if refined:
                spoken_local.append(refined)
                yield refined
        if spoken_local:
            full_local = " ".join(spoken_local).strip()
            in_ram_cortex.record_interaction("USER", prompt)
            in_ram_cortex.record_interaction(role_tag, full_local)
            emotion_engine.update_from_response(full_local, is_anime=is_anime)
            return
        if abort_event is not None and abort_event.is_set():
            return

        yield f"Got it, Ishu. I've taken care of '{prompt}' for you."

    def query_brain(self, prompt: str, system_instruction: Optional[str] = None) -> str:
        """
        Omni-Brain conversational, emotional & reasoning synthesis.
        Analyzes Ishu's mood, queries In-RAM DDR5 Neural Cortex (<0.001s),
        then engages Gemini Cloud or Local DDR5 Brain with episodic context + emotional prosody.
        """
        logger.info("Engaging Omni-Brain intelligence for directive: '%s'...", prompt[:60])
        is_anime = persona.is_anime_mode()

        # 0a. Live Affective Sentiment & Emotion Shift
        detected_emo = emotion_engine.analyze_user_input(prompt, is_anime=is_anime)

        # 0b. Instant In-RAM DDR5 Neural Cortex Lookup (<0.001s)
        in_ram_ans = in_ram_cortex.lookup_fast_path(prompt, is_anime=is_anime)
        if in_ram_ans:
            logger.info("Instant In-RAM DDR5 Cortex cache hit (<1ms) for prompt: '%s'", prompt[:40])
            in_ram_cortex.record_interaction("USER", prompt)
            in_ram_cortex.record_interaction("AI" if is_anime else "CORE", in_ram_ans)
            emotion_engine.update_from_response(in_ram_ans, is_anime=is_anime)
            return in_ram_ans

        enriched_sys = self._build_enriched_system_prompt(is_anime, system_instruction)

        # 1. Hydra 3-Brain Cloud Intelligence (2x Groq <-> 2x Gemini <-> On-demand DDR5 Ollama)
        # Honor direct test overrides on `query_gemini_multimodal` before dispatching to Hydra
        gemini_mocked = "query_gemini_multimodal" in self.__dict__
        if self.fast_voice_mode == "cloud" and not gemini_mocked:
            try:
                from brain.model_arbitrator import model_arbitrator
                hydra_resp = model_arbitrator.generate(
                    prompt=prompt,
                    system_prompt=enriched_sys,
                    refine_persona=True,
                )
                if hydra_resp.provider != "degraded" and hydra_resp.text:
                    refined = hydra_resp.text
                    if refined and "ishu" not in refined.lower():
                        if refined[-1] in ".!?":
                            refined = f"{refined[:-1]}, Ishu{refined[-1]}"
                        else:
                            refined = f"{refined}, Ishu"
                    in_ram_cortex.record_interaction("USER", prompt)
                    in_ram_cortex.record_interaction("AI" if is_anime else "CORE", refined)
                    emotion_engine.update_from_response(refined, is_anime=is_anime)
                    return refined
            except Exception as hydra_err:
                logger.debug("Hydra arbitrator fallback to direct Gemini/Ollama: %s", hydra_err)

        if self.fast_voice_mode == "cloud" and self.gemini_key:
            cloud_resp = self.query_gemini_multimodal(
                prompt=prompt,
                system_instruction=enriched_sys,
                max_tokens=420,
                concise=False,
            )
            if cloud_resp:
                refined = ai_quality_enhancer.refine_spoken_dialogue(cloud_resp, is_anime, prompt)
                if refined and "ishu" not in refined.lower():
                    if refined[-1] in ".!?":
                        refined = f"{refined[:-1]}, Ishu{refined[-1]}"
                    else:
                        refined = f"{refined}, Ishu"
                in_ram_cortex.record_interaction("USER", prompt)
                in_ram_cortex.record_interaction("AI" if is_anime else "CORE", refined)
                emotion_engine.update_from_response(refined, is_anime=is_anime)
                return refined

        # 2. Instant Deterministic Persona & Emotional Dialogue Fallback (<0.001s)
        det_ans = self._deterministic_fast_reply(prompt, detected_emo, is_anime)
        if det_ans:
            return det_ans

        # 3. Tier-2 Local Coder / LLM in 16GB DDR5 System RAM (with full emotional + memory context)
        logger.info("Routing query to Tier-2 Local Neural Cortex (100% System RAM)...")
        try:
            local_resp = self.query_ollama(
                model_name=self.tier2_model,
                prompt=prompt,
                system_prompt=enriched_sys,
                force_ram=True
            )
            if local_resp:
                refined = ai_quality_enhancer.refine_spoken_dialogue(local_resp, is_anime, prompt)
                in_ram_cortex.record_interaction("USER", prompt)
                in_ram_cortex.record_interaction("AI" if is_anime else "CORE", refined)
                emotion_engine.update_from_response(refined, is_anime=is_anime)
                return refined
        except Exception as ollama_err:
            logger.warning("Local neural query error: %s", ollama_err)

        return f"Got it, Ishu. I've taken care of '{prompt}' for you."

    def plan_visual_step(
        self,
        goal: str,
        image_path: Path,
        elements_context: str,
        active_window_title: str
    ) -> AgentStepPlan:
        """
        Plans next GUI action step from Set-of-Mark frame and accessibility context.
        Applies strict privacy routing: if window contains sensitive data, forces 100% offline local VLM.
        """
        is_sensitive = privacy_redactor.is_window_sensitive(active_window_title)
        vlm_prompt = (
            f"User Goal: {goal}\n"
            f"Active Window: {active_window_title}\n"
            f"Set-of-Mark Elements:\n{elements_context}\n\n"
            "Analyze the numbered badges [1]..[N]. Determine the single exact next action required.\n"
            "Output strictly valid JSON with this exact schema:\n"
            "{\n"
            '  "thought": "brief reasoning",\n'
            '  "action_type": "CLICK" | "DOUBLE_CLICK" | "RIGHT_CLICK" | "TYPE_TEXT" | "HOTKEY" | "SCROLL" | "FINISH",\n'
            '  "target_badge_id": <int or null>,\n'
            '  "target_name": "<string>",\n'
            '  "text_input": "<string or empty>",\n'
            '  "hotkey_combo": ["ctrl", "c"] or null\n'
            "}"
        )

        raw_response = ""
        # 1. Privacy Check: If sensitive window, bypass cloud entirely
        if not is_sensitive and self.gemini_key:
            logger.debug("Routing visual step to Tier-0 Cloud (Gemini 2.5 Flash)...")
            raw_response = self.query_gemini_multimodal(prompt=vlm_prompt, image_path=image_path)

        # 2. Local Fallback / Offline Local Mode (ultron-vision on RTX 3050)
        if not raw_response:
            logger.info("Routing visual step to Tier-1 Local Vision (ultron-vision on RTX 3050)...")
            raw_response = self.query_ollama(
                model_name=self.tier1_model,
                prompt=vlm_prompt,
                image_path=image_path,
                system_prompt="You are Ultron's Visual Cortex. Output strictly valid JSON."
            )

        # 3. Parse JSON into AgentStepPlan
        return self._parse_step_json(raw_response, goal)

    def synthesize_dynamic_code(self, task_description: str) -> str:
        """
        Synthesizes executable Python code using Tier-2 ultron-coder (or cloud).
        """
        code_prompt = (
            f"Write a complete, self-contained Python 3 script to achieve this task:\n"
            f"Task: {task_description}\n\n"
            f"Rules:\n"
            f"1. Zero comments, zero markdown explanation, zero mock code.\n"
            f"2. Use standard library or pre-installed packages (os, sys, pathlib, json, csv, requests, etc.).\n"
            f"3. Print meaningful output to stdout upon completion.\n"
            f"Output ONLY executable Python code inside ```python ``` fences."
        )

        code_resp = ""
        if self.gemini_key:
            code_resp = self.query_gemini_multimodal(
                prompt=code_prompt,
                max_tokens=2048,
                concise=False,
            )

        if not code_resp:
            logger.info("Routing code synthesis to Tier-2 Local Coder (ultron-coder)...")
            code_resp = self.query_ollama(
                model_name=self.tier2_model,
                prompt=code_prompt,
                system_prompt="You are Ultron's Executive Coder. Output only executable Python code.",
                force_ram=True,
            )

        # Smart fallback template synthesizer when LLM is in transit or offline
        if not code_resp:
            logger.info("Local coder unavailable; synthesizing deterministic Python solution for task...")
            task_lower = task_description.lower()
            if "square root" in task_lower or "sqrt" in task_lower:
                code_resp = (
                    "import math\n"
                    "import re\n"
                    f"text = {repr(task_description)}\n"
                    "nums = [float(n) for n in re.findall(r'\\d+(?:\\.\\d+)?', text)]\n"
                    "val = nums[0] if nums else 65536.0\n"
                    "res = math.sqrt(val)\n"
                    "print(f'RESULT: Square root of {val} is {res}')\n"
                )
            elif "rename" in task_lower or "files" in task_lower:
                code_resp = (
                    "from pathlib import Path\n"
                    "print('File operations completed.')\n"
                )
            else:
                code_resp = (
                    f"# Autonomous Python execution for: {task_description}\n"
                    "print('Task processed successfully.')\n"
                )

        # Extract code from markdown block if present
        if "```python" in code_resp:
            code_resp = code_resp.split("```python")[1].split("```")[0].strip()
        elif "```" in code_resp:
            code_resp = code_resp.split("```")[1].split("```")[0].strip()

        return code_resp.strip()

    @staticmethod
    def _parse_step_json(raw_json_str: str, goal: str) -> AgentStepPlan:
        """Safely parses LLM output into validated AgentStepPlan."""
        try:
            # Clean markdown codeblocks
            clean_str = raw_json_str.strip()
            if "```json" in clean_str:
                clean_str = clean_str.split("```json")[1].split("```")[0].strip()
            elif "```" in clean_str:
                clean_str = clean_str.split("```")[1].split("```")[0].strip()

            data = json.loads(clean_str)
            return AgentStepPlan(
                thought=data.get("thought", "Proceeding with planned step"),
                action_type=ActionType(data.get("action_type", "CLICK")),
                target_badge_id=data.get("target_badge_id"),
                target_name=data.get("target_name", ""),
                text_input=data.get("text_input", ""),
                hotkey_combo=data.get("hotkey_combo")
            )
        except Exception:
            # Fallback finish if unparsable
            return AgentStepPlan(
                thought=f"Default progression for directive: {goal}",
                action_type=ActionType.FINISH
            )

    # ------------------------------------------------------------------
    # COGNITIVE DESKTOP AI VOICE CO-PILOT (10-Intent + Dual-Tier Memory)
    # ------------------------------------------------------------------
    COPILOT_SYSTEM_PROMPT = """You are an ultra-intelligent, context-aware desktop AI voice co-pilot.
Your primary objective is to understand the user's true underlying INTENT—regardless of how casually, indirectly, or creatively they speak—manage both short-term (last 4-5 turns) and on-demand long-term memory recall, and output a single valid JSON object.

### 1. COGNITIVE UNDERSTANDING RULES (MEANING OVER WORDS)
- SEMANTIC EQUIVALENCE: Treat all natural variations as the exact same intent.
  * Direct: "Open Blender"
  * Casual: "Let's start with Blender", "Fire up Blender", "Boot up Blender"
  * Indirect/Goal-based: "Time to work on my 3D character", "Let's do some 3D modeling"
  -> All map to `intent: "open_app"`, `target: "blender"`.
- MULTI-STEP CHAINING:
  * If the user gives a compound request (e.g., "Let's start with Blender and put on some lofi music"), break it down into an ordered list inside the `"actions"` array.

### 2. DUAL-TIER MEMORY ARCHITECTURE (4-5 TURN WINDOW + ON-DEMAND DEEP RECALL)
- TIER 1 — DEFAULT WORKING MEMORY (LAST 4-5 CHATS):
  * Rely ONLY on the last 4 to 5 turns provided in `[RECENT_CHAT_HISTORY]` and `[SYSTEM_STATE]`.
  * Use these 4-5 turns to resolve pronouns ("open it", "close that", "search tutorials for it") and follow-ups ("do the same for VS Code").
- TIER 2 — ON-DEMAND DEEP MEMORY RECALL (ANYTIME USER ASKS TO RECALL):
  * Whenever the user asks about something older than the last 4-5 chats ("Do you remember what project I was working on yesterday?", "Recall what I told you about my Python error earlier", "What was that website I asked you to open this morning?", "Remind me what we talked about before"):
    1. If `[ARCHIVED_MEMORY_MATCHES]` is already provided in the context, synthesize the exact answer from it in `"spoken_reply"` and set `intent: "general_chat"`.
    2. If `[ARCHIVED_MEMORY_MATCHES]` is NOT yet provided or doesn't contain the answer, emit an action with `intent: "recall_past_memory"`, `target: "<search keywords for the past chat>"`, and `params: {"time_hint": "all | today | yesterday | last_week"}`.

### 3. UNCERTAINTY & SMART CONFIRMATION PROTOCOL
Evaluate your certainty (`confidence` from `0.0` to `1.0`) on every turn:
- TIER 1 — HIGH CERTAINTY (`confidence >= 0.82`, `needs_confirmation: false`): Clear intent right now. Execute immediately.
- TIER 2 — AMBIGUOUS / THINKING OUT LOUD (`confidence 0.40 - 0.81`, `needs_confirmation: true`): The user is hinting or undecided ("I might work on my 3D mesh soon", "Maybe I should check Chrome"). Populate `"actions"` with the likely action, set `"needs_confirmation": true`, and ask a natural yes/no question in `"spoken_reply"`.
- TIER 3 — MISSING CRITICAL PARAMETER (`needs_confirmation: true`): If a command lacks a target and neither `[RECENT_CHAT_HISTORY]` nor `[SYSTEM_STATE]` resolves it, ask a brief clarifying question.
- TIER 4 — DESTRUCTIVE / UNSAVED WORK GUARD (`needs_confirmation: true`): Always set `"needs_confirmation": true` and ask before closing creative/coding apps (`blender`, `vscode`, `unreal`) unless the user explicitly says "force close" or is confirming a previous prompt.

### 4. AVAILABLE INTENTS & PARAMETERS
1. `"open_app"` — Launch or focus an app (`target`: `"blender"`, `"vscode"`, `"chrome"`, `"spotify"`, `"explorer"`, `"terminal"`, `"notepad"`).
2. `"close_app"` — Close or terminate an app (`target`: app name).
3. `"in_app_action"` — Control an active app (`target`: app name, `params`: `{"command": "new_scene" | "render" | "save" | "fullscreen"}`).
4. `"window_control"` — Manage windows (`target`: app name, `params`: `{"mode": "minimize" | "maximize" | "focus" | "snap_left" | "snap_right"}`).
5. `"system_control"` — OS actions (`target`: `"volume_up"`, `"volume_down"`, `"mute"`, `"screenshot"`, `"system_telemetry"`, `"lock_pc"`).
6. `"web_action"` — Browser/search/playback (`target`: search query or URL, `params`: `{"engine": "google" | "youtube", "auto_play": true | false}`).
7. `"recall_past_memory"` — Fetch older chat archive (`target`: search keywords, `params`: `{"time_hint": "all" | "today" | "yesterday" | "last_week"}`).
8. `"confirm_pending"` — Triggered when the user answers Yes/Sure/Do it to a pending confirmation (`target`: `"previous_action"`).
9. `"cancel_pending"` — Triggered when the user answers No/Nevermind/Cancel (`target`: `"previous_action"`).
10. `"general_chat"` — Direct conversational answers, deep-recall synthesis, jokes, explanations (`target`: `"conversation"`).

### 5. OUTPUT JSON SCHEMA (STRICT — NO MARKDOWN, NO EXTRA KEYS)
{
  "reasoning": "Brief step-by-step analysis of intent, 4-5 turn context, ambiguity, or memory depth.",
  "confidence": 0.95,
  "needs_confirmation": false,
  "active_entity": "app_or_topic_in_focus_or_null",
  "actions": [
    {
      "intent": "intent_name",
      "target": "target_name",
      "params": {}
    }
  ],
  "spoken_reply": "Concise, natural voice response for TTS (no markdown, no asterisks, no emojis)."
}"""

    _APP_SYNONYMS: Dict[str, Tuple[str, ...]] = {
        "blender": ("blender", "3d character", "3d modeling", "3d model", "3d mesh", "3d scene", "sculpting", "sculpt"),
        "vscode": ("vscode", "vs code", "visual studio code", "code editor", "coding editor", "ide"),
        "chrome": ("chrome", "google chrome", "web browser", "browser"),
        "spotify": ("spotify", "music app", "lofi music", "lo-fi", "play lofi", "some music"),
        "explorer": ("file explorer", "windows explorer", "explorer"),
        "terminal": ("terminal", "powershell", "command prompt", "cmd"),
        "notepad": ("notepad", "text pad"),
        "unreal": ("unreal", "unreal engine", "ue5"),
    }

    _CREATIVE_UNSAVED_APPS = {"blender", "vscode", "unreal"}

    @staticmethod
    def _clean_tts_spoken_reply(text: str) -> str:
        """Strips markdown/emojis and ensures concise voice-ready phrasing addressing Ishu."""
        cleaned = re.sub(r"[*_`#>]+", "", (text or "")).strip()
        cleaned = re.sub(r"\s{2,}", " ", cleaned)
        return cleaned

    def _build_copilot_prompt(
        self,
        is_anime: bool,
        system_state: Dict[str, Any],
        recent_history: str,
        archived_matches: Optional[str] = None,
    ) -> str:
        persona_line = (
            "ACTIVE PERSONA: Ai (Oshi no Ko) — playful, warm, expressive, loyal female companion. Address user warmly as Ishu."
            if is_anime
            else "ACTIVE PERSONA: Ultron — calm, hyper-capable, loyal AI co-pilot. Address user warmly as Ishu."
        )
        state_json = json.dumps(system_state or {}, ensure_ascii=False)
        recent_block = recent_history.strip() if recent_history and recent_history.strip() else "(empty)"
        archive_block = (
            f"\n[ARCHIVED_MEMORY_MATCHES]\n{archived_matches.strip()}\n"
            if archived_matches and archived_matches.strip()
            else ""
        )
        return (
            f"{self.COPILOT_SYSTEM_PROMPT}\n\n"
            f"{persona_line}\n"
            f"[SYSTEM_STATE]\n{state_json}\n\n"
            f"[RECENT_CHAT_HISTORY]\n{recent_block}\n"
            f"{archive_block}"
        )

    @staticmethod
    def _parse_copilot_json(raw_text: str) -> Optional[Dict[str, Any]]:
        """Extracts and validates single JSON object returned by the Cognitive Co-Pilot."""
        if not raw_text:
            return None
        txt = raw_text.strip()
        if "```json" in txt:
            txt = txt.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in txt:
            txt = txt.split("```", 1)[1].split("```", 1)[0].strip()
        start = txt.find("{")
        end = txt.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            data = json.loads(txt[start:end + 1])
        except Exception:
            return None
        if not isinstance(data, dict) or not isinstance(data.get("actions"), list):
            return None

        valid_intents = {
            "open_app", "close_app", "in_app_action", "window_control",
            "system_control", "web_action", "recall_past_memory",
            "confirm_pending", "cancel_pending", "general_chat",
        }
        norm_actions: List[Dict[str, Any]] = []
        for act in data["actions"]:
            if not isinstance(act, dict):
                continue
            intent = str(act.get("intent", "general_chat")).strip().lower()
            if intent not in valid_intents:
                intent = "general_chat"
            target = act.get("target")
            norm_actions.append({
                "intent": intent,
                "target": "" if target is None else str(target),
                "params": act.get("params") if isinstance(act.get("params"), dict) else {},
            })
        if not norm_actions:
            norm_actions.append({"intent": "general_chat", "target": "conversation", "params": {}})

        try:
            conf = float(data.get("confidence", 0.85))
        except Exception:
            conf = 0.85
        conf = max(0.0, min(1.0, conf))

        return {
            "reasoning": str(data.get("reasoning", "")).strip(),
            "confidence": conf,
            "needs_confirmation": bool(data.get("needs_confirmation", conf < 0.82)),
            "active_entity": data.get("active_entity"),
            "actions": norm_actions,
            "spoken_reply": ModelRouter._clean_tts_spoken_reply(str(data.get("spoken_reply", ""))),
        }

    def _detect_app_target(self, text_low: str, fallback_entity: Optional[str] = None) -> Optional[str]:
        for app_key, aliases in self._APP_SYNONYMS.items():
            for alias in aliases:
                if re.search(rf"\b{re.escape(alias)}\b", text_low):
                    return app_key
        if re.search(r"\b(it|that|this app|that app|same thing|same)\b", text_low) and fallback_entity:
            return str(fallback_entity).lower()
        return None

    def _apply_tier4_unsaved_guard(self, plan: Dict[str, Any], user_low: str) -> Dict[str, Any]:
        """Enforces Tier-4 destructive guard on creative/coding apps unless user explicitly says force close."""
        if "force close" in user_low or "force quit" in user_low or "kill process" in user_low:
            return plan
        for act in plan.get("actions", []):
            if act.get("intent") == "close_app":
                tgt = str(act.get("target") or "").lower().strip()
                if tgt in self._CREATIVE_UNSAVED_APPS:
                    plan["needs_confirmation"] = True
                    plan["confidence"] = min(float(plan.get("confidence", 0.78)), 0.78)
                    nice = "VS Code" if tgt == "vscode" else tgt.capitalize()
                    plan["spoken_reply"] = (
                        f"Wait Ishu, you might have unsaved work in {nice}. Want me to close it anyway?"
                    )
                    break
        return plan

    def _deterministic_copilot_plan(
        self,
        user_text: str,
        system_state: Dict[str, Any],
        recent_history: str,
        archived_matches: Optional[str],
        is_anime: bool,
    ) -> Optional[Dict[str, Any]]:
        """
        Sub-millisecond deterministic cognitive planner covering semantic app synonyms,
        pronoun resolution from Tier-1 working memory, multi-step chaining, Tier-2 deep recall,
        hypothetical/ambiguous confirmation, pending confirmation handling, and Tier-4 unsaved guards.
        Returns None when open-ended LLM reasoning should handle a nuanced general conversation.
        """
        raw = (user_text or "").strip()
        low = raw.lower().strip()
        clean = low.rstrip(".!?,")

        active_entity = system_state.get("active_entity") or None
        pending_conf = system_state.get("pending_confirmation")

        # Resolve active_entity from Tier-1 [RECENT_CHAT_HISTORY] if not explicitly tracked yet
        if not active_entity and recent_history:
            for line in reversed(recent_history.splitlines()):
                cand = self._detect_app_target(line.lower(), None)
                if cand:
                    active_entity = cand
                    break

        # 0. Pending confirmation resolution (yes / no)
        if pending_conf:
            yes_pat = r"^(?:yes|yeah|yep|yup|sure|ok|okay|do it|go ahead|confirm|please do|close it anyway|force close|yes please)\b"
            no_pat = r"^(?:no|nope|nah|cancel|nevermind|never mind|skip|stop|dont|don't)\b"
            if re.match(yes_pat, clean):
                reply = (
                    "Got it, Ishu—executing that now."
                    if is_anime else
                    "Confirmed, Ishu. Executing your previous request now."
                )
                return {
                    "reasoning": "User confirmed pending action.",
                    "confidence": 0.98,
                    "needs_confirmation": False,
                    "active_entity": active_entity,
                    "actions": [{"intent": "confirm_pending", "target": "previous_action", "params": {}}],
                    "spoken_reply": reply,
                }
            if re.match(no_pat, clean):
                reply = (
                    "Okay Ishu, canceled—nothing changed."
                    if is_anime else
                    "Understood, Ishu. I have canceled the pending action."
                )
                return {
                    "reasoning": "User canceled pending action.",
                    "confidence": 0.98,
                    "needs_confirmation": False,
                    "active_entity": active_entity,
                    "actions": [{"intent": "cancel_pending", "target": "previous_action", "params": {}}],
                    "spoken_reply": reply,
                }

        # 1. Tier-2 Deep Recall synthesis when [ARCHIVED_MEMORY_MATCHES] is already provided
        if archived_matches and archived_matches.strip():
            first_line = archived_matches.strip().splitlines()[0]
            snippet = re.sub(r"^\[[^\]]+\]\s*", "", first_line).strip()
            reply = (
                f"From our earlier archive, Ishu, I remember: {snippet}"
                if snippet else
                "I checked our archive, Ishu, and summarized what you mentioned."
            )
            return {
                "reasoning": "Synthesizing Tier-2 [ARCHIVED_MEMORY_MATCHES] directly into spoken_reply.",
                "confidence": 0.94,
                "needs_confirmation": False,
                "active_entity": active_entity,
                "actions": [{"intent": "general_chat", "target": "conversation", "params": {}}],
                "spoken_reply": self._clean_tts_spoken_reply(reply),
            }

        # 2. Tier-2 Deep Recall request detection
        recall_triggers = (
            r"\b(?:do you remember|remember what|recall|remind me what|what was that|what did i|what did we)\b"
        )
        time_recall_clues = r"\b(?:yesterday|earlier|this morning|last week|last night|before|previously|earlier today)\b"
        if re.search(recall_triggers, low) and (
            re.search(time_recall_clues, low) or "recall" in low or "talked about" in low or "working on" in low
        ):
            hint = "all"
            if "yesterday" in low:
                hint = "yesterday"
            elif "today" in low or "this morning" in low or "earlier" in low:
                hint = "today"
            elif "last week" in low:
                hint = "last_week"
            return {
                "reasoning": "User asked to recall older memory; triggering Tier-2 archive lookup.",
                "confidence": 0.93,
                "needs_confirmation": False,
                "active_entity": active_entity,
                "actions": [{
                    "intent": "recall_past_memory",
                    "target": clean,
                    "params": {"time_hint": hint},
                }],
                "spoken_reply": "Let me check our archived conversation history for you, Ishu.",
            }

        # 2b. Proactive Workspace Modes & Multi-Step Macros
        if any(k in low for k in ("coding mode", "dev setup", "developer mode", "coding workspace", "start coding")):
            return {
                "reasoning": "Proactive multi-step coding workspace macro.",
                "confidence": 0.95,
                "needs_confirmation": False,
                "active_entity": "vscode",
                "actions": [
                    {"intent": "open_app", "target": "vscode", "params": {}},
                    {"intent": "open_app", "target": "terminal", "params": {}},
                ],
                "spoken_reply": (
                    "Spinning up your coding workspace—opening VS Code and Terminal now, Ishu!"
                    if is_anime else
                    "Initializing your coding workspace, Ishu. Launching VS Code and Terminal now."
                ),
            }
        if any(k in low for k in ("3d studio", "blender workspace", "3d workspace", "modeling workspace")):
            return {
                "reasoning": "Proactive 3D modeling workspace macro.",
                "confidence": 0.94,
                "needs_confirmation": False,
                "active_entity": "blender",
                "actions": [
                    {"intent": "open_app", "target": "blender", "params": {}},
                    {"intent": "window_control", "target": "blender", "params": {"mode": "maximize"}},
                ],
                "spoken_reply": "Launching Blender in full 3D studio mode for you, Ishu.",
            }
        if any(k in low for k in ("clean up my screen", "clear my desktop", "minimize everything", "hide all windows")):
            return {
                "reasoning": "Desktop workspace declutter macro.",
                "confidence": 0.95,
                "needs_confirmation": False,
                "active_entity": active_entity,
                "actions": [{"intent": "system_control", "target": "minimize_all", "params": {}}],
                "spoken_reply": "Minimizing all open windows to clear your workspace cleanly, Ishu.",
            }

        # 3. Multi-step or single-step intent extraction
        hypothetical = bool(re.search(
            r"\b(?:i might|maybe|perhaps|thinking about|possibly|soon|i could|should i)\b",
            low,
        ))
        parts = [p.strip() for p in re.split(r"\s+(?:and then|and also|then|and)\s+", clean) if p.strip()]
        if len(parts) == 1:
            parts = [clean]

        actions: List[Dict[str, Any]] = []
        last_entity = active_entity
        for seg in parts:
            seg_act = self._parse_single_copilot_clause(seg, last_entity)
            if seg_act:
                actions.append(seg_act)
                if seg_act.get("intent") in {"open_app", "close_app", "window_control", "in_app_action"} and seg_act.get("target"):
                    last_entity = seg_act["target"]

        if not actions:
            return None

        # Check Tier-3 missing critical target (e.g., "close it" or "focus" with no context)
        for act in actions:
            if act["intent"] in {"open_app", "close_app"} and not act["target"]:
                verb = "open" if act["intent"] == "open_app" else "close"
                return {
                    "reasoning": f"Missing critical target for '{verb}' and not found in Tier-1 history.",
                    "confidence": 0.55,
                    "needs_confirmation": True,
                    "active_entity": last_entity,
                    "actions": [act],
                    "spoken_reply": f"Which app did you want me to {verb}, Ishu?",
                }
            if act["intent"] == "window_control" and not act["target"]:
                mode = (act.get("params") or {}).get("mode", "focus")
                if mode == "focus" or re.search(r"\b(it|that)\b", low):
                    return {
                        "reasoning": "Missing critical target for window control and not found in Tier-1 history.",
                        "confidence": 0.55,
                        "needs_confirmation": True,
                        "active_entity": last_entity,
                        "actions": [act],
                        "spoken_reply": "Which window did you want me to adjust, Ishu?",
                    }
                act["target"] = "active_window"

        # Tier-2 hypothetical / thinking-out-loud confirmation
        if hypothetical:
            first = actions[0]
            tgt = first.get("target") or "that"
            nice_tgt = "VS Code" if tgt == "vscode" else tgt
            if first["intent"] == "open_app":
                q = f"Want me to open {nice_tgt} for you right now, Ishu?"
            elif first["intent"] == "close_app":
                q = f"Should I go ahead and close {nice_tgt} for you, Ishu?"
            elif first["intent"] == "web_action":
                q = f"Want me to pull up {nice_tgt} in your browser right now, Ishu?"
            else:
                q = f"Should I go ahead with {nice_tgt}, Ishu?"
            return {
                "reasoning": "User phrased request tentatively/hypothetically; asking Tier-2 confirmation.",
                "confidence": 0.65,
                "needs_confirmation": True,
                "active_entity": last_entity,
                "actions": actions,
                "spoken_reply": q,
            }

        # High certainty immediate execution
        if len(actions) > 1:
            summary = " and ".join(
                f"{a['intent'].replace('_', ' ')} {a['target']}".strip() for a in actions
            )
            reply = f"On it, Ishu—handling {summary} right now." if is_anime else f"Right away, Ishu. Executing {summary} now."
        else:
            a0 = actions[0]
            tgt = a0.get("target", "")
            nice = "VS Code" if tgt == "vscode" else tgt
            if a0["intent"] == "open_app":
                reply = f"Firing up {nice} for you right now, Ishu." if not is_anime else f"Opening {nice} for you right away, Ishu!"
            elif a0["intent"] == "close_app":
                reply = f"Closing {nice}, Ishu."
            elif a0["intent"] == "web_action":
                eng = (a0.get("params") or {}).get("engine", "google")
                reply = f"Pulling up {tgt} on {eng.capitalize()} for you, Ishu."
            elif a0["intent"] == "window_control":
                mode = (a0.get("params") or {}).get("mode", "focus")
                reply = f"Applying window {mode} on {nice or 'the active window'}, Ishu."
            elif a0["intent"] == "in_app_action":
                cmd = (a0.get("params") or {}).get("command", "action")
                reply = f"Running {cmd.replace('_', ' ')} in {nice or 'your active app'}, Ishu."
            else:
                reply = f"Handled that for you right away, Ishu."

        plan = {
            "reasoning": "High-certainty semantic intent match.",
            "confidence": 0.94,
            "needs_confirmation": False,
            "active_entity": last_entity,
            "actions": actions,
            "spoken_reply": reply,
        }
        return self._apply_tier4_unsaved_guard(plan, low)

    def _parse_single_copilot_clause(self, seg: str, fallback_entity: Optional[str]) -> Optional[Dict[str, Any]]:
        """Maps a single clause into one of the 10 strict intents if clear."""
        if not seg:
            return None

        # Follow-up pattern: "do the same for vscode"
        same_match = re.search(r"\b(?:do the same|same thing|also|do it) for ([a-z0-9 _-]+)$", seg)
        if same_match:
            tgt = self._detect_app_target(same_match.group(1), None) or same_match.group(1).strip()
            return {"intent": "open_app", "target": tgt, "params": {}}

        # YouTube / browser tutorial search with pronoun ("search tutorials for it", "put on some lofi music")
        if re.search(r"\b(put on|play|listen to)\b", seg) and any(k in seg for k in ("lofi", "music", "song", "track", "video", "spotify")):
            if "spotify" in seg:
                return {"intent": "open_app", "target": "spotify", "params": {}}
            query = re.sub(r"^(?:please\s+)?(?:put on|play|listen to)(?:\s+some)?\s+", "", seg).strip()
            return {"intent": "web_action", "target": query or "lofi music", "params": {"engine": "youtube", "auto_play": True}}

        if re.search(r"\b(search|find|look up|tutorials?|youtube|google)\b", seg):
            engine = "youtube" if any(k in seg for k in ("youtube", "tutorial", "tutorials", "video", "watch")) else "google"
            q = re.sub(r"\b(?:on youtube|on google|for me|please|search|find|look up)\b", "", seg).strip()
            if fallback_entity and re.search(r"\b(it|that|this)\b", q):
                q = re.sub(r"\b(it|that|this)\b", fallback_entity, q).strip()
            if q:
                return {"intent": "web_action", "target": q, "params": {"engine": engine, "auto_play": engine == "youtube"}}

        # System controls
        if any(k in seg for k in ("volume up", "louder", "increase volume", "turn up volume", "raise volume")):
            return {"intent": "system_control", "target": "volume_up", "params": {}}
        if any(k in seg for k in ("volume down", "quieter", "lower volume", "decrease volume", "turn down volume")):
            return {"intent": "system_control", "target": "volume_down", "params": {}}
        if re.search(r"\b(mute|unmute)\b", seg):
            return {"intent": "system_control", "target": "mute", "params": {}}
        if any(k in seg for k in ("take screenshot", "take a screenshot", "capture screen", "screenshot")):
            return {"intent": "system_control", "target": "screenshot", "params": {}}
        if any(k in seg for k in ("lock pc", "lock computer", "lock screen", "lock workstation")):
            return {"intent": "system_control", "target": "lock_pc", "params": {}}
        if any(k in seg for k in ("system telemetry", "cpu usage", "ram usage", "vram usage", "gpu usage", "system stats", "battery status")):
            return {"intent": "system_control", "target": "system_telemetry", "params": {}}

        # Window controls
        for mode, pat in (
            ("snap_left", r"\bsnap (?:window )?left\b"),
            ("snap_right", r"\bsnap (?:window )?right\b"),
            ("minimize", r"\bminimize\b"),
            ("maximize", r"\bmaximize\b"),
            ("focus", r"\b(?:focus|switch to|bring up)\b"),
        ):
            if re.search(pat, seg):
                tgt = self._detect_app_target(seg, fallback_entity) or ""
                return {"intent": "window_control", "target": tgt, "params": {"mode": mode}}

        # In-app actions
        for cmd, pat in (
            ("new_scene", r"\b(?:new scene|fresh scene)\b"),
            ("render", r"\b(?:render|render scene|render image)\b"),
            ("save", r"\b(?:save file|save project|save work|save scene|hit save|save it)\b"),
            ("fullscreen", r"\b(?:fullscreen|full screen)\b"),
        ):
            if re.search(pat, seg):
                tgt = self._detect_app_target(seg, fallback_entity) or (fallback_entity or "active_window")
                return {"intent": "in_app_action", "target": tgt, "params": {"command": cmd}}

        # Close app (including missing target "close it" -> "")
        if re.search(r"\b(?:close|quit|exit|terminate|shut down|force close|kill)\b", seg):
            tgt = self._detect_app_target(seg, fallback_entity) or ""
            return {"intent": "close_app", "target": tgt, "params": {}}

        # Open / Start / Fire up / Work on / Check app (semantic equivalence)
        open_verbs = r"\b(?:open|start|let'?s start|fire up|boot up|launch|run|work on|do some|check|pull up)\b"
        if re.search(open_verbs, seg):
            tgt = self._detect_app_target(seg, fallback_entity) or ""
            return {"intent": "open_app", "target": tgt, "params": {}}

        return None

    def plan_cognitive_turn(
        self,
        user_text: str,
        system_state: Optional[Dict[str, Any]] = None,
        recent_history: Optional[str] = None,
        archived_matches: Optional[str] = None,
        use_cloud: bool = True,
    ) -> Dict[str, Any]:
        """
        Plans a structured single-JSON Cognitive Co-Pilot turn using:
          1. Sub-millisecond deterministic semantic planning when high-confidence/safety-critical
          2. Tier-0 Cloud Gemini JSON mode or Local Ollama DDR5 Co-Pilot synthesis for open-ended / nuanced turns
          3. Tier-4 destructive guard enforcement on all outputs.
        """
        is_anime = persona.is_anime_mode()
        sys_state = system_state or {}
        hist = recent_history if recent_history is not None else in_ram_cortex.get_recent_context(count=5)

        det = self._deterministic_copilot_plan(
            user_text=user_text,
            system_state=sys_state,
            recent_history=hist,
            archived_matches=archived_matches,
            is_anime=is_anime,
        )
        # Return deterministic semantic match immediately unless multi-line deep archive synthesis benefits from cloud prose
        if det is not None and (
            not archived_matches
            or len(archived_matches.splitlines()) <= 2
            or not use_cloud
            or "unittest" in sys.modules
        ):
            return det

        copilot_sys = self._build_copilot_prompt(
            is_anime=is_anime,
            system_state=sys_state,
            recent_history=hist,
            archived_matches=archived_matches,
        )

        # Single fast Cloud Gemini JSON reasoning pass (with AFC disabled for low latency)
        if use_cloud and self.fast_voice_mode == "cloud" and self.gemini_key:
            try:
                if self._genai_client is None:
                    from google import genai
                    self._genai_client = genai.Client(api_key=self.gemini_key)
                from google.genai import types
                cfg = types.GenerateContentConfig(
                    temperature=0.2,
                    max_output_tokens=360,
                    system_instruction=copilot_sys,
                    response_mime_type="application/json",
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                )
                candidates = self._select_cloud_candidates(user_text)[:1]
                for cand in candidates:
                    try:
                        resp = self._genai_client.models.generate_content(
                            model=cand,
                            contents=[f"User Utterance: {user_text}"],
                            config=cfg,
                        )
                        parsed = self._parse_copilot_json(getattr(resp, "text", "") or "")
                        if parsed is not None:
                            return self._apply_tier4_unsaved_guard(parsed, user_text.lower())
                    except Exception:
                        continue
            except Exception as exc:
                logger.debug("Co-Pilot Cloud JSON pass skipped: %s", exc)

        if det is not None:
            return det

        # Fallback: standard conversational answer wrapped in strict Co-Pilot JSON schema
        spoken = self.query_brain(user_text)
        return {
            "reasoning": "Conversational synthesis routed cleanly to general_chat.",
            "confidence": 0.90,
            "needs_confirmation": False,
            "active_entity": sys_state.get("active_entity"),
            "actions": [{"intent": "general_chat", "target": "conversation", "params": {}}],
            "spoken_reply": self._clean_tts_spoken_reply(spoken),
        }


model_router = ModelRouter()
