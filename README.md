# Project Ultron v4.0 (Omni-Agent for ASUS TUF A15)

Project Ultron v4.0 is an ultra-advanced, self-healing, voice- and gesture-controlled autonomous desktop AI agent custom-engineered for the **ASUS TUF Gaming A15** laptop:
- **CPU:** AMD Ryzen 7 7435HS (8 Cores / 16 Threads @ 4.55 GHz, Zen 3+ AVX2)
- **RAM:** 16 GB DDR5-4800 System Memory (Strict Low-RAM Process Footprint via Win32 Working-Set Trimming)
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB GDDR6 Dedicated VRAM)
- **Cameras:** External 1080p USB Webcam (Primary) + Internal 720p ASUS TUF Webcam (Automatic Hot-Swap Failover)
- **OS:** Windows 11 (64-bit)
- **Storage Policy:** Static models `< 8.0 GB` + Dynamic Auto-Cleaning SSD Cache capped at `< 5.0 GB` = **`< 13.0 GB` Total Disk Footprint** (strictly under the 20 GB ceiling).

---

## Hardware-Pinned Architecture Matrix

| Subsystem | Model / Package | Hardware Target & Core Affinity | Technical Role |
|---|---|---|---|
| **Tier-0 Cloud Brain** | `google-genai` (`gemini-2.5-flash`) | Cloud API (0 Local Load) | Sub-second multimodal vision, SoM grounding & complex planning when online. |
| **Tier-1 Local Vision Brain** | `ollama` (`qwen2.5vl:3b` -> `ultron-vision`) | **RTX 3050 GPU (100% VRAM)** | Offline GUI grounding, screen parsing, and privacy-sensitive window handling. |
| **Tier-2 Local Coder & Planner** | `ollama` (`qwen2.5-coder:7b-instruct-q4_K_M` -> `ultron-coder`) | **Hybrid Split (RTX 3050 + Ryzen Threads 8–15)** | Dynamic Python/PowerShell skill synthesis, multi-app DAG decomposition. |
| **Semantic Memory Embeddings** | `ollama` (`nomic-embed-text`) | CPU (Ryzen AVX2) | Vector embeddings for episodic memory and learned Python tools. |
| **Speech-to-Text (STT)** | `faster-whisper` (`small.en`, `int8`) | **Ryzen Threads 0–3** (`cpu_threads=4`) | Sub-350ms local speech transcription running 100% on CPU INT8 to protect VRAM. |
| **Wake-Word + VAD + Stop Spotter** | `sounddevice` + `scipy` | **Ryzen Threads 0–1** | Always-on `"Ultron"` detector + energy VAD + parallel `"STOP" / "ABORT"` interrupt. |
| **Neural Voice (TTS)** | `edge-tts` + Metallic DSP | **Ryzen Threads 2–3** | Sovereign Ultron voice synthesis with real-time sub-bass DSP filter & instant barge-in. |
| **Dual-Cam Hand CV (1080p/720p)** | `mediapipe` + `opencv-python` (`CAP_DSHOW`) | **Ryzen Threads 4–7** | 1080p USB priority with <200ms failover to internal 720p cam; 60 FPS 1€ Filter smoothing. |
| **Dynamic SSD Cache & DBs** | Rolling `.webp` Cache + SQLite FTS5 (`data/`) | NVMe SSD Ring-Buffer | Auto-cleans at `4.5 GB` down to `3.2 GB`, saving >1.5 GB RAM. |

---

## 4-Modal Execution Engine

1. **Modality 1 — Win32 & Office COM Fast-Path (`<30ms`, Zero Vision):**
   - Direct system control via `control/win32_kernel.py` and `control/com_office_bridge.py`: launching apps, window snapping, virtual desktops, audio mixer, system telemetry, and direct object-level manipulation of Excel spreadsheets, Word docs, PowerPoint decks, and Outlook emails.
2. **Modality 2 — Direct Browser DOM & Network Bridge (`control/cdp_browser_bridge.py`):**
   - Attaches to Chrome/Edge/Brave via DevTools Protocol (CDP) for high-speed web research, form filling, and scraping without visual latency.
3. **Modality 3 — Self-Evolving Dynamic Skill Forge (`control/dynamic_skill_forge.py`):**
   - Synthesizes on-the-fly Python scripts in `data/runtime_cache/sandbox/`, verifies them statically with `security/ast_code_verifier.py`, executes in a timed sandbox, and stores verified solutions in `core/episodic_memory.py` for permanent sub-50ms future recall.
4. **Modality 4 — Hybrid Set-of-Mark (SoM) Visual GUI Agent (`vision/som_grounding.py`):**
   - Observes screen via `mss`, parses UIA controls and OpenCV contours, overlays numbered badges `[1]..[N]`, saves as `.webp` into `data/runtime_cache/frames/`, executes DPI-normalized WindMouse physical clicks, and verifies transitions via perceptual `dhash`.

---

## 5-Layer Defense-in-Depth Security Subsystem

1. **Layer 1 — Sub-5ms 4-Way Hardware & Sensory Kill-Switch (`security/kill_switch.py`):**
   - Tripped by: `Ctrl+Shift+Esc`, `Alt+Shift+Q`, physical mouse slam to any screen corner, vocal `"Ultron Stop" / "Abort"`, or dual closed fists held for 400ms. Decouples actuators, releases all keys/mouse buttons, and flushes audio buffers.
2. **Layer 2 — Deterministic 4-Tier Action Firewall (`security/action_firewall.py`):**
   - **Tier 0 (Safe):** Navigation, reading, scrolling, volume.
   - **Tier 1 (Low):** App launch, typing in editors, safe workspace file writes.
   - **Tier 2 (Critical Gate):** Operations matching Delete, Send, Buy, Pay, Transfer, external file modifications, or network writes. Freezes execution for voice authorization (`"Authorize execution"`) or PIN entry (`ui/hitl_auth_dialog.py`).
   - **Tier 3 (Hard Blocked):** `format`, `diskpart`, system directory deletion, registry modification, credential theft.
3. **Layer 3 — Indirect Prompt Injection Shield (`security/prompt_injection_shield.py`):**
   - Enforces **Strict Goal Origin Authentication**: directives must originate from verified microphone STT or tactile HUD input, never from screen text or OCR. Sanitizes all extracted screen text in `<untrusted_screen_data>` tags.
4. **Layer 4 — Privacy & Secret Auto-Redactor (`security/privacy_redactor.py`):**
   - Detects password fields, banking portals, `.env` files, and password managers (Bitwarden, 1Password, Windows Security). Masks sensitive rectangles with `#000000` black pixels and strictly forces **100% Offline Local Mode (`ultron-vision` on RTX 3050)** so sensitive data never leaves the laptop.
5. **Layer 5 — Tamper-Evident Cryptographic Audit Ledger (`core/audit_ledger.py`):**
   - Chained SHA-256 SQLite ledger recording all commands, plans, risk evaluations, and execution results.

---

## Quick Start & Verification

### 1. Run the Smoke Test Suite
Verifies all 11 core subsystems in ~2 seconds:
```powershell
python test_ultron_smoke.py
```

### 2. Run the Autonomous Bootstrap Provisioner
Automatically verifies/installs Ollama, tunes 4GB RTX 3050 VRAM flags, pulls base models, and compiles custom Modelfiles:
```powershell
python bootstrap_ultron.py
```

### 3. Launch Ultron v4.0
Starts the master supervisor, all hardware affinities, audio/video pipelines, and the PySide6 Tactical HUD:
```powershell
python main.py
```
