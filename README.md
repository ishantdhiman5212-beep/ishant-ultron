# Project Ultron & Ai Hoshino (`v37.0 NOCA-AEGIS`)

> **Full-Duplex Autonomous Windows 11 AI Executive & Dual-Persona Spatial System** — Custom-engineered for consumer laptop silicon (**ASUS TUF Gaming A15 · AMD Ryzen 7 7435HS 16T · 16 GB DDR5 · NVIDIA RTX 3050 4 GB VRAM**) while upholding a strict **0 MB Idle VRAM** guarantee.

---

## Key Architectural Generations (`v5.0 → v37.0`)

| Generation | Codename | Core Capabilities |
|---|---|---|
| **v5.0 – v14.0** | **OMEGA-HYBRID** | Lock-free `WorldState` shallow snapshots (`_fast_copy_locked`), Priority `EventBus`, 4-D biometric voice filter + `Silero VAD v6` CPU, 30s `PCMRingBuffer` + `<15 ms` barge-in, 4 Hz dHash + 32 px dirty `RapidOCR`, 9-slice spatial cache, and NVML Stage-1 (`450 MB`) / Stage-2 (`1200 MB`) VRAM protection. |
| **v15.0 – v17.0** | **JARVIS EXECUTIVE** | Multi-step multimodal ReAct autonomy, 6-lane concurrent `ParallelTaskManager`, Kahn wave DAGs, **Dual-Persona Parity** (**Ultron Gold** vs. **Ai Hoshino Pink**), and `UniversalScreenWriter` (`last_external_hwnd` focus recovery, caret/UIA probing, atomic clipboard preservation, chat `Shift+Enter`). |
| **v21.0** | **HYPERION-CORE** | O(1)/byte `StreamingJsonFSM` (`<150 ms` early speech pipe + **12 Wave-0 speculative read tools**), `≥300 ms` `PredictiveIntentPrewarmer`, 300-slot `DeicticSpatialBuffer`, `WinEventInterceptor`, zero-API `ProactiveSentinel`, `TransactionalLedger` LIFO rollback, `TrajectoryCrystallizer`, and `320×68` ARGB32 `TopologicalHudWidget` (0 MB VRAM). |
| **v30.0** | **SERAPHIM-APEX** | Zero-alloc 32-frame `TrajectoryClassifier` (`<0.08 ms`), velocity-valley deictic raycasting, zero-VRAM `AetherMemoryGraph` (64-D LSH + 256-bit SimHash + time-decayed RRF), 4-role `SwarmCoordinator` (`Explorer`, `Coder`, `Architect3D`, `Scribe`) with grouped rollback, `TerminalTelemetryHook`, Contextual Bandit TTFT + Top-2 Groq SSE hedging, and atomic CoW `ShadowWorkspace`. |
| **v35.0** | **CHRONOS-OMEGA** | Studio **Procedural 3D Asset Compiler** (**8 archetypes**, non-destructive modifier stack, **6 `PBRShaderForge` presets**), live **Blender 5.3.0** E2E self-repair, 60 Hz bidirectional `ultron_blender_cmd_v35` + 3D viewport raycasting, exact `BVHTree` + `cutter_mask` visual critic, **Headless OpenCode CLI Bridge**, and **Laptop-First MSMF Camera Registry**. |
| **v36.0** | **SKY-FORGE** | OpenSky-inspired OS automation hardening: `InputStabilityGuard` (transient shell HWND settle, physical VK takeover guard excluding gamepads, duplicate-click patch breaker), `borrow_pointer_and_click()`, Win32 `GetClipboardSequenceNumber()` sequence safety, non-obscuring `[1..48]` SoM badges, `CF_DIB` clipboard captures, multi-pattern UIA, active-tab Chromium CDP, `SmartAutomationWaiter`, and strict `{{var}}` `UserWorkflowEngine` macros. |
| **v37.0** | **NOCA-AEGIS & STARK-MARK-X** | NVIDIA NOCA-inspired fail-closed reliability: monotonic `state_id` scene locking + Win32 `WindowFromPoint` `VisualPreflightService`, bounded `ActionIdempotencyGuard`, conservative schema-aware `repair_tool_arguments()`, non-mutating `zoom_screenshot` + exact affine `map_zoom_point_to_screen()`, `StepLedgerRenderer` + `CompletionAssessor` 1-nudge verification gate, pre-hash recursive `PrivacyRedactor` audit scrubbing, explicit `TIER_2_CRITICAL` OpenCode permission gate, and **22-mode `STARK-MARK-X` Holographic Gesture HUD**. |

---

## Hardware-Pinned Execution & 0 MB Idle VRAM Partition

| Component | Engine / Backend | Core Affinity / Device | Role |
|---|---|---|---|
| **HUD & Hologram UI** | `PySide6` (`QT_OPENGL=software`) + NumPy BGRA | CPU Software Raster (`0 MB VRAM`) | 60 FPS Dual-Persona Cockpit, Corner Mini-Orb, `TopologicalHudWidget`, `UltronGestureHUD`, `UltronHoloProjectionOverlay` (`WDA_EXCLUDEFROMCAPTURE`) |
| **Audio & Voice DSP** | `Silero VAD v6` + `faster-whisper` + `Kokoro-82M int8` / `Edge-TTS` | **Ryzen Threads `[0..3]`** (`0 MB idle VRAM`) | 4D biometric filter, 960 ms pre-roll, `≥300 ms` predictive prewarm, 720,000-sample PCM ring, 12 ms Hann fade, `<15 ms` barge-in |
| **Vision, OCR & Gestures** | `WinEventHook` + `mss` DXGI + `RapidOCR` + `MediaPipe` | **Ryzen Threads `[4..7]`** (`0 MB VRAM`) | 4 Hz 64×64 dHash delta gate, 32 px dirty OCR tiles, `state_id` binding, laptop-first MSMF camera registry, **22 gesture modes** |
| **Brain, Swarm & 3D** | `Groq HTTP/2` / `Gemini` / `Ollama RAM` + `OpenCode` + `Blender 5.3.0` | **Ryzen Threads `[8..15]`** + Elastic RTX 3050 | Hedged SSE streams, **30 OS tools**, 64-D LSH RRF graph, CoW `ShadowWorkspace`, Blender EEVEE/BVH kept 100% uncontested at idle |

---

## Repository Scale & Package Map

- **Total Codebase:** **160 Python files** — **107 runtime modules across 12 core packages** (+ 12 `__init__.py` markers), **5 root entrypoints**, **32 test files in `tests/`** (**31 collected pytest suites / 322 tests**), **3 scripts in `workspace/`**, and **1 persisted skill module in `data/`**.
- **Full Technical Reference:** See [Project_Ultron_Architecture_and_Tech_Stack.pdf](Project_Ultron_Architecture_and_Tech_Stack.pdf) (**25-page Master Engineering Handbook** with system diagrams, C-struct SHM layouts, threat matrices, and full suite breakdown).

| Package | Runtime Modules | Primary Responsibility |
|---|---|---|
| `agent/` | 14 | `OmniOrchestrator` 10-stage waterfall, Blender 3D engine/architect/critic, `ProactiveSentinel`, `OpenCodeBridge`, emotion & face engines |
| `audio/` | 4 | `PredictiveIntentPrewarmer`, Whisper STT, neural TTS wrapper, always-on wake word daemon |
| `automation/` | 15 | `LiveScreenObserver` (`state_id`), `VisualPreflightService`, `VisionSoMEngine` (`zoom_screenshot`), `InputStabilityGuard`, `UniversalScreenWriter`, `WinEventInterceptor`, `Win32Input`, `WinUIA`, `BrowserCDP`, `SmartWaiter`, `TerminalTelemetryHook` |
| `brain/` | 15 | `AutonomousReActEngine`, **30-tool `TOOL_REGISTRY`**, `StreamingJsonFSM` (**12 Wave-0 tools**), `SwarmCoordinator`, `AetherMemoryGraph`, `CompletionAssessor`, `UserWorkflowEngine`, `HydraModelArbitrator`, `KeyPoolManager`, `SemanticIntentCache` |
| `config/` | 2 | Ultron (Gold) & Ai Hoshino (Pink) personas + system settings |
| `control/` | 10 | `TransactionalLedger` LIFO rollback, `TrajectoryCrystallizer`, Blender/Office COM/CDP/UIA bridges, Win32 kernel, dynamic skill forge |
| `core/` | 12 | `StateStore`, `EventBus`, `ShmSeqLockBridge`, `HardwareGovernor`, `VRAMGuard`, `AuditLedger` (pre-hash SHA-256 chain), `ParallelTaskManager`, `StorageJanitor` |
| `security/` | 7 | 4-tier `ActionFirewall`, `argument_repair`, `ASTCodeVerifier`, `ShadowWorkspace`, `PrivacyRedactor`, `PromptInjectionShield`, 4-way `<5 ms` `KillSwitch` |
| `ui/` | 5 | Software 60 FPS `TacticalHUD`, `TopologicalHudWidget`, `HUDWindow`, `SoMTargetOverlay`, `HITLAuthDialog` |
| `vision/` | 6 | `CameraRegistry` (laptop-first MSMF discovery), dual camera manager, screen grabber, SoM grounding |
| `vision_gesture/` | 8 | `UltronGestureHUD` & `UltronHoloProjectionOverlay` (`STARK-MARK-X`), 22-mode `SpatialGestureFSM`, `TrajectoryClassifier`, velocity-valley `DeicticCoRefResolver`, `OneEuroFilter` |
| `voice/` | 9 | 4D biometric `VADEngine`, `PCMRingBuffer`, `BargeInController`, `StreamingSTT`, `StreamingTTS`, `PhoneticCorrector`, hallucination guard, RAM TTS cache |

---

## Security & Control Invariants

1. **Sub-5 ms 4-Way Kill-Switch (`security/kill_switch.py`):** `Ctrl+Shift+Esc`, `Ctrl+Alt+X`, `Alt+Shift+Q`, corner screen slam, vocal stop, or dual-fist hold halts hardware input, cancels SSE streams, and terminates OpenCode subprocess trees cleanly.
2. **Explicit `TIER_2_CRITICAL` OpenCode Gate (`agent/opencode_bridge.py`):** OpenCode CLI never runs automatically during general coding prompts—it activates only when explicitly requested and granted a one-shot time-bounded user permission (`120 s` TTL, atomically consumed).
3. **Fail-Closed NOCA & SKY-FORGE Pre-Checks (`visual_preflight.py`, `argument_repair.py`, `assessor_gate.py`):** Verifies live `state_id`, window bounds, and non-occlusion before clicks; rejects duplicate JSON keys and `NaN`/`Infinity`; blocks click loops via patch hashes; prevents concurrent clipboard overwrite via `GetClipboardSequenceNumber()`; and enforces independent post-mutation verification before task completion.
4. **Pre-Hash Secret Scrubbing (`privacy_redactor.py`, `audit_ledger.py`):** Masks sensitive screen regions (`PrivacyRedactor`) and recursively scrubs API keys, Bearer tokens, JWTs, passwords, and sensitive URLs **before** SHA-256 chain hashing in SQLite.

---

## Quick Start & Verification

### 1. Pre-Cache Models & Bootstrap Dependencies
```powershell
python bootstrap_ultron.py
python precache_whisper.py
```

### 2. Launch the 60 FPS Dual-Persona Cockpit
```powershell
python desktop_app.py
```
*(Headless supervisor mode is also available via `python main.py`.)*

### 3. Run the Full Automated Verification Suite
```powershell
$env:QT_OPENGL = "software"
$env:QT_QPA_PLATFORM = "offscreen"
python -m pytest tests/ -q
```
**Latest Verified Full Run:** `322 passed, 0 failed in 150.59s across 31 collected pytest suites` (covering v5.0–v37.0 core, Blender 5.3.0 E2E, STARK-MARK-X HUD, OpenCode permission gating, SKY-FORGE v36.0, and NOCA-AEGIS v37.0).
