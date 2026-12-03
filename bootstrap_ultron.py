"""
Project Ultron v4.0 - Automated Ollama & Environment Provisioner
Verifies/Installs Ollama, configures 4GB RTX 3050 VRAM flags, pulls base models,
and compiles hardware-tuned Modelfiles (ultron-vision & ultron-coder).
"""

import os
import sys
import time
import shutil
import urllib.request
import urllib.error
import json
import subprocess
from pathlib import Path

OLLAMA_HOST = "http://127.0.0.1:11434"
BASE_DIR = Path(__file__).resolve().parent

# Hardware-optimized environment variables for 4GB RTX 3050
HARDWARE_ENV = {
    "OLLAMA_FLASH_ATTENTION": "1",
    "OLLAMA_KV_CACHE_TYPE": "q8_0",
    "OLLAMA_MAX_LOADED_MODELS": "1",
    "OLLAMA_NUM_PARALLEL": "1",
    "OLLAMA_KEEP_ALIVE": "3m"
}


def log(msg: str) -> None:
    print(f"[ULTRON BOOTSTRAP] {msg}", flush=True)


def find_ollama_binary() -> str:
    """Finds ollama.exe on PATH or in standard Windows installation directories."""
    # 1. Check standard PATH
    path_bin = shutil.which("ollama")
    if path_bin and os.path.exists(path_bin):
        return path_bin

    # 2. Check %LOCALAPPDATA%\Programs\Ollama\ollama.exe
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    if local_app_data:
        cand1 = Path(local_app_data) / "Programs" / "Ollama" / "ollama.exe"
        if cand1.exists():
            return str(cand1)

    # 3. Check %PROGRAMFILES%\Ollama\ollama.exe
    prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    cand2 = Path(prog_files) / "Ollama" / "ollama.exe"
    if cand2.exists():
        return str(cand2)

    return ""


def install_ollama() -> str:
    """Installs Ollama via winget if missing."""
    log("Ollama not found on system. Initiating automated winget installation...")
    cmd = [
        "winget", "install", "-e",
        "--id", "Ollama.Ollama",
        "--accept-source-agreements",
        "--accept-package-agreements",
        "--silent"
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        log(f"Winget install output:\n{proc.stdout}")
        if proc.returncode != 0:
            log(f"Winget install warning/error (code {proc.returncode}): {proc.stderr}")
    except Exception as exc:
        log(f"Winget execution failed: {exc}")

    # Re-check binary path
    time.sleep(3)
    bin_path = find_ollama_binary()
    if bin_path:
        log(f"Ollama binary successfully located at: {bin_path}")
        return bin_path
    raise RuntimeError("Ollama installation failed or binary could not be found after winget execution.")


def is_ollama_running() -> bool:
    """Checks if Ollama REST daemon is responding on 127.0.0.1:11434."""
    try:
        req = urllib.request.Request(f"{OLLAMA_HOST}/api/version", method="GET")
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                log(f"Ollama daemon responsive. Server version: {data.get('version', 'unknown')}")
                return True
    except Exception:
        return False
    return False


def start_ollama_daemon(ollama_bin: str) -> None:
    """Spawns ollama serve daemon in background with RTX 3050 4GB VRAM tuning."""
    if is_ollama_running():
        log("Ollama daemon is already active and responsive.")
        return

    log("Launching Ollama daemon with RTX 3050 4GB VRAM hardware parameters...")
    # Apply environment variables
    env = os.environ.copy()
    for k, v in HARDWARE_ENV.items():
        env[k] = v
        log(f"  Exported {k}={v}")

    # Start detached daemon process
    creationflags = 0
    if sys.platform == "win32":
        creationflags = subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS

    subprocess.Popen(
        [ollama_bin, "serve"],
        env=env,
        creationflags=creationflags,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    # Wait up to 25 seconds for daemon to respond
    for i in range(25):
        time.sleep(1.0)
        if is_ollama_running():
            log(f"Ollama daemon successfully started and healthy in {i+1}s.")
            return

    log("Warning: Ollama daemon did not answer /api/version within 25 seconds; proceeding with checks.")


def pull_model(ollama_bin: str, model_name: str) -> bool:
    """Pulls an Ollama model with progress feedback."""
    log(f"Checking/Pulling model: '{model_name}'...")
    try:
        proc = subprocess.Popen(
            [ollama_bin, "pull", model_name],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )
        if proc.stdout:
            for line in proc.stdout:
                line_str = line.strip()
                if line_str and ("pulling" in line_str.lower() or "verifying" in line_str.lower() or "success" in line_str.lower()):
                    log(f"  [{model_name}] {line_str}")
        proc.wait(timeout=600)
        if proc.returncode == 0:
            log(f"Successfully pulled and verified '{model_name}'.")
            return True
        else:
            log(f"Warning: Pull of '{model_name}' exited with code {proc.returncode}.")
            return False
    except Exception as exc:
        log(f"Error pulling '{model_name}': {exc}")
        return False


def compile_modelfile(ollama_bin: str, custom_name: str, modelfile_path: Path) -> bool:
    """Compiles custom Modelfile using zero extra disk space via layer sharing."""
    log(f"Compiling custom Modelfile '{custom_name}' from {modelfile_path.name}...")
    if not modelfile_path.exists():
        log(f"Error: {modelfile_path} does not exist!")
        return False

    cmd = [ollama_bin, "create", custom_name, "-f", str(modelfile_path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode == 0:
            log(f"Successfully compiled and registered '{custom_name}'.")
            return True
        else:
            log(f"Failed to create '{custom_name}': {proc.stderr}")
            return False
    except Exception as exc:
        log(f"Exception compiling '{custom_name}': {exc}")
        return False


def verify_models_list(ollama_bin: str) -> None:
    """Queries and displays all registered models."""
    log("Verifying active Ollama model catalog...")
    try:
        proc = subprocess.run([ollama_bin, "list"], capture_output=True, text=True, timeout=10)
        log(f"\n{proc.stdout.strip()}")
    except Exception as exc:
        log(f"Could not list models: {exc}")


def main() -> None:
    log("=== Commencing Ultron v4.0 Autonomous Provisioning ===")

    # 1. Locate or Install Ollama
    ollama_bin = find_ollama_binary()
    if not ollama_bin:
        ollama_bin = install_ollama()
    log(f"Using Ollama binary: {ollama_bin}")

    # 2. Launch daemon with RTX 3050 flags
    start_ollama_daemon(ollama_bin)

    # 3. Pull required base models
    base_models = [
        "qwen2.5vl:3b",
        "qwen2.5-coder:7b-instruct-q4_K_M",
        "nomic-embed-text"
    ]
    for model in base_models:
        pull_model(ollama_bin, model)

    # 4. Compile hardware-tuned custom Modelfiles
    vision_modelfile = BASE_DIR / "Modelfile.vision"
    coder_modelfile = BASE_DIR / "Modelfile.coder"

    compile_modelfile(ollama_bin, "ultron-vision", vision_modelfile)
    compile_modelfile(ollama_bin, "ultron-coder", coder_modelfile)

    # 5. Verify catalog
    verify_models_list(ollama_bin)
    log("=== Ultron v4.0 Provisioning Completed Successfully ===")


if __name__ == "__main__":
    main()
