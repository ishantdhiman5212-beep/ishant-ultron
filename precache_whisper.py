"""
Pre-caches Faster-Whisper model weights to local SSD disk storage.
Ensures zero-latency offline loading during Ultron startup.
"""

import sys
import time
import logging
import numpy as np
from pathlib import Path

from config.settings import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("Ultron.PrecacheWhisper")

def precache_model():
    cache_dir = settings.DATA_ROOT / "models" / "whisper"
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_size = "small.en"
    device = "cpu"
    compute_type = "int8"
    cpu_threads = 4

    logger.info("==================================================")
    logger.info("PRE-CACHING FASTER-WHISPER MODEL: %s", model_size)
    logger.info("Target Cache Directory: %s", cache_dir)
    logger.info("Hardware Target: CPU INT8 across %d Ryzen threads", cpu_threads)
    logger.info("==================================================")

    t0 = time.time()
    try:
        from faster_whisper import WhisperModel
        logger.info("Instantiating WhisperModel and downloading weights if needed...")
        model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            download_root=str(cache_dir)
        )
        load_time = time.time() - t0
        logger.info("Model weights loaded & cached successfully in %.2f seconds!", load_time)

        # Verification inference with synthetic audio tone
        logger.info("Running synthetic audio verification inference...")
        sample_rate = 16000
        # 1-second silence/soft tone
        audio = (np.sin(2 * np.pi * 440 * np.linspace(0, 1.0, sample_rate)) * 0.05).astype(np.float32)
        segments, info = model.transcribe(audio, beam_size=1, language="en")
        _ = list(segments)
        logger.info("Verification inference complete. Detected language: %s (prob: %.2f)", info.language, info.language_probability)
        logger.info("Pre-caching verified successfully!")
        return True
    except Exception as exc:
        logger.error("Error during Whisper pre-caching: %s", exc, exc_info=True)
        return False

if __name__ == "__main__":
    success = precache_model()
    if not success:
        sys.exit(1)
