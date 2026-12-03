"""
Project Ultron v4.0 - Windows Autostart Manager
Installs or removes Ultron's silent background listener in Windows Startup.
"""

import os
import sys
import shutil
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("UltronAutostart")

STARTUP_DIR = Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
VBS_SOURCE = Path(__file__).resolve().parent / "run_ultron_background.vbs"
TARGET_FILE = STARTUP_DIR / "UltronBackgroundService.vbs"


def enable_autostart() -> bool:
    """Installs silent background launcher into Windows Startup folder."""
    if not STARTUP_DIR.exists():
        logger.error("Startup directory not found: %s", STARTUP_DIR)
        return False

    try:
        shutil.copy2(str(VBS_SOURCE), str(TARGET_FILE))
        logger.info("Ultron Background Service successfully registered in Windows Startup:")
        logger.info("Target: %s", TARGET_FILE)
        return True
    except Exception as exc:
        logger.error("Failed to register autostart: %s", exc)
        return False


def disable_autostart() -> bool:
    """Removes silent background launcher from Windows Startup folder."""
    if TARGET_FILE.exists():
        try:
            TARGET_FILE.unlink()
            logger.info("Ultron Background Service removed from Windows Startup.")
            return True
        except Exception as exc:
            logger.error("Failed to remove autostart file: %s", exc)
            return False
    else:
        logger.info("Ultron is not currently configured for Windows Startup.")
        return True


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--disable":
        disable_autostart()
    else:
        enable_autostart()
