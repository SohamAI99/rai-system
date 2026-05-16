"""
app/utils/logger.py — Structured logging setup.

All modules obtain a logger via get_logger(__name__).
Log format: timestamp | level | module | message
Error-level logs are also written to logs/errors.log as per the TRD.
"""

import logging
import logging.handlers
import sys
from pathlib import Path

from app.config import settings

# ── Log directory ──────────────────────────────────────────────────────────────
LOG_DIR = Path(__file__).resolve().parents[2] / "logs"
LOG_DIR.mkdir(exist_ok=True)

ERROR_LOG_FILE = LOG_DIR / "errors.log"

# ── Formatter ─────────────────────────────────────────────────────────────────
_FMT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FMT = "%Y-%m-%dT%H:%M:%S"

formatter = logging.Formatter(fmt=_FMT, datefmt=_DATE_FMT)


def _build_root_logger() -> logging.Logger:
    """Configure the root logger once at import time."""
    root = logging.getLogger("rai")
    root.setLevel(getattr(logging, settings.log_level, logging.INFO))

    # ── Console handler ────────────────────────────────────────────────────
    if not root.handlers:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        console_handler.setLevel(logging.DEBUG)
        root.addHandler(console_handler)

        # ── File handler for errors only ───────────────────────────────────
        file_handler = logging.handlers.RotatingFileHandler(
            filename=ERROR_LOG_FILE,
            maxBytes=5 * 1024 * 1024,  # 5 MB
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        file_handler.setLevel(logging.ERROR)
        root.addHandler(file_handler)

    return root


# Initialise on module import
_build_root_logger()


def get_logger(name: str) -> logging.Logger:
    """
    Return a child logger under the 'rai' namespace.

    Usage:
        from app.utils.logger import get_logger
        logger = get_logger(__name__)
    """
    return logging.getLogger(f"rai.{name}")
