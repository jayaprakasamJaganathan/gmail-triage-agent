"""Daily-rotating local logging with 7-day retention and console progress output."""

from __future__ import annotations

import logging
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_CONFIGURED = False


def setup_logging(
    log_dir: Path = Path("logs"),
    level: int = logging.INFO,
    backup_count: int = 7,
) -> Path:
    """Configure root logger with console output and a 7-day rotating log file."""
    global _CONFIGURED
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "agent.log"

    if _CONFIGURED:
        return log_file

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)

    root = logging.getLogger("gmail_triage")
    root.setLevel(level)
    root.propagate = False

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    file_handler = TimedRotatingFileHandler(
        filename=log_file,
        when="midnight",
        interval=1,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    root.addHandler(console_handler)
    root.addHandler(file_handler)

    _CONFIGURED = True
    return log_file


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced child logger under `gmail_triage`."""
    return logging.getLogger(f"gmail_triage.{name}")
