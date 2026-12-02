"""File logging setup for live autosolver sessions."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

SESSION_BANNER = (
    "=== === === === ===\n"
    "=== === === === ===\n"
    "=== === === === ==="
)


class AutosolverFileHandler(logging.FileHandler):
    """Marker FileHandler subclass so repeated configuration stays idempotent."""


def configure_session_logging(log_dir: Path | None = None) -> Path:
    """Configure root logging to append to `logs_YYYYMMDD_HHMMSS.log`."""
    directory = log_dir if log_dir is not None else Path.cwd()
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = directory / f"logs_{stamp}.log"

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    for handler in list(root.handlers):
        if isinstance(handler, AutosolverFileHandler):
            root.removeHandler(handler)
            handler.close()

    file_handler = AutosolverFileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    root.addHandler(file_handler)

    logging.getLogger(__name__).info("Initialized log file: %s", log_path)
    return log_path
