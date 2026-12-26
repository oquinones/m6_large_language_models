"""Logging configuration for console and file output."""

import logging
from pathlib import Path

LOG_FILE_NAME = "rag_tenerife.log"
LOG_FORMAT = "%(asctime)s %(levelname)s [%(name)s] %(message)s"

# Marks the handlers added here, so other handlers are left untouched.
_HANDLER_MARK = "_rag_tenerife_handler"


def setup_logging(level: str | int, logs_dir: str | Path) -> None:
    """Send the root logger to the console and to a file.

    Calling it again replaces the handlers added by the previous call, so
    records are never duplicated.

    Args:
        level: Logging level name (upper case) or number.
        logs_dir: Folder for the log file, created if it does not exist.
    """
    root = logging.getLogger()
    root.setLevel(level)

    logs_path = Path(logs_dir)
    logs_path.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [
        logging.StreamHandler(),
        logging.FileHandler(logs_path / LOG_FILE_NAME, encoding="utf-8"),
    ]

    for handler in list(root.handlers):
        if getattr(handler, _HANDLER_MARK, False):
            root.removeHandler(handler)
            handler.close()

    formatter = logging.Formatter(LOG_FORMAT)
    for handler in handlers:
        handler.setFormatter(formatter)
        setattr(handler, _HANDLER_MARK, True)
        root.addHandler(handler)
