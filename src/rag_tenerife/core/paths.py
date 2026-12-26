"""Project root and default filesystem paths."""

import os
from pathlib import Path


def _find_project_root() -> Path:
    """Return the project root.

    A non-blank ``RAG_TENERIFE_ROOT`` environment variable wins, which is
    needed by non-editable installs (e.g. Docker). Otherwise the root is
    deduced from the location of this file in the source tree.
    """
    root = os.environ.get("RAG_TENERIFE_ROOT", "").strip()
    if root:
        return Path(root).expanduser().resolve()
    # src/rag_tenerife/core/paths.py -> three levels above ``core``.
    return Path(__file__).resolve().parents[3]


PROJECT_ROOT = _find_project_root()

ENV_FILE = PROJECT_ROOT / ".env"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
QDRANT_DIR = DATA_DIR / "qdrant"
LOGS_DIR = PROJECT_ROOT / "logs"
PDF_PATH = RAW_DIR / "TENERIFE.pdf"
EXCLUDED_IMAGES_PATH = RAW_DIR / "excluded_images.yaml"


def resolve_path(path: str | Path) -> Path:
    """Return ``path`` as absolute, relative ones hanging from the root.

    A leading ``~`` is expanded to the home directory first.
    """
    return PROJECT_ROOT / Path(path).expanduser()
