"""Raíz del proyecto y rutas predeterminadas del sistema de ficheros."""

import os
from pathlib import Path


def _find_project_root() -> Path:
    """Devuelve la raíz del proyecto.

    Tiene preferencia la variable de entorno ``RAG_TENERIFE_ROOT`` si no
    está en blanco, necesaria en las instalaciones no editables (p. ej.,
    Docker). En otro caso, la raíz se deduce de la ubicación de este fichero
    en el árbol de fuentes.
    """
    root = os.environ.get("RAG_TENERIFE_ROOT", "").strip()
    if root:
        return Path(root).expanduser().resolve()
    # src/rag_tenerife/core/paths.py -> tres niveles por encima de ``core``.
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
    """Devuelve ``path`` como absoluta; las relativas cuelgan de la raíz.

    Antes, un ``~`` inicial se expande al directorio personal.
    """
    return PROJECT_ROOT / Path(path).expanduser()
