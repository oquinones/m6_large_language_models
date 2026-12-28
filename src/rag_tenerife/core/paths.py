"""Raíz del proyecto y rutas predeterminadas del sistema de archivos."""

import os
from pathlib import Path


def _find_project_root() -> Path:
    """Devuelve el directorio raíz del proyecto.

    La variable de entorno ``RAG_TENERIFE_ROOT`` tiene prioridad si contiene un
    valor y es necesaria en instalaciones no editables, como las de Docker. En
    su ausencia, la raíz se deduce de la ubicación de este archivo en el árbol
    de código fuente.
    """
    root = os.environ.get("RAG_TENERIFE_ROOT", "").strip()
    if root:
        return Path(root).expanduser().resolve()
    # La raíz está tres niveles por encima de ``core`` en
    # src/rag_tenerife/core/paths.py.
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
    """Convierte ``path`` en una ruta absoluta.

    Primero sustituye el carácter inicial ``~`` por la ruta del directorio
    personal. Las rutas relativas se resuelven desde la raíz del proyecto.
    """
    return PROJECT_ROOT / Path(path).expanduser()
