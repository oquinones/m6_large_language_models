"""Ejecuta la ingesta con ``python -m rag_tenerife.ingestion``."""

import logging
import sys

from rag_tenerife.core.config import get_settings
from rag_tenerife.core.exceptions import RagTenerifeError
from rag_tenerife.core.logging_setup import setup_logging
from rag_tenerife.ingestion.pipeline import run_ingestion

logger = logging.getLogger("rag_tenerife.ingestion")


def main() -> int:
    """Ingiere la guía, registra un resumen y devuelve el código de salida."""
    settings = get_settings()
    setup_logging(settings.log_level, settings.logs_dir)
    try:
        summary = run_ingestion(settings)
    except RagTenerifeError as error:
        logger.error("La ingesta ha fallado. %s", error)
        return 1
    logger.info(
        "Ingesta terminada: %d fragmentos, %d imágenes y %d lugares (%s).",
        summary.chunks,
        summary.images,
        len(summary.places),
        ", ".join(summary.places),
    )
    logger.info("Resultado guardado en %s", settings.processed_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
