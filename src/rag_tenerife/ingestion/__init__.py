"""Ingesta de la guía: texto, enlaces e imágenes en fragmentos por lugar."""

from rag_tenerife.ingestion.models import (
    Chunk,
    ImageRef,
    IngestionSummary,
    Link,
)
from rag_tenerife.ingestion.pipeline import run_ingestion
