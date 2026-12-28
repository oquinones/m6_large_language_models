"""Datos que recibe y devuelve la búsqueda."""

from dataclasses import dataclass
from enum import StrEnum

from rag_tenerife.ingestion.models import Chunk


class SearchMode(StrEnum):
    """Vectores utilizados en la búsqueda."""

    HYBRID = "hybrid"
    DENSE = "dense"
    SPARSE = "sparse"


@dataclass(frozen=True)
class SearchResult:
    """Fragmento recuperado y puntuación de relevancia.

    La escala de ``score`` depende del método utilizado. El modo ``dense`` usa
    la similitud coseno, ``sparse`` utiliza BM25 y ``hybrid`` aplica la fusión
    RRF. Las puntuaciones de los tres modos no son directamente comparables.
    """

    chunk: Chunk
    score: float


@dataclass(frozen=True)
class IndexSummary:
    """Resultado de la indexación."""

    chunks: int
    collection: str
