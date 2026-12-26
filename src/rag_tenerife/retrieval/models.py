"""Datos que recibe y devuelve la búsqueda."""

from dataclasses import dataclass
from enum import StrEnum

from rag_tenerife.ingestion.models import Chunk


class SearchMode(StrEnum):
    """Vectores con los que se busca."""

    HYBRID = "hybrid"
    DENSE = "dense"
    SPARSE = "sparse"


@dataclass(frozen=True)
class SearchResult:
    """Fragmento encontrado y su puntuación.

    La escala de ``score`` depende del modo: similitud coseno en ``dense``,
    BM25 en ``sparse`` y fusión RRF en ``hybrid``. No son comparables.
    """

    chunk: Chunk
    score: float


@dataclass(frozen=True)
class IndexSummary:
    """Lo que ha producido una indexación."""

    chunks: int
    collection: str
