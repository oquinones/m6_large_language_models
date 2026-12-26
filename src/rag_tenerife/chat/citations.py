"""Relaciona las citas ``[n]`` de una respuesta con sus fragmentos."""

import re
from dataclasses import dataclass

from rag_tenerife.ingestion.models import ImageRef
from rag_tenerife.retrieval.models import SearchResult

# Admite [1], [1, 3] y [1-3], con los espacios que la preceden.
_CITATION = re.compile(
    r"(?P<space>[ \t]*)\[\s*(?P<body>\d+(?:\s*[,;–-]\s*\d+)*)\s*\]"
)
# Citas ya normalizadas, seguidas o enumeradas: [1][2], [1], [2] y [3].
_RUN = r"(?:\[\d+\])+(?:[ \t]*(?:[,;]|y|e)[ \t]*(?:\[\d+\])+)*"
# Al principio de una línea sobran los espacios de detrás; en el resto, los
# de delante, y los paréntesis que solo contienen citas.
_LINE_START_RUN = re.compile(rf"^{_RUN}[ \t]*", re.MULTILINE)
_INLINE_RUN = re.compile(rf"[ \t]*(?:\([ \t]*{_RUN}[ \t]*\)|{_RUN})")


@dataclass(frozen=True)
class Source:
    """Fragmento citado en una respuesta.

    ``number`` es el que aparece entre corchetes. Las rutas de ``images``
    son relativas a la carpeta de datos procesados.
    """

    number: int
    zone: str
    place: str
    page_start: int
    page_end: int
    images: tuple[ImageRef, ...]


def resolve_citations(
    answer: str, results: list[SearchResult]
) -> tuple[str, tuple[Source, ...]]:
    """Devuelve la respuesta sin citas inexistentes y las fuentes citadas.

    Argumentos:
        answer: Texto del modelo; cita los fragmentos por su posición,
            empezando en 1.
        results: Fragmentos que se enviaron al modelo, en el mismo orden.

    Las citas agrupadas se reescriben como ``[1][3]``.
    """
    cited: set[int] = set()

    def replace(match: re.Match[str]) -> str:
        """Deja solo los números que corresponden a un fragmento."""
        numbers = _valid_numbers(match["body"], len(results))
        if not numbers:
            return ""
        cited.update(numbers)
        return match["space"] + "".join(f"[{number}]" for number in numbers)

    text = _CITATION.sub(replace, answer).strip()
    sources = tuple(
        _to_source(number, results[number - 1]) for number in sorted(cited)
    )
    return text, sources


def strip_citations(answer: str) -> str:
    """Quita las marcas de cita de una respuesta ya resuelta.

    Es la forma en que se guarda en el historial: sus números no valen para
    los fragmentos de otro turno.
    """
    return _INLINE_RUN.sub("", _LINE_START_RUN.sub("", answer)).strip()


def _valid_numbers(body: str, total: int) -> list[int]:
    """Números entre 1 y ``total`` del interior de unos corchetes."""
    numbers: list[int] = []
    for part in re.split(r"[,;]", body):
        bounds = [int(value) for value in re.findall(r"\d+", part)]
        # Un intervalo se recorta antes de recorrerlo.
        span = range(max(bounds[0], 1), min(bounds[-1], total) + 1)
        numbers.extend(number for number in span if number not in numbers)
    return numbers


def _to_source(number: int, result: SearchResult) -> Source:
    """Toma del fragmento los datos que se muestran como fuente."""
    chunk = result.chunk
    return Source(
        number=number,
        zone=chunk.zone,
        place=chunk.place,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        images=chunk.images,
    )
