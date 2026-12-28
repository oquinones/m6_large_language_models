"""Relaciona las citas ``[n]`` de una respuesta con sus fragmentos."""

import re
from dataclasses import dataclass

from rag_tenerife.ingestion.models import ImageRef
from rag_tenerife.retrieval.models import SearchResult

# Admite [1], [1, 3] y [1-3], incluidos los espacios previos a cada cita.
_CITATION = re.compile(
    r"(?P<space>[ \t]*)\[\s*(?P<body>\d+(?:\s*[,;–-]\s*\d+)*)\s*\]"
)
# Las citas normalizadas pueden aparecer juntas o enumeradas, como en [1][2],
# [1], [2] y [3].
_RUN = r"(?:\[\d+\])+(?:[ \t]*(?:[,;]|y|e)[ \t]*(?:\[\d+\])+)*"
# Al inicio de una línea se eliminan los espacios posteriores a la cita. En los
# demás casos se eliminan los anteriores. También se quitan los paréntesis que
# solo contienen citas.
_LINE_START_RUN = re.compile(rf"^{_RUN}[ \t]*", re.MULTILINE)
_INLINE_RUN = re.compile(rf"[ \t]*(?:\([ \t]*{_RUN}[ \t]*\)|{_RUN})")


@dataclass(frozen=True)
class Source:
    """Fragmento citado en una respuesta.

    El atributo ``number`` indica el número entre corchetes. Las rutas de
    ``images`` son relativas al directorio de datos procesados.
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
    """Devuelve la respuesta depurada y las fuentes citadas.

    Elimina las citas sin un fragmento asociado y separa las citas agrupadas en
    marcas individuales, como ``[1][3]``.

    Argumentos:
        answer: Texto del modelo con citas numeradas según la posición de cada
            fragmento, a partir de 1.
        results: Fragmentos en el orden en que se enviaron al modelo.
    """
    cited: set[int] = set()

    def replace(match: re.Match[str]) -> str:
        """Conserva solo los números que corresponden a un fragmento."""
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
    """Elimina las marcas de cita antes de guardar la respuesta.

    Cada turno utiliza su propia numeración de fragmentos, por lo que las
    referencias anteriores pierden su validez.
    """
    return _INLINE_RUN.sub("", _LINE_START_RUN.sub("", answer)).strip()


def _valid_numbers(body: str, total: int) -> list[int]:
    """Extrae los números entre 1 y ``total`` que figuran entre corchetes."""
    numbers: list[int] = []
    for part in re.split(r"[,;]", body):
        bounds = [int(value) for value in re.findall(r"\d+", part)]
        # Se limita el intervalo antes de recorrerlo.
        span = range(max(bounds[0], 1), min(bounds[-1], total) + 1)
        numbers.extend(number for number in span if number not in numbers)
    return numbers


def _to_source(number: int, result: SearchResult) -> Source:
    """Extrae del fragmento los datos que identifican la fuente."""
    chunk = result.chunk
    return Source(
        number=number,
        zone=chunk.zone,
        place=chunk.place,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        images=chunk.images,
    )
