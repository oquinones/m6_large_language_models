"""Agrupa los elementos de la guía en una sección por lugar."""

from collections import Counter

from rag_tenerife.ingestion.models import (
    ImageItem,
    Item,
    LinkArea,
    LinkSpan,
    Outline,
    Section,
    TextLine,
)

_PLACE_BULLET = "•"
_SENTENCE_END = (".", ":", "!", "?")


def build_sections(items: list[Item]) -> list[Section]:
    """Asigna cada línea, imagen y enlace al lugar correspondiente.

    Una viñeta de primer nivel seguida de texto en negrita indica el inicio
    de un lugar. Los encabezados de zona se escriben en mayúsculas y negrita,
    con el mismo tamaño de letra que el cuerpo del texto. El contenido previo
    que no pertenece a otro lugar, como el título de la guía, se conserva al
    inicio de la sección.

    Argumentos:
        items: Elementos de la guía en orden de lectura.

    Devuelve:
        Secciones en orden de lectura. Si no se detectan encabezados de lugar,
        la lista queda vacía.
    """
    body_size = _body_size(items)
    sections: list[Section] = []
    builder: _SectionBuilder | None = None
    pending: list[Item] = []
    zone = ""

    for item in items:
        if isinstance(item, TextLine) and _is_zone(item, body_size):
            zone = _zone_name(item)
            builder = None
        elif isinstance(item, TextLine) and _is_place(item):
            section = Section(zone=zone, place=_place_name(item))
            sections.append(section)
            builder = _SectionBuilder(section)
            for earlier in pending:
                builder.add(earlier)
            pending = []
            builder.add(item)
        elif builder is None:
            pending.append(item)
        else:
            builder.add(item)

    if pending and sections:
        builder = _SectionBuilder(sections[-1])
        for item in pending:
            builder.add(item)
    return sections


def find_outline(items: list[Item]) -> Outline:
    """Devuelve las zonas y los lugares reconocidos por sus encabezados.

    Las zonas sin lugares se conservan para detectar las líneas que se
    interpretaron por error como encabezados de zona. Los lugares anteriores a
    cualquier zona pertenecen a una zona sin nombre.

    Argumentos:
        items: Elementos de la guía en orden de lectura.

    Devuelve:
        Zonas en orden de lectura, cada una con sus lugares.
    """
    body_size = _body_size(items)
    zones: list[tuple[str, list[str]]] = []
    for item in items:
        if not isinstance(item, TextLine):
            continue
        if _is_zone(item, body_size):
            zones.append((_zone_name(item), []))
        elif _is_place(item):
            if not zones:
                zones.append(("", []))
            zones[-1][1].append(_place_name(item))
    return [(zone, tuple(places)) for zone, places in zones]


def _body_size(items: list[Item]) -> float:
    """Devuelve el tamaño de letra de la mayor parte del texto."""
    sizes: Counter[float] = Counter()
    for item in items:
        if isinstance(item, TextLine):
            sizes[round(item.size, 1)] += len(item.text)
    return sizes.most_common(1)[0][0] if sizes else 0


def _is_zone(line: TextLine, body_size: float) -> bool:
    """Indica si una línea es el encabezado de una zona."""
    return (
        not line.bullet
        and line.bold
        and line.text.isupper()
        and abs(line.size - body_size) < 0.5
    )


def _is_place(line: TextLine) -> bool:
    """Indica si una línea es el encabezado de un lugar."""
    return line.bullet == _PLACE_BULLET and bool(_place_name(line))


def _zone_name(line: TextLine) -> str:
    """Devuelve el nombre de la zona que abre un encabezado."""
    return line.text.title()


def _place_name(line: TextLine) -> str:
    """Devuelve el nombre del lugar que abre un encabezado."""
    return line.lead_bold.rstrip(" :")


class _SectionBuilder:
    """Añade elementos a una sección y une en párrafos las líneas partidas."""

    def __init__(self, section: Section) -> None:
        self.section = section
        self.previous: TextLine | None = None

    def add(self, item: Item) -> None:
        """Añade un elemento al final de la sección."""
        section = self.section
        if isinstance(item, ImageItem):
            section.images.append((len(section.text), item.name, item.page))
        elif isinstance(item, LinkArea):
            section.link_areas.append((len(section.text), item.url))
        else:
            self._add_line(item)

    def _add_line(self, line: TextLine) -> None:
        section = self.section
        separator = ""
        if section.text:
            separator = " " if self._continues(line) else "\n"
        start = len(section.text) + len(separator)
        section.text += separator + line.text
        section.pages.append((start, len(section.text), line.page))
        for link in line.links:
            self._add_link(
                LinkSpan(start + link.start, start + link.end, link.url)
            )
        self.previous = line

    def _add_link(self, link: LinkSpan) -> None:
        """Añade un enlace y une sus partes si ocupa dos líneas."""
        links = self.section.links
        if (
            links
            and links[-1].url == link.url
            and not self.section.text[links[-1].end : link.start].strip()
        ):
            link = LinkSpan(links.pop().start, link.end, link.url)
        links.append(link)

    def _continues(self, line: TextLine) -> bool:
        """Indica si ``line`` continúa el párrafo de la línea anterior.

        Se considera una continuación si hay poca distancia entre las líneas o
        si la anterior termina en mitad de una frase, como puede ocurrir al
        cambiar de página.
        """
        previous = self.previous
        if previous is None or line.bullet or _is_place(previous):
            return False
        height = previous.y1 - previous.y0
        close = (
            line.page == previous.page
            and line.y0 - previous.y1 <= 0.5 * height
        )
        unfinished = not previous.text.endswith(_SENTENCE_END)
        return close or (unfinished and line.text[0].islower())
