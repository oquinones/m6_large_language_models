"""Estructuras de datos compartidas por las etapas de la ingesta."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LinkSpan:
    """Enlace que abarca los caracteres ``start:end`` de un texto."""

    start: int
    end: int
    url: str


@dataclass(frozen=True)
class TextLine:
    """Una línea visual de una página.

    Atributos:
        page: Número de página, empezando en 1.
        x0: Borde izquierdo de la línea.
        y0: Borde superior de la línea.
        y1: Borde inferior de la línea.
        text: Texto no vacío con los espacios consecutivos reducidos a uno.
        size: Tamaño de letra del texto que sigue a la viñeta.
        bold: Indica si todos los caracteres visibles están en negrita.
        bullet: Viñeta inicial o cadena vacía si no hay viñeta.
        lead_bold: Texto en negrita que abre la línea, tras la viñeta.
        links: Enlaces asociados a segmentos de ``text``.
    """

    page: int
    x0: float
    y0: float
    y1: float
    text: str
    size: float
    bold: bool
    bullet: str = ""
    lead_bold: str = ""
    links: tuple[LinkSpan, ...] = ()


@dataclass(frozen=True)
class ImageItem:
    """Imagen de una página y archivo en el que se guarda."""

    page: int
    x0: float
    y0: float
    name: str
    data: bytes = field(repr=False)
    sha256: str = ""


@dataclass(frozen=True)
class LinkArea:
    """Enlace que no abarca texto, como el que está sobre una imagen."""

    page: int
    x0: float
    y0: float
    url: str


type Item = TextLine | ImageItem | LinkArea

# Zonas en orden de lectura, cada una con los nombres de sus lugares.
type Outline = list[tuple[str, tuple[str, ...]]]


@dataclass
class Section:
    """Contenido de la guía correspondiente a un lugar.

    Atributos:
        zone: Zona a la que pertenece el lugar.
        place: Nombre del lugar.
        text: Texto de la sección, un párrafo por línea.
        pages: ``(start, end, page)`` de cada línea de origen dentro de
            ``text``.
        links: Enlaces sobre partes de ``text``.
        images: ``(offset, name, page)``, donde ``offset`` es la posición de la
            imagen.
        link_areas: ``(offset, url)`` de los enlaces que no abarcan texto.
    """

    zone: str
    place: str
    text: str = ""
    pages: list[tuple[int, int, int]] = field(default_factory=list)
    links: list[LinkSpan] = field(default_factory=list)
    images: list[tuple[int, str, int]] = field(default_factory=list)
    link_areas: list[tuple[int, str]] = field(default_factory=list)


@dataclass(frozen=True)
class Link:
    """Enlace de la guía con su dirección y un texto de anclaje opcional."""

    text: str
    url: str


@dataclass(frozen=True)
class ImageRef:
    """Imagen guardada y página de origen en la guía.

    La ruta ``path`` es relativa al directorio de datos procesados.
    """

    path: str
    page: int


@dataclass(frozen=True)
class Chunk:
    """Fragmento de un lugar listo para su indexación.

    Los campos ``page_start`` y ``page_end`` delimitan las páginas del texto.
    Cada imagen indica por separado su página de origen.
    """

    chunk_id: str
    zone: str
    place: str
    page_start: int
    page_end: int
    links: tuple[Link, ...]
    images: tuple[ImageRef, ...]
    text: str


@dataclass(frozen=True)
class IngestionSummary:
    """Resumen de los resultados de la ingesta."""

    chunks: int
    images: int
    places: tuple[str, ...]
