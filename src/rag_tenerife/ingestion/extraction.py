"""Lee el texto, los enlaces y las imágenes de un PDF en orden de lectura."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from rag_tenerife.core.exceptions import IngestionError
from rag_tenerife.ingestion.models import (
    ImageItem,
    Item,
    LinkArea,
    LinkSpan,
    TextLine,
)

# Las ligaduras se descomponen en letras individuales y las imágenes se
# procesan por separado.
_TEXT_FLAGS = pymupdf.TEXTFLAGS_RAWDICT & ~(
    pymupdf.TEXT_PRESERVE_LIGATURES | pymupdf.TEXT_PRESERVE_IMAGES
)

_BULLETS = {"•", "▪", "-", "o"}
# Word utiliza la letra «o» como viñeta de segundo nivel. Al extraer el texto,
# se puede confundir con la conjunción disyuntiva.
_BULLET_OUTPUT = {"o": "◦"}


@dataclass
class _Char:
    """Carácter con su estilo y el enlace asociado, si lo hay."""

    value: str
    bold: bool
    size: float
    link: int | None = None


@dataclass
class _Row:
    """Líneas de una página situadas a la misma altura, sin procesar."""

    y0: float
    y1: float
    parts: list[tuple[float, list[_Char], str]]


def extract_items(pdf_path: Path) -> list[Item]:
    """Extrae líneas, imágenes y enlaces sin texto en orden de lectura.

    Argumentos:
        pdf_path: Ruta del archivo PDF que se va a leer.

    Devuelve:
        Elementos ordenados por página, altura y posición horizontal.

    Excepciones:
        IngestionError: El archivo no existe o no se puede leer como PDF.
    """
    if not pdf_path.is_file():
        raise IngestionError(f"No se encuentra el PDF: {pdf_path}")
    try:
        with pymupdf.open(pdf_path) as doc:
            if not doc.is_pdf or doc.needs_pass:
                raise IngestionError(
                    f"El fichero no es un PDF legible: {pdf_path}"
                )
            items: list[Item] = []
            for number, page in enumerate(doc, start=1):
                page_items = [
                    *_text_items(page, number),
                    *_image_items(doc, page, number),
                ]
                items += sorted(page_items, key=lambda i: (i.y0, i.x0))
            return items
    except (
        OSError,
        RuntimeError,
        ValueError,
        pymupdf.mupdf.FzErrorBase,
    ) as error:
        raise IngestionError(
            f"No se puede leer el PDF {pdf_path}: {error}"
        ) from error


def _text_items(page: pymupdf.Page, number: int) -> list[TextLine | LinkArea]:
    """Devuelve las líneas de texto de una página y sus enlaces sin texto."""
    links = [link for link in page.get_links() if link.get("uri")]
    areas = [pymupdf.Rect(link["from"]) for link in links]
    urls = [link["uri"] for link in links]

    raw_lines = []
    for block in page.get_text("rawdict", flags=_TEXT_FLAGS)["blocks"]:
        for line in block.get("lines", []):
            chars = [
                _Char(
                    value=char["c"],
                    bold=bool(span["flags"] & pymupdf.TEXT_FONT_BOLD),
                    size=span["size"],
                    link=_link_at(areas, char["bbox"]),
                )
                for span in line["spans"]
                for char in span["chars"]
            ]
            if "".join(char.value for char in chars).strip():
                raw_lines.append((line["bbox"], chars, _bullet_of(line)))

    items: list[TextLine | LinkArea] = [
        _to_text_line(row, number, urls) for row in _group_rows(raw_lines)
    ]
    covered = {char.link for _, chars, _ in raw_lines for char in chars}
    items += [
        LinkArea(page=number, x0=area.x0, y0=area.y0, url=urls[index])
        for index, area in enumerate(areas)
        if index not in covered
    ]
    return items


def _link_at(areas: list[pymupdf.Rect], bbox: tuple) -> int | None:
    """Devuelve el índice del enlace situado sobre el centro de ``bbox``."""
    centre = pymupdf.Point((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
    return next((i for i, a in enumerate(areas) if centre in a), None)


def _bullet_of(line: dict) -> str:
    """Devuelve la viñeta inicial de la línea o una cadena vacía.

    La viñeta debe ocupar un segmento independiente. La letra «o» solo se
    considera una viñeta si aparece en la fuente Courier que utiliza Word para
    ese fin.
    """
    for span in line["spans"]:
        text = "".join(char["c"] for char in span["chars"]).strip()
        if not text:
            continue
        if text not in _BULLETS:
            return ""
        if text == "o" and "Courier" not in span["font"]:
            return ""
        return text
    return ""


def _group_rows(raw_lines: list[tuple]) -> list[_Row]:
    """Une las líneas superpuestas en vertical, incluidas las viñetas."""
    rows: list[_Row] = []
    for bbox, chars, bullet in sorted(raw_lines, key=lambda r: r[0][1]):
        x0, y0, _, y1 = bbox
        row = rows[-1] if rows else None
        if row is not None:
            overlap = min(y1, row.y1) - max(y0, row.y0)
            if overlap > 0.5 * min(y1 - y0, row.y1 - row.y0):
                row.y0, row.y1 = min(row.y0, y0), max(row.y1, y1)
                row.parts.append((x0, chars, bullet))
                continue
        rows.append(_Row(y0, y1, [(x0, chars, bullet)]))
    return rows


def _to_text_line(row: _Row, number: int, urls: list[str]) -> TextLine:
    """Construye una línea y reduce los espacios consecutivos a uno solo."""
    parts = sorted(row.parts, key=lambda part: part[0])
    chars: list[_Char] = []
    for _, part, _ in parts:
        for char in [_Char(" ", False, 0), *part]:
            if not char.value.isspace():
                chars.append(char)
            elif chars and chars[-1].value != " ":
                chars.append(_Char(" ", char.bold, char.size, char.link))
    if chars[-1].value == " ":
        chars.pop()

    bullet = parts[0][2]
    if bullet:
        chars[0].value = _BULLET_OUTPUT.get(bullet, bullet)
    body = chars[1:] if bullet else chars
    visible = [char for char in body if char.value != " "] or chars

    lead_bold = ""
    for char in body:
        if not (char.bold or char.value == " "):
            break
        lead_bold += char.value

    spans: dict[int, tuple[int, int]] = {}
    for position, char in enumerate(chars):
        if char.link is not None and char.value != " ":
            start, _ = spans.get(char.link, (position, position))
            spans[char.link] = (start, position + 1)

    return TextLine(
        page=number,
        x0=parts[0][0],
        y0=row.y0,
        y1=row.y1,
        text="".join(char.value for char in chars),
        size=visible[0].size,
        bold=all(char.bold for char in visible),
        bullet=bullet,
        lead_bold=lead_bold.strip(),
        links=tuple(
            sorted(
                (LinkSpan(s, e, urls[i]) for i, (s, e) in spans.items()),
                key=lambda span: span.start,
            )
        ),
    )


def _image_items(
    doc: pymupdf.Document, page: pymupdf.Page, number: int
) -> list[ImageItem]:
    """Devuelve las imágenes de una página, nombradas por orden de lectura."""
    infos = sorted(
        page.get_image_info(xrefs=True),
        key=lambda info: (info["bbox"][1], info["bbox"][0]),
    )
    items = []
    for position, info in enumerate(infos, start=1):
        data, extension = _image_bytes(doc, page, info)
        items.append(
            ImageItem(
                page=number,
                x0=info["bbox"][0],
                y0=info["bbox"][1],
                name=f"p{number:02d}_{position}.{extension}",
                data=data,
                sha256=hashlib.sha256(data).hexdigest(),
            )
        )
    return items


def _image_bytes(
    doc: pymupdf.Document, page: pymupdf.Page, info: dict
) -> tuple[bytes, str]:
    """Devuelve el contenido y la extensión de una imagen.

    Se conserva el archivo incrustado, salvo que una máscara suave introduzca
    transparencias. Las imágenes en línea carecen de un objeto propio y se
    generan a partir de la página.
    """
    xref = info["xref"]
    if not xref:
        return page.get_pixmap(clip=info["bbox"]).tobytes("png"), "png"
    image = doc.extract_image(xref)
    if image["smask"]:
        pixmap = pymupdf.Pixmap(doc, xref)
        if not pixmap.alpha:
            pixmap = pymupdf.Pixmap(
                pixmap, pymupdf.Pixmap(doc, image["smask"])
            )
        if min(pixmap.samples_mv[pixmap.n - 1 :: pixmap.n]) < 255:
            return pixmap.tobytes("png"), "png"
    return image["image"], image["ext"]
