"""Divide cada sección en fragmentos y les asigna sus metadatos."""

import re
import unicodedata
from collections import Counter

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_tenerife.ingestion.models import Chunk, ImageRef, Link, Section

IMAGES_DIR_NAME = "images"


def chunk_sections(
    sections: list[Section], chunk_size: int, chunk_overlap: int
) -> list[Chunk]:
    """Divide las secciones en fragmentos que nunca mezclan dos lugares.

    Argumentos:
        sections: Secciones de la guía en orden de lectura.
        chunk_size: Máximo de caracteres de un fragmento, sin contar su
            encabezado.
        chunk_overlap: Caracteres que comparten los fragmentos consecutivos
            de una sección.

    Devuelve:
        Fragmentos en orden de lectura. Cada imagen de una sección va a un
        solo fragmento, el que contiene el texto inmediatamente anterior.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    counts: Counter[str] = Counter()
    chunks: list[Chunk] = []
    for section in sections:
        spans = []
        for document in splitter.create_documents([section.text]):
            # Con tamaño 1 el divisor devuelve también separadores sueltos,
            # que no tienen texto ni pertenecen a ninguna página.
            if not document.page_content.strip():
                continue
            start = document.metadata["start_index"]
            spans.append((start, start + len(document.page_content)))

        images: list[list[ImageRef]] = [[] for _ in spans]
        for offset, name, page in section.images:
            index = _chunk_at(spans, offset)
            images[index].append(ImageRef(f"{IMAGES_DIR_NAME}/{name}", page))

        heading = " > ".join(filter(None, [section.zone, section.place]))
        slug = _slug(heading)
        for index, (start, end) in enumerate(spans):
            counts[slug] += 1
            pages = [
                page
                for first, last, page in section.pages
                if first < end and last > start
            ]
            links = [
                Link(section.text[link.start : link.end], link.url)
                for link in section.links
                if link.start < end and link.end > start
            ]
            links += [
                Link("", url)
                for offset, url in section.link_areas
                if _chunk_at(spans, offset) == index
            ]
            chunks.append(
                Chunk(
                    chunk_id=f"{slug}-{counts[slug]:02d}",
                    zone=section.zone,
                    place=section.place,
                    page_start=min(pages),
                    page_end=max(pages),
                    links=tuple(dict.fromkeys(links)),
                    images=tuple(images[index]),
                    text=f"{heading}\n{section.text[start:end]}",
                )
            )
    return chunks


def _chunk_at(spans: list[tuple[int, int]], offset: int) -> int:
    """Devuelve el primer fragmento que llega a ``offset``, o el último."""
    return next(
        (i for i, (_, end) in enumerate(spans) if end >= offset),
        len(spans) - 1,
    )


def _slug(text: str) -> str:
    """Convierte un encabezado en un identificador ASCII en minúsculas."""
    ascii_text = (
        unicodedata.normalize("NFKD", text)
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    return re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")
