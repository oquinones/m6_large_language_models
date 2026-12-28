"""Indexa y busca con ``python -m rag_tenerife.retrieval``."""

import argparse
import logging
import sys

from rag_tenerife.core.config import Settings, get_settings
from rag_tenerife.core.exceptions import RagTenerifeError
from rag_tenerife.core.logging_setup import setup_logging
from rag_tenerife.retrieval.indexing import index_chunks
from rag_tenerife.retrieval.models import SearchMode, SearchResult
from rag_tenerife.retrieval.searching import search

logger = logging.getLogger("rag_tenerife.retrieval")


def main(argv: list[str] | None = None) -> int:
    """Ejecuta el comando solicitado y devuelve el código de salida."""
    arguments = _parse_arguments(argv)
    settings = get_settings()
    setup_logging(settings.log_level, settings.logs_dir)
    try:
        if arguments.command == "index":
            _index(settings)
        else:
            results = search(
                arguments.question,
                settings,
                mode=arguments.mode,
                k=arguments.k,
            )
            _show(results)
    except RagTenerifeError as error:
        action = (
            "La indexación" if arguments.command == "index" else "La búsqueda"
        )
        logger.error("%s ha fallado. %s", action, error)
        return 1
    return 0


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    """Lee el comando y sus opciones desde la terminal."""
    parser = argparse.ArgumentParser(
        prog="python -m rag_tenerife.retrieval",
        description="Índice de búsqueda de la guía de Tenerife.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="indexa los fragmentos de la guía")
    query = commands.add_parser("search", help="busca en el índice")
    query.add_argument("question", help="pregunta, entre comillas")
    query.add_argument(
        "--mode",
        choices=[mode.value for mode in SearchMode],
        default=SearchMode.HYBRID.value,
        help="vectores con los que se busca (por defecto, hybrid)",
    )
    query.add_argument(
        "--k",
        type=int,
        help="número de resultados (por defecto, RETRIEVAL_TOP_K)",
    )
    return parser.parse_args(argv)


def _index(settings: Settings) -> None:
    """Crea el índice y registra un resumen de la operación."""
    summary = index_chunks(settings)
    logger.info(
        "Indexación terminada: %d fragmentos en la colección %r.",
        summary.chunks,
        summary.collection,
    )


def _show(results: list[SearchResult]) -> None:
    """Escribe el lugar, las páginas y la puntuación de cada resultado."""
    if not results:
        print("No se ha encontrado ningún fragmento.")
        return
    for position, result in enumerate(results, start=1):
        chunk = result.chunk
        pages = (
            f"pág. {chunk.page_start}"
            if chunk.page_start == chunk.page_end
            else f"págs. {chunk.page_start}-{chunk.page_end}"
        )
        print(
            f"{position}. {chunk.place} ({chunk.zone}), {pages}, "
            f"puntuación {result.score:.4f}"
        )


if __name__ == "__main__":
    sys.exit(main())
