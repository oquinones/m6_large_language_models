"""Conversación en la terminal con ``python -m rag_tenerife.chat``."""

import logging
import sys

from rag_tenerife.chat.citations import Source
from rag_tenerife.chat.memory import Conversation
from rag_tenerife.chat.service import ChatAnswer, ChatService
from rag_tenerife.core.config import get_settings
from rag_tenerife.core.exceptions import RagTenerifeError
from rag_tenerife.core.logging_setup import setup_logging
from rag_tenerife.tools import ToolCallRecord

RESET_COMMAND = "/reiniciar"
EXIT_COMMAND = "/salir"

logger = logging.getLogger("rag_tenerife.chat")


def main() -> int:
    """Atiende preguntas hasta que se pide salir."""
    settings = get_settings()
    setup_logging(settings.log_level, settings.logs_dir)
    if settings.log_level != "DEBUG":
        _quiet_console()
    service = ChatService(settings)
    conversation = Conversation()
    print(
        "Asistente turístico de Tenerife. Escribe tu pregunta, "
        f"{RESET_COMMAND} para empezar de nuevo o {EXIT_COMMAND} para salir."
    )
    try:
        _talk(service, conversation)
    except (EOFError, KeyboardInterrupt):
        print()
    return 0


def _talk(service: ChatService, conversation: Conversation) -> None:
    """Lee preguntas y órdenes hasta la de salida."""
    while True:
        line = input("\nTú: ").strip()
        command = line.lower()
        if command == EXIT_COMMAND:
            return
        if command == RESET_COMMAND:
            conversation.reset()
            print("Conversación reiniciada.")
        elif line:
            try:
                _show(service.ask(line, conversation))
            except RagTenerifeError as error:
                logger.error("No se ha podido responder. %s", error)


def _quiet_console() -> None:
    """Deja los mensajes informativos solo en el fichero de registro."""
    for handler in logging.getLogger().handlers:
        # El de fichero es una subclase y no cambia.
        if type(handler) is logging.StreamHandler:
            handler.setLevel(logging.WARNING)


def _show(answer: ChatAnswer) -> None:
    """Escribe la respuesta, el aviso de corte, el tiempo y las fuentes."""
    print(f"\nAsistente: {answer.answer}")
    if answer.truncated:
        print(
            "\nAviso: la respuesta se ha cortado por el máximo de tokens "
            "(LLM_MAX_TOKENS)."
        )
    if answer.tool_calls:
        # Sin resultados puede que no se llegara a llamar a la API.
        obtained = any(call.result for call in answer.tool_calls)
        print(
            "\nSe ha consultado el tiempo:"
            if obtained
            else "\nNo se ha obtenido ningún pronóstico:"
        )
        for call in answer.tool_calls:
            print(f"  {_describe_call(call)}")
        if obtained:
            print("Fuente del pronóstico: Open-Meteo (https://open-meteo.com)")
    if answer.sources:
        print("\nFuentes:")
        for source in answer.sources:
            print(f"  {_describe(source)}")


def _describe_call(call: ToolCallRecord) -> str:
    """Una línea con el pronóstico obtenido o el motivo del fallo."""
    if call.result is None:
        return f"Sin resultado: {call.error.message}"
    day = call.result
    return (
        f"{day.date.isoformat()}, {day.location}: {day.sky}, "
        f"{day.temperature_min_c:g} a {day.temperature_max_c:g} °C, "
        f"lluvia {day.rain_probability_pct:g} %, "
        f"viento hasta {day.wind_max_kmh:g} km/h"
    )


def _describe(source: Source) -> str:
    """Una línea con el lugar, las páginas y las imágenes de una fuente."""
    pages = (
        f"pág. {source.page_start}"
        if source.page_start == source.page_end
        else f"págs. {source.page_start}-{source.page_end}"
    )
    line = f"[{source.number}] {source.place} ({source.zone}), {pages}"
    if source.images:
        line += f"; imágenes: {', '.join(i.path for i in source.images)}"
    return line


if __name__ == "__main__":
    sys.exit(main())
