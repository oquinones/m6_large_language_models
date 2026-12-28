"""Conversación en la terminal con ``python -m rag_tenerife.chat``."""

import logging
import sys

from rag_tenerife.chat.citations import Source
from rag_tenerife.chat.formatting import describe_call, describe_source
from rag_tenerife.chat.memory import Conversation
from rag_tenerife.chat.service import ChatAnswer, ChatService
from rag_tenerife.core.config import get_settings
from rag_tenerife.core.exceptions import RagTenerifeError
from rag_tenerife.core.logging_setup import setup_logging

RESET_COMMAND = "/reiniciar"
EXIT_COMMAND = "/salir"

logger = logging.getLogger("rag_tenerife.chat")


def main() -> int:
    """Atiende las consultas hasta que el usuario solicita salir."""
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
    """Lee las preguntas y los comandos hasta recibir la orden de salida."""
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
    """Guarda los mensajes informativos solo en el archivo de registro."""
    for handler in logging.getLogger().handlers:
        # El manejador de archivos es una subclase y conserva su configuración.
        if type(handler) is logging.StreamHandler:
            handler.setLevel(logging.WARNING)


def _show(answer: ChatAnswer) -> None:
    """Muestra la respuesta, los avisos, el pronóstico y las fuentes."""
    print(f"\nAsistente: {answer.answer}")
    if answer.truncated:
        print(
            "\nAviso: la respuesta se ha cortado por el máximo de tokens "
            "(LLM_MAX_TOKENS)."
        )
    if answer.tool_calls:
        # La ausencia de resultados puede indicar que no se llegó a consultar
        # la API.
        obtained = any(call.result for call in answer.tool_calls)
        print(
            "\nSe ha consultado el tiempo:"
            if obtained
            else "\nNo se ha obtenido ningún pronóstico:"
        )
        for call in answer.tool_calls:
            print(f"  {describe_call(call)}")
        if obtained:
            print("Fuente del pronóstico: Open-Meteo (https://open-meteo.com)")
    if answer.sources:
        print("\nFuentes:")
        for source in answer.sources:
            print(f"  {_describe(source)}")


def _describe(source: Source) -> str:
    """Resume el lugar, las páginas y las imágenes en una línea."""
    line = describe_source(source)
    if source.images:
        line += f"; imágenes: {', '.join(i.path for i in source.images)}"
    return line


if __name__ == "__main__":
    sys.exit(main())
