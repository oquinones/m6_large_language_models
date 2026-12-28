"""Historial de conversación con un límite de tokens."""

from collections.abc import Callable

import tiktoken
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    trim_messages,
)

from rag_tenerife.core.exceptions import ChatError

# Codificación alternativa para los modelos que tiktoken aún no reconoce.
_DEFAULT_ENCODING = "o200k_base"
# Número aproximado de tokens que el formato de chat añade a cada mensaje.
_TOKENS_PER_MESSAGE = 3

type TokenCounter = Callable[[list[BaseMessage]], int]


def create_token_counter(model: str) -> TokenCounter:
    """Devuelve un contador de tokens para los mensajes de ``model``.

    En el primer uso, tiktoken descarga la codificación y la guarda en caché.

    Excepciones:
        ChatError: No se puede descargar o cargar la codificación.
    """
    try:
        try:
            encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            encoding = tiktoken.get_encoding(_DEFAULT_ENCODING)
    except Exception as error:
        raise ChatError(
            "No se puede cargar el contador de tokens; la primera vez hace "
            f"falta conexión para descargarlo ({error})."
        ) from error

    def count(messages: list[BaseMessage]) -> int:
        """Suma los tokens del texto y del formato de cada mensaje."""
        return sum(
            # Los tokens especiales se tratan como texto porque pueden aparecer
            # en las preguntas.
            len(encoding.encode(str(message.text), disallowed_special=()))
            + _TOKENS_PER_MESSAGE
            for message in messages
        )

    return count


class Conversation:
    """Historial de la sesión con cada pregunta original y su respuesta."""

    def __init__(self) -> None:
        """Inicializa el historial sin turnos."""
        self._messages: tuple[BaseMessage, ...] = ()

    @property
    def messages(self) -> list[BaseMessage]:
        """Devuelve una copia del historial en orden cronológico."""
        return list(self._messages)

    def add_turn(
        self,
        question: str,
        answer: str,
        *,
        max_tokens: int,
        token_counter: TokenCounter,
    ) -> None:
        """Añade un turno y elimina los más antiguos hasta respetar el límite.

        Solo se conservan turnos completos. Si el último supera el límite por
        sí solo, el historial queda vacío.
        """
        turn = [HumanMessage(question), AIMessage(answer)]
        self._messages = tuple(
            trim_messages(
                [*self._messages, *turn],
                max_tokens=max_tokens,
                token_counter=token_counter,
                strategy="last",
                start_on="human",
                allow_partial=False,
            )
        )

    def reset(self) -> None:
        """Elimina todos los turnos del historial."""
        self._messages = ()
