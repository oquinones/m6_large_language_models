"""Historial de una conversación, recortado por tokens."""

from collections.abc import Callable

import tiktoken
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    trim_messages,
)

from rag_tenerife.core.exceptions import ChatError

# Codificación de los modelos que tiktoken todavía no conoce.
_DEFAULT_ENCODING = "o200k_base"
# Tokens que añade el formato de chat a cada mensaje, aproximadamente.
_TOKENS_PER_MESSAGE = 3

type TokenCounter = Callable[[list[BaseMessage]], int]


def create_token_counter(model: str) -> TokenCounter:
    """Devuelve un contador de tokens de mensajes para ``model``.

    La primera vez, tiktoken descarga la codificación y la guarda en caché.

    Lanza:
        ChatError: La codificación no se puede descargar o cargar.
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
            # Sin tokens especiales: su texto puede venir en una pregunta.
            len(encoding.encode(str(message.text), disallowed_special=()))
            + _TOKENS_PER_MESSAGE
            for message in messages
        )

    return count


class Conversation:
    """Turnos de una sesión: cada pregunta original y su respuesta."""

    def __init__(self) -> None:
        """Empieza sin ningún turno."""
        self._messages: tuple[BaseMessage, ...] = ()

    @property
    def messages(self) -> list[BaseMessage]:
        """Copia del historial, del mensaje más antiguo al más reciente."""
        return list(self._messages)

    def add_turn(
        self,
        question: str,
        answer: str,
        *,
        max_tokens: int,
        token_counter: TokenCounter,
    ) -> None:
        """Añade un turno y descarta los más antiguos que no quepan.

        Se conservan turnos completos; si ni el último cabe, el historial
        queda vacío.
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
        """Olvida todos los turnos."""
        self._messages = ()
