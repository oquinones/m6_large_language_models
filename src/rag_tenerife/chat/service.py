"""Servicio de chat que comparten todas las interfaces."""

import logging
from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage

from rag_tenerife.chat.citations import (
    Source,
    resolve_citations,
    strip_citations,
)
from rag_tenerife.chat.llm import create_llm, invoke_llm, is_truncated
from rag_tenerife.chat.memory import (
    Conversation,
    TokenCounter,
    create_token_counter,
)
from rag_tenerife.chat.prompts import (
    build_answer_messages,
    build_rewrite_messages,
)
from rag_tenerife.core.config import Settings
from rag_tenerife.core.exceptions import ChatError
from rag_tenerife.retrieval.embeddings import (
    create_dense_embeddings,
    create_sparse_embeddings,
)
from rag_tenerife.retrieval.models import SearchMode, SearchResult
from rag_tenerife.retrieval.searching import search

logger = logging.getLogger(__name__)

# Recibe la consulta y devuelve los fragmentos, del mejor al peor.
type Retriever = Callable[[str], list[SearchResult]]

_QUOTES = ('""', "«»", "“”")


@dataclass(frozen=True)
class ChatAnswer:
    """Lo que produce un turno.

    Atributos:
        answer: Respuesta, con las citas ``[n]``.
        sources: Fragmentos citados, ordenados por número.
        search_query: Consulta con la que se ha buscado en la guía.
        truncated: Si la respuesta se cortó por ``llm_max_tokens``.
    """

    answer: str
    sources: tuple[Source, ...]
    search_query: str
    truncated: bool = False


class ChatService:
    """Responde preguntas sobre la guía dentro de una conversación.

    No guarda estado de ninguna sesión: cada una tiene su ``Conversation``.
    El modelo, los embeddings y el contador de tokens se crean al usarlos por
    primera vez y se reutilizan.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        llm: BaseChatModel | None = None,
        retriever: Retriever | None = None,
        token_counter: TokenCounter | None = None,
    ) -> None:
        """Guarda los ajustes y las dependencias que se quieran sustituir.

        Argumentos:
            settings: Modelo, clave, índice y límite del historial.
            llm: Modelo de chat; por defecto el de OpenAI.
            retriever: Búsqueda; por defecto la híbrida sobre el índice.
            token_counter: Contador del historial; por defecto el de tiktoken.
        """
        self._settings = settings
        self._llm = llm
        self._retriever = retriever or self._search_guide
        self._token_counter = token_counter
        self._dense_embeddings = None
        self._sparse_embeddings = None

    def ask(self, question: str, conversation: Conversation) -> ChatAnswer:
        """Responde y añade el turno a la conversación.

        Si algo falla, la conversación no cambia.

        Lanza:
            ChatError: La pregunta está vacía, falla el modelo o no devuelve
                texto.
            ConfigurationError: No hay clave de OpenAI.
            RetrievalError: No hay índice o no se puede buscar en él.
        """
        question = question.strip()
        if not question:
            raise ChatError("La pregunta está vacía.")
        if self._token_counter is None:
            self._token_counter = create_token_counter(
                self._settings.llm_model
            )
        if self._llm is None:
            self._llm = create_llm(self._settings)

        history = conversation.messages
        query = self._search_query(history, question)
        results = self._retriever(query)
        reply = self._generate(
            build_answer_messages(history, question, results)
        )
        answer, sources = resolve_citations(str(reply.text), results)
        truncated = is_truncated(reply)
        if not answer:
            hint = " Aumenta LLM_MAX_TOKENS." if truncated else ""
            raise ChatError(f"El modelo no ha devuelto ningún texto.{hint}")

        conversation.add_turn(
            question,
            strip_citations(answer),
            max_tokens=self._settings.history_max_tokens,
            token_counter=self._token_counter,
        )
        return ChatAnswer(answer, sources, query, truncated)

    def _generate(self, messages: list[BaseMessage]) -> AIMessage:
        """Genera la respuesta; aquí irá el bucle de herramientas."""
        return invoke_llm(self._llm, messages)

    def _search_query(self, history: list[BaseMessage], question: str) -> str:
        """Reescribe con el historial la pregunta que se va a buscar.

        Sin historial, o si la reescritura falla, sale vacía o se corta, se
        busca la pregunta original.
        """
        if not history:
            return question
        try:
            reply = invoke_llm(
                self._llm, build_rewrite_messages(history, question)
            )
        except ChatError as error:
            logger.warning(
                "No se ha reescrito la pregunta; se busca la original. %s",
                error,
            )
            return question
        query = _unquote(" ".join(str(reply.text).split()))
        if not query or is_truncated(reply):
            return question
        logger.debug("Consulta de búsqueda: %r", query)
        return query

    def _search_guide(self, query: str) -> list[SearchResult]:
        """Búsqueda híbrida en el índice de la guía."""
        if self._dense_embeddings is None:
            self._dense_embeddings = create_dense_embeddings(self._settings)
        if self._sparse_embeddings is None:
            self._sparse_embeddings = create_sparse_embeddings()
        return search(
            query,
            self._settings,
            mode=SearchMode.HYBRID,
            dense_embeddings=self._dense_embeddings,
            sparse_embeddings=self._sparse_embeddings,
        )


def _unquote(text: str) -> str:
    """Quita las comillas que rodean todo el texto."""
    for opening, closing in _QUOTES:
        if len(text) > 1 and text[0] == opening and text[-1] == closing:
            return text[1:-1].strip()
    return text
