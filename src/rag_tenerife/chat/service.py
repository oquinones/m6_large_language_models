"""Servicio de chat que comparten todas las interfaces."""

import datetime as dt
import logging
import threading
from collections.abc import Callable, Generator, Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from rag_tenerife.chat.citations import (
    Source,
    resolve_citations,
    strip_citations,
)
from rag_tenerife.chat.llm import (
    bind_tools,
    create_llm,
    invoke_llm,
    is_truncated,
    stream_llm,
)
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
from rag_tenerife.tools.registry import (
    GET_WEATHER_TOOL,
    ToolCallRecord,
    ToolFailure,
    run_tool_call,
)
from rag_tenerife.tools.weather import WeatherClient

logger = logging.getLogger(__name__)

# Recibe la consulta y devuelve los fragmentos, del mejor al peor.
type Retriever = Callable[[str], list[SearchResult]]

# Pide la respuesta al modelo: genera el texto que haya que transmitir y
# devuelve el mensaje completo.
type _ModelCall = Callable[
    [Any, list[BaseMessage]], Generator[str, None, AIMessage]
]

# Qdrant local admite un solo cliente por carpeta, también dentro del mismo
# proceso: las sesiones que lo comparten buscan por turnos.
_LOCAL_INDEX_LOCK = threading.Lock()

_QUOTES = ('""', "«»", "“”")


@dataclass(frozen=True)
class ChatAnswer:
    """Lo que produce un turno.

    Atributos:
        answer: Respuesta, con las citas ``[n]``.
        sources: Fragmentos citados, ordenados por número.
        search_query: Consulta con la que se ha buscado en la guía.
        truncated: Si la respuesta se cortó por ``llm_max_tokens``.
        tool_calls: Llamadas a herramientas, en orden, con lo que devolvieron.
    """

    answer: str
    sources: tuple[Source, ...]
    search_query: str
    truncated: bool = False
    tool_calls: tuple[ToolCallRecord, ...] = ()


@dataclass(frozen=True)
class TextDelta:
    """Trozo de texto del modelo, tal como llega."""

    text: str


@dataclass(frozen=True)
class ToolsRequested:
    """El modelo pide herramientas y todavía no hay respuesta.

    El texto recibido hasta ahora no forma parte de ella.
    """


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
        weather: WeatherClient | None = None,
    ) -> None:
        """Guarda los ajustes y las dependencias que se quieran sustituir.

        Argumentos:
            settings: Modelo, clave, índice y límite del historial.
            llm: Modelo de chat; por defecto el de OpenAI.
            retriever: Búsqueda; por defecto la híbrida sobre el índice.
            token_counter: Contador del historial; por defecto el de tiktoken.
            weather: Cliente del pronóstico; por defecto el de Open-Meteo.
        """
        self._settings = settings
        self._llm = llm
        self._retriever = retriever or self._search_guide
        self._token_counter = token_counter
        self._weather = weather or WeatherClient(settings)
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
        # Sin transmisión, lo último que se genera es la respuesta.
        *_, answer = self._run_turn(question, conversation, _invoke_whole)
        return answer

    def ask_stream(
        self, question: str, conversation: Conversation
    ) -> Iterator[TextDelta | ToolsRequested | ChatAnswer]:
        """Como ``ask``, pero entrega la respuesta según la genera el modelo.

        No hace nada hasta que se itera. Genera:

        - ``TextDelta`` por cada trozo de texto, sin procesar.
        - ``ToolsRequested`` cuando una ronda pide herramientas, antes de
          ejecutarlas. El texto anterior se descarta.
        - ``ChatAnswer`` al final, igual que el de ``ask``. Su ``answer``
          sustituye al texto transmitido, que puede traer citas inexistentes
          o sin normalizar.

        El turno se añade a la conversación justo antes del ``ChatAnswer``;
        si algo falla o se deja de iterar antes, no cambia.

        Lanza, al iterar:
            ChatError: La pregunta está vacía, falla el modelo o no devuelve
                texto.
            ConfigurationError: No hay clave de OpenAI.
            RetrievalError: No hay índice o no se puede buscar en él.
        """
        for event in self._run_turn(question, conversation, stream_llm):
            yield TextDelta(event) if isinstance(event, str) else event

    def _run_turn(
        self,
        question: str,
        conversation: Conversation,
        call_model: _ModelCall,
    ) -> Iterator[str | ToolsRequested | ChatAnswer]:
        """Responde un turno pidiendo la respuesta con ``call_model``.

        Genera el texto que entregue ``call_model``, un ``ToolsRequested`` por
        cada ronda de herramientas y, por último, el ``ChatAnswer``.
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
        tooled_llm = bind_tools(self._llm, [GET_WEATHER_TOOL])
        # La misma fecha para el prompt y para validar las llamadas, aunque
        # el turno pase de medianoche.
        today = None if tooled_llm is None else self._weather.today()
        messages = build_answer_messages(
            history, question, results, today=today
        )
        reply, tool_calls = yield from self._generate(
            messages, tooled_llm, today, call_model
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
        yield ChatAnswer(answer, sources, query, truncated, tool_calls)

    def _generate(
        self,
        messages: list[BaseMessage],
        tooled_llm: Any | None,
        today: dt.date | None,
        call_model: _ModelCall,
    ) -> Generator[
        str | ToolsRequested,
        None,
        tuple[AIMessage, tuple[ToolCallRecord, ...]],
    ]:
        """Genera la respuesta, ejecutando las herramientas que pida.

        Tras ``tool_max_rounds`` rondas de llamadas, la respuesta se pide al
        modelo sin herramientas. Si el servicio del tiempo no responde, no se
        vuelve a consultar en el mismo turno.
        """
        messages = list(messages)
        records: list[ToolCallRecord] = []
        outage: ToolFailure | None = None
        if tooled_llm is not None:
            for _ in range(self._settings.tool_max_rounds):
                reply = yield from call_model(tooled_llm, messages)
                calls = [*reply.tool_calls, *reply.invalid_tool_calls]
                if not calls:
                    return reply, tuple(records)
                yield ToolsRequested()
                messages.append(reply)
                # Cada llamada necesita su respuesta, o la API rechaza la
                # siguiente petición.
                for call in calls:
                    # Los argumentos que no son JSON llegan como texto.
                    record = run_tool_call(
                        call["name"] or "",
                        "" if call["args"] is None else call["args"],
                        self._weather,
                        today=today,
                        outage=outage,
                    )
                    if record.error and record.error.kind == "unavailable":
                        outage = record.error
                    records.append(record)
                    messages.append(
                        ToolMessage(
                            record.to_content(),
                            tool_call_id=call["id"] or "",
                            status="success" if record.result else "error",
                        )
                    )
        reply = yield from call_model(self._llm, messages)
        return reply, tuple(records)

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
        lock = (
            nullcontext() if self._settings.qdrant_url else _LOCAL_INDEX_LOCK
        )
        with lock:
            return search(
                query,
                self._settings,
                mode=SearchMode.HYBRID,
                dense_embeddings=self._dense_embeddings,
                sparse_embeddings=self._sparse_embeddings,
            )


def _invoke_whole(
    llm: Any, messages: list[BaseMessage]
) -> Generator[str, None, AIMessage]:
    """``invoke_llm`` con la forma de ``stream_llm``: no transmite texto."""
    yield from ()
    return invoke_llm(llm, messages)


def _unquote(text: str) -> str:
    """Quita las comillas que rodean todo el texto."""
    for opening, closing in _QUOTES:
        if len(text) > 1 and text[0] == opening and text[-1] == closing:
            return text[1:-1].strip()
    return text
