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

# Devuelve los fragmentos ordenados por relevancia para la consulta recibida.
type Retriever = Callable[[str], list[SearchResult]]

# Solicita la respuesta al modelo, transmite el texto y devuelve el mensaje
# completo.
type _ModelCall = Callable[
    [Any, list[BaseMessage]], Generator[str, None, AIMessage]
]

# Qdrant en modo local admite un solo cliente por directorio, incluso dentro de
# un mismo proceso. Las sesiones que comparten el índice realizan las búsquedas
# de forma secuencial.
_LOCAL_INDEX_LOCK = threading.Lock()

_QUOTES = ('""', "«»", "“”")


@dataclass(frozen=True)
class ChatAnswer:
    """Resultado de un turno de conversación.

    Atributos:
        answer: Respuesta con las marcas de cita ``[n]``.
        sources: Fragmentos citados, ordenados por número.
        search_query: Consulta utilizada para buscar información en la guía.
        truncated: Indica si se alcanzó el límite ``llm_max_tokens`` y se
            interrumpió la respuesta.
        tool_calls: Llamadas a herramientas y sus resultados, en orden de
            ejecución.
    """

    answer: str
    sources: tuple[Source, ...]
    search_query: str
    truncated: bool = False
    tool_calls: tuple[ToolCallRecord, ...] = ()


@dataclass(frozen=True)
class TextDelta:
    """Fragmento de texto recibido del modelo, sin procesar."""

    text: str


@dataclass(frozen=True)
class ToolsRequested:
    """Solicitud de herramientas previa a la respuesta del modelo.

    El texto recibido hasta este momento se descarta.
    """


class ChatService:
    """Gestiona las preguntas sobre la guía en una conversación.

    Cada sesión conserva su propio estado en un objeto ``Conversation``. El
    servicio crea el modelo, los generadores de vectores y el contador de
    tokens en el primer uso y los reutiliza en las consultas posteriores.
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
        """Guarda la configuración y las dependencias del servicio.

        Argumentos:
            settings: Modelo, clave de API, índice y límite del historial.
            llm: Modelo de chat. Por defecto, se utiliza el de OpenAI.
            retriever: Función de búsqueda. Por defecto, realiza una búsqueda
                híbrida en el índice.
            token_counter: Contador de tokens del historial. Por defecto, se
                utiliza tiktoken.
            weather: Cliente meteorológico. Por defecto, se utiliza Open-Meteo.
        """
        self._settings = settings
        self._llm = llm
        self._retriever = retriever or self._search_guide
        self._token_counter = token_counter
        self._weather = weather or WeatherClient(settings)
        self._dense_embeddings = None
        self._sparse_embeddings = None

    def ask(self, question: str, conversation: Conversation) -> ChatAnswer:
        """Responde a la pregunta y añade el turno a la conversación.

        Si se produce un error, la conversación permanece intacta.

        Excepciones:
            ChatError: La pregunta está vacía, el modelo falla o la respuesta
                carece de texto.
            ConfigurationError: Falta la clave de OpenAI.
            RetrievalError: El índice no existe o no se puede consultar.
        """
        # Sin transmisión progresiva, el último valor generado es la respuesta
        # completa.
        *_, answer = self._run_turn(question, conversation, _invoke_whole)
        return answer

    def ask_stream(
        self, question: str, conversation: Conversation
    ) -> Iterator[TextDelta | ToolsRequested | ChatAnswer]:
        """Entrega la respuesta a medida que el modelo la genera.

        La ejecución comienza al iniciar la iteración. El generador produce los
        siguientes eventos.

        - ``TextDelta`` contiene cada fragmento de texto sin procesar.

        - ``ToolsRequested`` indica que el modelo solicitó herramientas. Se
          emite antes de ejecutarlas y se descarta el texto anterior.

        - ``ChatAnswer`` contiene la respuesta final, procesada como en
          ``ask``. Su campo ``answer`` sustituye al texto provisional, que
          puede incluir citas inexistentes o sin normalizar.

        El turno se añade justo antes de emitir ``ChatAnswer``. Si la iteración
        falla o se interrumpe antes, la conversación permanece intacta.

        Excepciones durante la iteración:
            ChatError: La pregunta está vacía, el modelo falla o la respuesta
                carece de texto.
            ConfigurationError: Falta la clave de OpenAI.
            RetrievalError: El índice no existe o no se puede consultar.
        """
        for event in self._run_turn(question, conversation, stream_llm):
            yield TextDelta(event) if isinstance(event, str) else event

    def _run_turn(
        self,
        question: str,
        conversation: Conversation,
        call_model: _ModelCall,
    ) -> Iterator[str | ToolsRequested | ChatAnswer]:
        """Gestiona un turno mediante ``call_model``.

        Emite el texto que produce ``call_model``, un evento ``ToolsRequested``
        por cada ronda de herramientas y, al final, un evento ``ChatAnswer``.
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
        # Se utiliza la misma fecha para las instrucciones y la validación de
        # las llamadas, incluso si el turno se prolonga hasta el día siguiente.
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
        """Genera la respuesta y ejecuta las herramientas solicitadas.

        Tras ``tool_max_rounds`` rondas, se solicita una respuesta al modelo
        sin ofrecerle herramientas. Si el servicio meteorológico no responde,
        se omiten las consultas posteriores al servicio durante ese turno.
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
                # Cada llamada requiere una respuesta para que la API acepte la
                # solicitud siguiente.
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
        """Reformula la pregunta a partir del historial antes de la búsqueda.

        Se busca la pregunta original si no hay historial o si la reformulación
        falla, queda vacía o se interrumpe.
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
    """Adapta ``invoke_llm`` a ``stream_llm`` sin transmitir texto."""
    yield from ()
    return invoke_llm(llm, messages)


def _unquote(text: str) -> str:
    """Elimina las comillas que encierran el texto completo."""
    for opening, closing in _QUOTES:
        if len(text) > 1 and text[0] == opening and text[-1] == closing:
            return text[1:-1].strip()
    return text
