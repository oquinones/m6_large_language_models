"""Interfaz de chat con sugerencias, historial, respuestas y fuentes.

Muestra la respuesta a medida que se genera y conserva tanto la conversación
activa como las anteriores durante la sesión.
"""

import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from uuid import uuid4

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from rag_tenerife.chat import (
    ChatAnswer,
    ChatService,
    Conversation,
    Source,
    TextDelta,
    ToolsRequested,
)
from rag_tenerife.chat.formatting import describe_call, describe_source
from rag_tenerife.core.config import Settings
from rag_tenerife.core.exceptions import RagTenerifeError
from rag_tenerife.tools import ToolCallRecord

logger = logging.getLogger(__name__)

_SEARCHING = "Buscando en la guía…"
_CHECKING_WEATHER = "Consultando el tiempo…"
_UNEXPECTED_ERROR = (
    "Ha ocurrido un error inesperado. Los detalles están en el fichero de "
    "registro."
)
# Signo ``$`` sin una secuencia de escape previa.
_DOLLAR = re.compile(r"(?<!\\)\$")
# Tres o más acentos graves o virgulillas, que abren un bloque de código.
_FENCE = re.compile(r"`{3,}|~{3,}")
# Clave de sesión para la conversación activa y las anteriores.
_CHATS = "chats"
# Clave de sesión para la pregunta pendiente de respuesta.
_PENDING = "pending_question"
# Clave de sesión para la sugerencia seleccionada.
_SUGGESTION = "suggestion"
# Clave de sesión para el servicio y la configuración utilizada al crearlo.
_SERVICE = "service"

# Etiqueta y pregunta asociadas a cada sugerencia.
SUGGESTIONS = {
    "¿Qué puedo ver en La Laguna?": (
        ":blue[:material/location_city:] Qué ver en La Laguna"
    ),
    "¿Cómo puedo subir al Teide y qué puedo ver allí?": (
        ":green[:material/landscape:] Subir al Teide"
    ),
    "¿Qué hay que saber para visitar el barranco de Masca?": (
        ":orange[:material/hiking:] Barranco de Masca"
    ),
    "¿Qué playas me recomiendas en Costa Adeje?": (
        ":violet[:material/beach_access:] Playas de Costa Adeje"
    ),
    "¿Qué tiempo hará mañana en el Teide?": (
        ":red[:material/partly_cloudy_day:] Tiempo en El Teide"
    ),
}


@dataclass
class Turn:
    """Pregunta mostrada al usuario y resultado del turno.

    La ausencia simultánea de ``answer`` y ``error`` indica que la respuesta se
    interrumpió.
    """

    question: str
    answer: ChatAnswer | None = None
    error: str | None = None


@dataclass
class Chat:
    """Conversación y mensajes mostrados durante la sesión.

    El campo ``id`` identifica la conversación dentro de la sesión.
    """

    id: str
    conversation: Conversation
    turns: list[Turn]


@dataclass
class Chats:
    """Conversaciones almacenadas en la sesión.

    Streamlit puede interrumpir la ejecución cada vez que se accede al estado
    de la sesión. Por eso se agrupan las conversaciones en una sola clave. Para
    cambiar de conversación, se lee la clave una vez y se modifica el objeto
    obtenido sin volver a consultar el estado.
    """

    current: Chat
    # Conversaciones anteriores, de la más reciente a la más antigua.
    saved: list[Chat]


def init_state() -> None:
    """Crea las conversaciones de una sesión nueva."""
    st.session_state.setdefault(_CHATS, Chats(_empty_chat(), []))


def session_chats() -> Chats:
    """Devuelve las conversaciones que ``init_state`` creó para la sesión."""
    return st.session_state[_CHATS]


def start_new_chat() -> None:
    """Guarda la conversación activa e inicia una nueva.

    Se invoca desde ``on_click``. Si la conversación actual está vacía, se
    conserva sin cambios.
    """
    # Se ignoran los clics que llegan antes de que el botón aparezca
    # desactivado para evitar que la pregunta pendiente se responda en otra
    # conversación.
    if is_answering():
        return
    chats = session_chats()
    if chats.current.turns:
        # Una sola instrucción sin accesos a la sesión evita los cambios
        # parciales.
        chats.current, chats.saved = (
            _empty_chat(),
            [chats.current, *chats.saved],
        )


def open_chat(chat_id: str) -> None:
    """Reactiva una conversación anterior.

    Se invoca desde ``on_click``. Solo se conserva la conversación que estaba
    activa si contiene algún turno.
    """
    if is_answering():
        return
    chats = session_chats()
    for chat in chats.saved:
        if chat.id == chat_id:
            others = [other for other in chats.saved if other is not chat]
            if chats.current.turns:
                others.insert(0, chats.current)
            chats.current, chats.saved = chat, others
            return


def _empty_chat() -> Chat:
    """Conversación sin turnos."""
    return Chat(uuid4().hex, Conversation(), [])


def queue_question(question: str) -> None:
    """Registra una pregunta pendiente e ignora las entradas en blanco.

    Streamlit ejecuta ``on_change`` y ``on_submit`` antes de mostrar la página.
    Ambos pueden invocar esta función.
    """
    if question.strip():
        st.session_state[_PENDING] = question


def is_answering() -> bool:
    """Indica si hay una pregunta pendiente en la ejecución actual.

    Los controles permanecen desactivados durante la generación de la respuesta
    para evitar interrupciones.
    """
    return bool(st.session_state.get(_PENDING))


def render_chat(settings: Settings) -> None:
    """Muestra el chat y atiende la consulta pendiente.

    Si la conversación está vacía, se muestran sugerencias. Tras responder, se
    vuelve a ejecutar la página para habilitar los controles.

    Argumentos:
        settings: Configuración de la sesión.
    """
    if settings.openai_api_key is None:
        st.warning(
            "Falta la clave de OpenAI. Define OPENAI_API_KEY en el fichero "
            ".env o en el entorno y reinicia la aplicación."
        )
    # El control se desactiva durante la generación de la respuesta para evitar
    # interrupciones.
    st.chat_input(
        "Pregunta sobre Tenerife",
        key="question",
        disabled=is_answering(),
        submit_mode="disable",
        on_submit=_queue_typed,
    )
    # El bloque conserva su posición y se elimina por completo al quedar vacío.
    # Así se evita que queden elementos visibles mientras se genera la
    # respuesta.
    welcome = st.empty()
    chat = session_chats().current
    if not chat.turns and not is_answering():
        with welcome.container():
            _render_suggestions()
    for turn in chat.turns:
        _render_question(turn.question)
        with st.chat_message("assistant"):
            _render_reply(turn, settings)
    if question := st.session_state.get(_PENDING):
        _answer(question, chat, settings)
        st.rerun()


def _queue_typed() -> None:
    """Registra como pendiente la pregunta del campo de entrada."""
    queue_question(st.session_state["question"])


def _render_suggestions() -> None:
    """Muestra la bienvenida y las sugerencias al iniciar una conversación."""
    st.header("¿Qué quieres saber de Tenerife?", anchor=False)
    st.caption("Elige una sugerencia o escribe tu pregunta abajo.")
    st.pills(
        "Sugerencias",
        options=list(SUGGESTIONS),
        format_func=SUGGESTIONS.__getitem__,
        key=_SUGGESTION,
        label_visibility="collapsed",
        on_change=_queue_suggested,
    )


def _queue_suggested() -> None:
    """Registra como pendiente la pregunta de la sugerencia seleccionada.

    Las sugerencias solo se muestran en conversaciones vacías. Si el usuario
    interactúa con la página antes de que se actualice, el navegador puede
    reenviar la selección. Se ignoran esos envíos si ya hay turnos o una
    pregunta en curso.
    """
    # Se borra la selección para permitir que el usuario vuelva a enviar la
    # misma sugerencia.
    question = st.session_state.pop(_SUGGESTION, None)
    if question and not is_answering() and not session_chats().current.turns:
        queue_question(question)


def _answer(question: str, chat: Chat, settings: Settings) -> None:
    """Responde a una pregunta nueva y añade el turno a ``chat``.

    Durante la transmisión se muestra el texto a medida que llega. La respuesta
    definitiva o el mensaje de error aparece al volver a ejecutar la página.
    """
    turn = Turn(question)
    # Se añade la pregunta antes de responder para que siga visible si se
    # interrumpe la ejecución.
    chat.turns.append(turn)
    # La pregunta pendiente se borra después de añadirla al historial y antes
    # de responder. Una interrupción entre ambos pasos podría duplicarla, pero
    # se evita perderla o responderla dos veces.
    st.session_state.pop(_PENDING, None)
    _render_question(question)
    with st.chat_message("assistant"):
        placeholder = st.empty()
        try:
            events = _session_service(settings).ask_stream(
                question, chat.conversation
            )
            _show_stream(turn, events, placeholder)
        except RagTenerifeError as error:
            logger.error("No se ha podido responder. %s", error)
            turn.error = str(error)
        except Exception:
            logger.exception("Fallo inesperado al responder.")
            turn.error = _UNEXPECTED_ERROR


def _session_service(settings: Settings) -> ChatService:
    """Devuelve el servicio y lo vuelve a crear si cambian los ajustes."""
    key = (
        settings.llm_model,
        settings.llm_temperature,
        settings.llm_top_p,
        settings.llm_max_tokens,
    )
    cached = st.session_state.get(_SERVICE)
    if cached is None or cached[0] != key:
        # Se guardan el servicio y su configuración en una sola asignación para
        # evitar incoherencias si se interrumpe la ejecución.
        cached = (key, ChatService(settings))
        st.session_state[_SERVICE] = cached
    return cached[1]


def _show_stream(
    turn: Turn,
    events: Iterator[TextDelta | ToolsRequested | ChatAnswer],
    placeholder: DeltaGenerator,
) -> None:
    """Muestra el texto recibido y guarda la respuesta en ``turn``."""
    text = ""
    waiting = _SEARCHING
    while turn.answer is None:
        if text:
            event = _next_event(turn, events)
        else:
            with placeholder.container(), st.spinner(waiting):
                event = _next_event(turn, events)
        if isinstance(event, TextDelta):
            text += event.text
            placeholder.markdown(_escape(text))
        elif isinstance(event, ToolsRequested):
            text = ""
            waiting = _CHECKING_WEATHER


def _next_event(
    turn: Turn,
    events: Iterator[TextDelta | ToolsRequested | ChatAnswer],
) -> TextDelta | ToolsRequested | ChatAnswer:
    """Obtiene el siguiente evento y guarda la respuesta en cuanto llega.

    Streamlit puede interrumpir la ejecución al actualizar la interfaz. Para
    entonces, el turno ya debe figurar en la conversación.
    """
    event = next(events)
    if isinstance(event, ChatAnswer):
        turn.answer = event
    return event


def _render_question(question: str) -> None:
    """Muestra el mensaje del usuario."""
    with st.chat_message("user"):
        st.markdown(_escape(question))


def _render_reply(turn: Turn, settings: Settings) -> None:
    """Muestra la respuesta con sus avisos, pronósticos y fuentes."""
    if turn.error is not None:
        st.error(_escape(turn.error))
        return
    answer = turn.answer
    if answer is None:
        st.warning("La respuesta se ha interrumpido antes de terminar.")
        return
    st.markdown(_escape(answer.answer))
    if answer.truncated:
        st.warning(
            "La respuesta se ha cortado por el máximo de tokens. Puedes "
            "subirlo en los ajustes del panel lateral."
        )
    if answer.tool_calls:
        _render_tool_calls(answer.tool_calls)
    if answer.sources:
        _render_sources(answer.sources, settings)


def _render_tool_calls(calls: tuple[ToolCallRecord, ...]) -> None:
    """Muestra el pronóstico o el motivo del error de cada consulta."""
    # La ausencia de resultados puede indicar que no se llegó a consultar la
    # API.
    obtained = any(call.result for call in calls)
    st.markdown(
        "**Se ha consultado el tiempo:**"
        if obtained
        else "**No se ha obtenido ningún pronóstico:**"
    )
    st.markdown(
        "\n".join(f"- {_escape(describe_call(call))}" for call in calls)
    )
    if obtained:
        st.caption(
            "Fuente del pronóstico: Open-Meteo (https://open-meteo.com)"
        )


def _render_sources(sources: tuple[Source, ...], settings: Settings) -> None:
    """Muestra las fuentes citadas y sus imágenes en un panel desplegable."""
    with st.expander(f"Fuentes ({len(sources)})"):
        for source in sources:
            st.markdown(_escape(describe_source(source)))
            for image in source.images:
                path = settings.processed_dir / image.path
                if path.is_file():
                    try:
                        st.image(
                            str(path),
                            caption=f"Página {image.page}",
                            width=320,
                        )
                        continue
                    # Las excepciones de control de Streamlit no heredan de
                    # ``Exception``.
                    except Exception:
                        logger.warning(
                            "No se ha podido mostrar la imagen %s.",
                            path,
                            exc_info=True,
                        )
                st.caption(f"Imagen de la página {image.page} no disponible.")


def _escape(text: str) -> str:
    """Protege el texto que Streamlit podría interpretar como formato.

    Se protegen los signos ``$`` para evitar que se interpreten como fórmulas.
    También se desactivan las imágenes de Markdown en línea (``![a](url)``) o
    por referencia (``![a][b]``) para evitar que el navegador solicite sus URL.

    Los delimitadores de bloques de código de tres o más acentos graves o
    virgulillas se neutralizan en cualquier posición. Así se evita que
    Streamlit genere diagramas ``mermaid`` que puedan solicitar imágenes. El
    código se muestra como texto normal.
    """
    text = _FENCE.sub(lambda fence: "\\" + "\\".join(fence[0]), text)
    return _DOLLAR.sub(r"\\$", text).replace("![", "!\\[")
