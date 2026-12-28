"""Vista de chat: sugerencias, historial, respuesta en streaming y fuentes.

También guarda las conversaciones de la sesión: la actual y las apartadas.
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
# Un ``$`` que no esté ya escapado.
_DOLLAR = re.compile(r"(?<!\\)\$")
# Tres o más acentos graves o virgulillas, que abren un bloque de código.
_FENCE = re.compile(r"`{3,}|~{3,}")
# Clave de la sesión con la conversación actual y las apartadas.
_CHATS = "chats"
# Clave de la sesión con la pregunta que aún no se ha empezado a responder.
_PENDING = "pending_question"
# Clave de la sesión con la sugerencia pulsada.
_SUGGESTION = "suggestion"
# Clave de la sesión con el servicio y los ajustes con los que se creó.
_SERVICE = "service"

# Pregunta que envía cada sugerencia y su etiqueta.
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
    """Pregunta mostrada y lo que se obtuvo para ella.

    Sin ``answer`` ni ``error``, la respuesta se interrumpió.
    """

    question: str
    answer: ChatAnswer | None = None
    error: str | None = None


@dataclass
class Chat:
    """Conversación de la sesión, con los mensajes que se mostraron en ella.

    ``id`` la distingue de las demás mientras dura la sesión.
    """

    id: str
    conversation: Conversation
    turns: list[Turn]


@dataclass
class Chats:
    """Conversaciones de la sesión.

    Van juntas en una sola clave: Streamlit puede interrumpir el guion en cada
    acceso a la sesión, así que para cambiar de conversación se lee una vez y
    se modifica sin volver a acceder.
    """

    current: Chat
    # Las demás, de la apartada más reciente a la más antigua.
    saved: list[Chat]


def init_state() -> None:
    """Crea las conversaciones de una sesión nueva."""
    st.session_state.setdefault(_CHATS, Chats(_empty_chat(), []))


def session_chats() -> Chats:
    """Conversaciones de la sesión, creadas antes por ``init_state``."""
    return st.session_state[_CHATS]


def start_new_chat() -> None:
    """Aparta la conversación actual y empieza una vacía.

    Se llama desde ``on_click``. Sin turnos no hace nada.
    """
    # Un clic que llegue antes de que el botón se vea desactivado no cambia de
    # conversación: la pregunta pendiente se respondería en otra.
    if is_answering():
        return
    chats = session_chats()
    if chats.current.turns:
        # Una sola instrucción y sin accesos a la sesión: cambia todo o nada.
        chats.current, chats.saved = (
            _empty_chat(),
            [chats.current, *chats.saved],
        )


def open_chat(chat_id: str) -> None:
    """Hace actual una conversación apartada y aparta la que lo era.

    Se llama desde ``on_click``. La que era actual solo se aparta si tiene
    turnos.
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
    """Deja una pregunta pendiente de respuesta; en blanco, la ignora.

    Se llama desde ``on_change`` y ``on_submit``, que Streamlit ejecuta antes
    de dibujar la página.
    """
    if question.strip():
        st.session_state[_PENDING] = question


def is_answering() -> bool:
    """Indica si en esta ejecución se va a responder una pregunta.

    Mientras sea así, los controles se dibujan desactivados: usarlos
    interrumpiría la respuesta.
    """
    return bool(st.session_state.get(_PENDING))


def render_chat(settings: Settings) -> None:
    """Dibuja los mensajes y el campo de entrada, y responde a lo pendiente.

    Con la conversación vacía muestra las sugerencias. Tras responder vuelve a
    ejecutar la página, para activar los controles.

    Argumentos:
        settings: Ajustes de la sesión.
    """
    if settings.openai_api_key is None:
        st.warning(
            "Falta la clave de OpenAI. Define OPENAI_API_KEY en el fichero "
            ".env o en el entorno y reinicia la aplicación."
        )
    # Desactivado mientras responde, para no interrumpir la respuesta.
    st.chat_input(
        "Pregunta sobre Tenerife",
        key="question",
        disabled=is_answering(),
        submit_mode="disable",
        on_submit=_queue_typed,
    )
    # Ocupa siempre el mismo sitio: al quedar vacío se borra todo el bloque y
    # no quedan restos a la vista mientras se responde.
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
    """Deja pendiente la pregunta escrita en el campo de entrada."""
    queue_question(st.session_state["question"])


def _render_suggestions() -> None:
    """Invitación a preguntar y sugerencias de una conversación vacía."""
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
    """Deja pendiente la pregunta de la sugerencia pulsada.

    Las sugerencias son de una conversación vacía. Si hay otra interacción
    antes de que el navegador reciba la página nueva, reenvía la sugerencia ya
    pulsada: con turnos o con una pregunta en curso no se vuelve a enviar.
    """
    # Se desmarca para que pulsarla otra vez vuelva a enviarla.
    question = st.session_state.pop(_SUGGESTION, None)
    if question and not is_answering() and not session_chats().current.turns:
        queue_question(question)


def _answer(question: str, chat: Chat, settings: Settings) -> None:
    """Responde a una pregunta nueva y la añade a ``chat``.

    Solo dibuja el texto según llega; la respuesta definitiva, o el error,
    aparece al volver a ejecutar la página.
    """
    turn = Turn(question)
    # Antes de responder: si se interrumpe, la pregunta sigue a la vista.
    chat.turns.append(turn)
    # Después de añadirla: una interrupción entre ambos pasos la repite, no la
    # pierde; y antes de responder, para que no se responda dos veces.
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
    """Servicio de la sesión; se crea de nuevo si cambian los ajustes."""
    key = (
        settings.llm_model,
        settings.llm_temperature,
        settings.llm_top_p,
        settings.llm_max_tokens,
    )
    cached = st.session_state.get(_SERVICE)
    if cached is None or cached[0] != key:
        # En una sola asignación: una interrupción no puede dejar el servicio
        # de unos ajustes guardado como el de otros.
        cached = (key, ChatService(settings))
        st.session_state[_SERVICE] = cached
    return cached[1]


def _show_stream(
    turn: Turn,
    events: Iterator[TextDelta | ToolsRequested | ChatAnswer],
    placeholder: DeltaGenerator,
) -> None:
    """Escribe el texto según llega y guarda la respuesta en ``turn``."""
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
    """Siguiente evento; la respuesta se guarda nada más llegar.

    Streamlit puede interrumpir el guion en la siguiente orden de dibujo, y
    para entonces el turno ya está en la conversación.
    """
    event = next(events)
    if isinstance(event, ChatAnswer):
        turn.answer = event
    return event


def _render_question(question: str) -> None:
    """Mensaje del usuario."""
    with st.chat_message("user"):
        st.markdown(_escape(question))


def _render_reply(turn: Turn, settings: Settings) -> None:
    """Respuesta de un turno, con sus avisos, pronósticos y fuentes."""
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
    """Pronóstico o motivo del fallo de cada consulta del tiempo."""
    # Sin resultados puede que no se llegara a llamar a la API.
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
    """Desplegable con las fuentes citadas y sus imágenes."""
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
    """Deja como texto lo que Streamlit no debe interpretar.

    - Los ``$``, que tomaría por fórmulas.
    - Las imágenes de Markdown, en línea (``![a](url)``) o por referencia
      (``![a][b]``): el navegador pediría su URL.
    - Las vallas de código (tres o más acentos graves o virgulillas), estén
      donde estén: Streamlit dibuja los bloques ``mermaid`` como diagramas,
      que pueden pedir imágenes. El código se ve como texto normal.
    """
    text = _FENCE.sub(lambda fence: "\\" + "\\".join(fence[0]), text)
    return _DOLLAR.sub(r"\\$", text).replace("![", "!\\[")
