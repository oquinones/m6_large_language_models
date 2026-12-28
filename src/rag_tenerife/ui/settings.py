"""Panel lateral: conversaciones de la sesión y ajustes del modelo."""

import re
import string

import streamlit as st

from rag_tenerife.core.config import Settings
from rag_tenerife.ui.chat import (
    is_answering,
    open_chat,
    session_chats,
    start_new_chat,
)

# Modelos disponibles además del modelo configurado.
_MODELS = ("gpt-4.1-mini", "gpt-4.1", "gpt-4.1-nano", "gpt-4o-mini")
# Longitud máxima del título de la conversación, incluidos los puntos
# suspensivos.
_TITLE_MAX_CHARS = 40
_PUNCTUATION = re.compile(f"[{re.escape(string.punctuation)}]")


def render_sidebar(settings: Settings) -> Settings:
    """Muestra el panel lateral y devuelve la configuración de la sesión.

    Los controles permanecen desactivados mientras se genera la respuesta.

    Argumentos:
        settings: Configuración inicial de la aplicación. Se conserva sin
            cambios.

    Devuelve:
        Una copia de la configuración con los ajustes seleccionados en la
            sesión.
    """
    busy = is_answering()
    with st.sidebar:
        st.button(
            "Nuevo chat",
            key="new_conversation",
            icon=":material/edit_square:",
            width="stretch",
            disabled=busy,
            on_click=start_new_chat,
        )
        _render_saved_chats(busy)

        st.subheader("Ajustes del modelo")
        model = _render_model_selector(settings.llm_model, busy)
        temperature = st.slider(
            "Temperatura",
            min_value=0.0,
            max_value=2.0,
            value=settings.llm_temperature,
            step=0.01,
            key="temperature",
            disabled=busy,
            help="Cuanto más alta, más variadas son las respuestas.",
        )
        top_p = st.slider(
            "Top P",
            min_value=0.0,
            max_value=1.0,
            value=settings.llm_top_p,
            step=0.01,
            key="top_p",
            disabled=busy,
            help="Limita la elección a las palabras más probables.",
        )
        max_tokens = st.number_input(
            "Máximo de tokens de la respuesta",
            min_value=1,
            value=settings.llm_max_tokens,
            step=50,
            key="max_tokens",
            disabled=busy,
        )

    return settings.model_copy(
        update={
            "llm_model": model,
            "llm_temperature": temperature,
            "llm_top_p": top_p,
            "llm_max_tokens": max_tokens,
        }
    )


def _render_saved_chats(busy: bool) -> None:
    """Muestra un botón por cada conversación anterior."""
    st.caption("Conversaciones")
    chats = session_chats().saved
    if not chats:
        st.caption("Aún no hay conversaciones anteriores.")
    for chat in chats:
        st.button(
            _chat_title(chat.turns[0].question),
            key=f"chat_{chat.id}",
            width="stretch",
            wrap=False,
            disabled=busy,
            on_click=open_chat,
            args=(chat.id,),
        )


def _chat_title(question: str) -> str:
    """Prepara una etiqueta de una sola línea para el botón de la pregunta.

    La etiqueta se acorta y se elimina el formato. Streamlit interpreta
    Markdown y sustituye iconos, emojis, colores y signos como ``->``. Por
    ello, cada signo se protege con una secuencia de escape y se separa del
    siguiente mediante el carácter invisible U+2060. La barra inversa por sí
    sola no evita las sustituciones posteriores al procesamiento de Markdown.
    """
    line = " ".join(question.split())
    if len(line) > _TITLE_MAX_CHARS:
        line = line[: _TITLE_MAX_CHARS - 1].rstrip() + "…"
    return _PUNCTUATION.sub(lambda sign: f"\\{sign[0]}\u2060", line)


def _render_model_selector(configured: str, busy: bool) -> str:
    """Muestra la lista de modelos y devuelve el seleccionado.

    La selección inicial corresponde al modelo configurado.
    """
    models = list(_MODELS)
    if configured not in models:
        models.insert(0, configured)
    return st.selectbox(
        "Modelo",
        models,
        index=models.index(configured),
        key="llm_model",
        disabled=busy,
        # La selección se limita a la lista de modelos disponibles.
        filter_mode=None,
        help=(
            "El coste de cada respuesta depende del modelo. La evaluación "
            "del informe se hizo con `gpt-4.1-mini`."
        ),
    )
