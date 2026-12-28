"""Aplicación de chat con acceso local.

Los comandos ``rag-tenerife`` y ``python -m rag_tenerife.ui`` inician la
aplicación y limitan el acceso al equipo local.
"""

from pathlib import Path

import streamlit as st

from rag_tenerife.core.config import get_settings
from rag_tenerife.core.logging_setup import setup_logging
from rag_tenerife.ui.chat import init_state, render_chat
from rag_tenerife.ui.settings import render_sidebar

TITLE = "Asistente turístico de Tenerife"
PAGE_ICON = ":material/forum:"


@st.cache_resource(show_spinner=False)
def _configure_logging(level: str, logs_dir: Path) -> None:
    """Configura el registro una sola vez por proceso."""
    setup_logging(level, logs_dir)


def main() -> None:
    """Muestra el panel lateral y la conversación."""
    st.set_page_config(page_title=TITLE, page_icon=PAGE_ICON)
    settings = get_settings()
    _configure_logging(settings.log_level, settings.logs_dir)
    init_state()
    session_settings = render_sidebar(settings)
    st.title(TITLE)
    render_chat(session_settings)


if __name__ == "__main__":
    main()
