"""Inicia la interfaz con ``python -m rag_tenerife.ui``.

Los argumentos de la línea de comandos se pasan a ``streamlit run``.
"""

import sys
from pathlib import Path

from streamlit.web import cli as streamlit_cli

APP_PATH = Path(__file__).with_name("app.py")
# El acceso se limita a este equipo porque la aplicación utiliza la clave de
# API del usuario.
DEFAULT_OPTIONS = (
    "--server.address=127.0.0.1",
    "--browser.gatherUsageStats=false",
    # Si se produce un error inesperado, la página oculta el mensaje y la
    # traza.
    "--client.showErrorDetails=none",
    # Al ocultar la barra de estado también se ocultan el menú de Streamlit y
    # el botón «Stop». Este botón puede interrumpir la respuesta y dejar los
    # controles desactivados.
    "--ui.hideTopBar=true",
)


def main() -> None:
    """Ejecuta ``streamlit run`` y devuelve su código de salida."""
    streamlit_cli.main(
        args=["run", str(APP_PATH), *DEFAULT_OPTIONS, *sys.argv[1:]],
        prog_name="streamlit",
    )


if __name__ == "__main__":
    main()
