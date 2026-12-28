"""Arranca la interfaz con ``python -m rag_tenerife.ui``.

Los argumentos de la línea de órdenes se pasan a ``streamlit run``.
"""

import sys
from pathlib import Path

from streamlit.web import cli as streamlit_cli

APP_PATH = Path(__file__).with_name("app.py")
# Solo accesible desde este equipo: la aplicación gasta la clave del usuario.
DEFAULT_OPTIONS = (
    "--server.address=127.0.0.1",
    "--browser.gatherUsageStats=false",
    # Un error inesperado no muestra la traza ni su mensaje en la página.
    "--client.showErrorDetails=none",
    # Sin la barra de estado no se ofrece «Stop», que detiene el guion a media
    # respuesta y deja los controles desactivados. Oculta también el menú de
    # Streamlit.
    "--ui.hideTopBar=true",
)


def main() -> None:
    """Ejecuta ``streamlit run`` sobre la aplicación y sale con su código."""
    streamlit_cli.main(
        args=["run", str(APP_PATH), *DEFAULT_OPTIONS, *sys.argv[1:]],
        prog_name="streamlit",
    )


if __name__ == "__main__":
    main()
