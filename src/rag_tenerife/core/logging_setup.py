"""Configuración del registro de eventos en consola y en fichero."""

import logging
from pathlib import Path

LOG_FILE_NAME = "rag_tenerife.log"
LOG_FORMAT = "%(asctime)s %(levelname)s [%(name)s] %(message)s"

# Marca los manejadores añadidos aquí, para no tocar los demás.
_HANDLER_MARK = "_rag_tenerife_handler"


def setup_logging(level: str | int, logs_dir: str | Path) -> None:
    """Envía el registrador raíz a la consola y a un fichero.

    Una nueva llamada sustituye los manejadores añadidos por la anterior, así
    que los registros nunca se duplican.

    Argumentos:
        level: Nombre del nivel de registro (en mayúsculas) o su número.
        logs_dir: Carpeta del fichero de registro; se crea si no existe.
    """
    root = logging.getLogger()
    root.setLevel(level)

    logs_path = Path(logs_dir)
    logs_path.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [
        logging.StreamHandler(),
        logging.FileHandler(logs_path / LOG_FILE_NAME, encoding="utf-8"),
    ]

    for handler in list(root.handlers):
        if getattr(handler, _HANDLER_MARK, False):
            root.removeHandler(handler)
            handler.close()

    formatter = logging.Formatter(LOG_FORMAT)
    for handler in handlers:
        handler.setFormatter(formatter)
        setattr(handler, _HANDLER_MARK, True)
        root.addHandler(handler)
