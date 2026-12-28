"""Configuración del registro de eventos en la consola y en un archivo."""

import logging
from pathlib import Path

LOG_FILE_NAME = "rag_tenerife.log"
LOG_FORMAT = "%(asctime)s %(levelname)s [%(name)s] %(message)s"

# Se identifican los manejadores añadidos aquí para conservar intactos los
# demás.
_HANDLER_MARK = "_rag_tenerife_handler"
# En el nivel DEBUG, estos componentes registran las solicitudes a OpenAI,
# incluidos los encabezados y el contenido.
_HTTP_LOGGERS = ("httpcore", "httpcore2", "httpx", "openai")


def setup_logging(level: str | int, logs_dir: str | Path) -> None:
    """Configura el registro principal en la consola y en un archivo.

    Cada llamada sustituye los manejadores que añadió la anterior para evitar
    que se dupliquen las entradas.

    Argumentos:
        level: Nombre del nivel de registro en mayúsculas o su valor numérico.
        logs_dir: Directorio del archivo de registro. Se crea si no existe.
    """
    root = logging.getLogger()
    root.setLevel(level)
    quiet = logging.WARNING if root.level <= logging.DEBUG else logging.NOTSET
    for name in _HTTP_LOGGERS:
        logging.getLogger(name).setLevel(quiet)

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
