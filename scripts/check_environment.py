"""Comprueba ``.venv``, los recursos y la configuración sin usar la red.

Nunca muestra valores de ``.env``: de los errores de configuración solo se
informa el campo y el mensaje.
"""

import importlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def check_python(expected: str) -> list[str]:
    """Compara la versión mayor.menor de Python con la esperada."""
    if sys.version_info[:2] == tuple(map(int, expected.split(".")[:2])):
        return []
    return [
        f"Python {platform.python_version()} en lugar de {expected}; "
        "usa el intérprete de .venv."
    ]


def check_imports(names: list[str]) -> list[str]:
    """Importa cada módulo y describe los que fallan."""
    errors = []
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as error:
            errors.append(
                f"no se puede importar {name} "
                f"({type(error).__name__}: {error})"
            )
    return errors


def check_resources(resources: list[str]) -> list[str]:
    """Indica los ficheros del proyecto que faltan."""
    return [
        f"falta el fichero {resource}"
        for resource in resources
        if not (ROOT / resource).is_file()
    ]


def load_settings() -> tuple[Any, list[str]]:
    """Carga la configuración o describe sus errores sin mostrar valores."""
    try:
        from pydantic import ValidationError

        from rag_tenerife.core.config import get_settings

        try:
            return get_settings(), []
        except ValidationError as error:
            # El texto completo del error incluye los valores de entrada.
            return None, [
                "configuración no válida en "
                f"{'.'.join(map(str, item['loc'])).upper()}: {item['msg']}"
                for item in error.errors(include_input=False)
            ]
    except Exception as error:
        return None, [
            f"no se puede cargar la configuración ({type(error).__name__})."
        ]


def settings_warnings(settings: Any) -> list[str]:
    """Señala lo que falta para usar el asistente, sin ser un error."""
    warnings = []
    if settings.openai_api_key is None:
        warnings.append(
            "falta OPENAI_API_KEY; defínela en .env o en el entorno."
        )
    # Con un servidor (QDRANT_URL) no hay índice local que comprobar.
    local = settings.qdrant_url is None
    if local and not (settings.qdrant_dir / "index.json").is_file():
        warnings.append(
            "falta el índice local; créalo con «.\\setup.ps1 index»."
        )
    return warnings


def main() -> int:
    """Lista errores y avisos y devuelve 1 si hay algún error."""
    text = (ROOT / "environment.json").read_text(encoding="utf-8")
    config = json.loads(text)
    errors = [
        *check_python(config["python"]),
        *check_imports(config["imports"]),
        *check_resources(config["resources"]),
    ]
    settings, settings_errors = load_settings()
    errors += settings_errors
    for message in errors:
        print(f"Error: {message}")
    if settings is not None:
        for message in settings_warnings(settings):
            print(f"Aviso: {message}")
    if errors:
        return 1
    print(f"Entorno correcto: Python {platform.python_version()}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
