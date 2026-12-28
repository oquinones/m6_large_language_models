"""Contrasta las zonas y los lugares detectados con la estructura prevista."""

import logging
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import yaml

from rag_tenerife.core.exceptions import ConfigurationError, IngestionError
from rag_tenerife.ingestion.models import Outline

ZONES_KEY = "zones"

logger = logging.getLogger(__name__)


def load_structure(path: Path) -> Outline | None:
    """Devuelve las zonas y los lugares que debe tener la guía.

    Argumentos:
        path: Archivo YAML con una lista en la clave ``zones``, en la que cada
            entrada tiene un ``name`` y una lista de ``places``.

    Devuelve:
        Zonas en orden de lectura o ``None`` si el archivo no existe.

    Excepciones:
        ConfigurationError: El archivo no se puede leer o su estructura es
            incorrecta.
    """
    if not path.exists():
        logger.warning(
            "No existe el fichero de estructura %s: no se comprueban las "
            "zonas ni los lugares detectados.",
            path,
        )
        return None
    try:
        content = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise ConfigurationError(
            f"No se puede leer el fichero de estructura {path}: {error}"
        ) from error

    zones = content.get(ZONES_KEY) if isinstance(content, dict) else None
    if not isinstance(zones, list) or not all(map(_is_zone_entry, zones)):
        raise ConfigurationError(
            f"El fichero de estructura {path} debe tener la clave "
            f"'{ZONES_KEY}' con una lista de zonas, cada una con 'name' "
            "(texto) y 'places' (lista de textos)."
        )
    return [(zone["name"], tuple(zone["places"])) for zone in zones]


def check_outline(found: Outline, expected: Outline, path: Path) -> None:
    """Verifica que las zonas y los lugares coincidan con los previstos.

    Argumentos:
        found: Zonas y lugares reconocidos en el PDF.
        expected: Zonas y lugares enumerados en el archivo de estructura.
        path: Archivo de estructura, citado en el mensaje de error.

    Excepciones:
        IngestionError: Hay elementos ausentes, adicionales o fuera de orden.
    """
    if found == expected:
        return
    found_names, expected_names = _describe(found), _describe(expected)
    missing = list((Counter(expected_names) - Counter(found_names)).elements())
    extra = list((Counter(found_names) - Counter(expected_names)).elements())
    message = (
        f"La estructura detectada en el PDF no coincide con {path}. "
        f"Falta: {', '.join(missing) or 'nada'}. "
        f"Sobra: {', '.join(extra) or 'nada'}."
    )
    if not missing and not extra:
        wanted, got = next(
            pair
            for pair in zip_longest(expected_names, found_names)
            if pair[0] != pair[1]
        )
        message += (
            f" El orden no coincide: se esperaba {wanted} y se ha "
            f"encontrado {got}."
        )
    raise IngestionError(message)


def _is_zone_entry(entry: object) -> bool:
    """Indica si una entrada del archivo describe una zona."""
    if not isinstance(entry, dict):
        return False
    places = entry.get("places")
    return (
        isinstance(entry.get("name"), str)
        and isinstance(places, list)
        and all(isinstance(place, str) for place in places)
    )


def _describe(outline: Outline) -> list[str]:
    """Enumera las zonas y los lugares en el orden del esquema."""
    names = []
    for zone, places in outline:
        names.append(f"zona «{zone}»")
        names += [f"lugar «{place}» (zona «{zone}»)" for place in places]
    return names
