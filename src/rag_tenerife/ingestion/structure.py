"""Compara las zonas y lugares detectados con los que debe tener la guía."""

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
        path: Fichero YAML con una lista bajo ``zones``, en la que cada
            entrada tiene un ``name`` y una lista de ``places``.

    Devuelve:
        Zonas en orden, o ``None`` si el fichero no existe.

    Lanza:
        ConfigurationError: El fichero no se puede leer o tiene otra forma.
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
    """Exige que las zonas y lugares encontrados sean justo los esperados.

    Argumentos:
        found: Zonas y lugares reconocidos en el PDF.
        expected: Zonas y lugares enumerados en el fichero de estructura.
        path: Fichero de estructura, citado en el mensaje de error.

    Lanza:
        IngestionError: Falta algo, sobra algo o el orden no coincide.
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
    """Indica si una entrada del fichero describe una zona."""
    if not isinstance(entry, dict):
        return False
    places = entry.get("places")
    return (
        isinstance(entry.get("name"), str)
        and isinstance(places, list)
        and all(isinstance(place, str) for place in places)
    )


def _describe(outline: Outline) -> list[str]:
    """Nombra en orden todas las zonas y lugares de un esquema."""
    names = []
    for zone, places in outline:
        names.append(f"zona «{zone}»")
        names += [f"lugar «{place}» (zona «{zone}»)" for place in places]
    return names
