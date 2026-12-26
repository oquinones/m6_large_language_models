"""Herramientas disponibles para el modelo y ejecución de sus llamadas."""

import datetime as dt
import json
import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from pydantic import ValidationError

from rag_tenerife.core.exceptions import WeatherError
from rag_tenerife.tools.weather import (
    GetWeatherArgs,
    WeatherClient,
    WeatherForecast,
)

logger = logging.getLogger(__name__)

WEATHER_TOOL_NAME = "get_weather"

_NOT_RETRIED = (
    "No se ha vuelto a consultar: el servicio del tiempo no ha respondido "
    "antes en este turno. Prueba de nuevo más tarde."
)

# Definición en el formato de herramientas de OpenAI.
GET_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": WEATHER_TOOL_NAME,
        "description": (
            "Pronóstico del tiempo de un día en una zona de Tenerife: "
            "temperaturas máxima y mínima, probabilidad de lluvia, viento y "
            "estado del cielo. Úsala solo para preguntas sobre el tiempo."
        ),
        "parameters": GetWeatherArgs.model_json_schema(),
    },
}


@dataclass(frozen=True)
class ToolFailure:
    """Motivo por el que una llamada no ha dado resultado."""

    kind: str
    message: str


@dataclass(frozen=True)
class ToolCallRecord:
    """Llamada a una herramienta y lo que ha producido.

    ``arguments`` son los que envió el modelo; es texto si no eran un JSON
    válido. Hay ``result`` o ``error``, nunca los dos.
    """

    name: str
    arguments: Mapping[str, Any] | str
    result: WeatherForecast | None = None
    error: ToolFailure | None = None

    def to_content(self) -> str:
        """JSON que recibe el modelo como respuesta a su llamada."""
        if self.result is None:
            error = self.error
            data = {"error": {"type": error.kind, "message": error.message}}
        else:
            data = {
                "source": "Open-Meteo",
                **asdict(self.result),
                # Junto a los datos el modelo la sigue mejor que en el
                # mensaje de sistema.
                "note": (
                    "No sale de la guía: escríbelo sin [n] e indica el lugar "
                    "de «location»."
                ),
            }
        return json.dumps(data, ensure_ascii=False, default=str)


def run_tool_call(
    name: str,
    arguments: Mapping[str, Any] | str,
    weather: WeatherClient,
    *,
    today: dt.date | None = None,
    outage: ToolFailure | None = None,
) -> ToolCallRecord:
    """Ejecuta una llamada del modelo; los fallos van en el resultado.

    Argumentos:
        name: Herramienta pedida.
        arguments: Argumentos ya interpretados, o el texto recibido si no se
            pudo interpretar como JSON.
        weather: Cliente del pronóstico.
        today: Fecha con la que validar el rango; por defecto la actual.
        outage: Fallo del servicio ya visto; una llamada válida y con fecha
            admitida devuelve su tipo sin consultar la API.

    Nunca lanza excepciones por un fallo de la herramienta.
    """
    if name != WEATHER_TOOL_NAME:
        return _failed(
            name,
            arguments,
            "unknown_tool",
            f"No existe la herramienta {name!r}; solo está "
            f"{WEATHER_TOOL_NAME}.",
        )
    try:
        # Un texto es un JSON que no se pudo leer: tampoco valida.
        args = GetWeatherArgs.model_validate(arguments)
    except ValidationError:
        return _failed(
            name,
            arguments,
            "invalid_arguments",
            "Argumentos no válidos: hace falta date (AAAA-MM-DD) y, si se "
            "quiere, area (santa_cruz, norte, sur o teide).",
        )
    dated = {} if today is None else {"today": today}
    try:
        if outage is not None:
            # Una fecha sin pronóstico lo sigue siendo aunque no responda.
            weather.check_range(args.date, args.area, **dated)
            return _failed(name, arguments, outage.kind, _NOT_RETRIED)
        forecast = weather.get_weather(args.date, args.area, **dated)
    except WeatherError as error:
        # El cliente ya lo ha registrado.
        return ToolCallRecord(
            name, arguments, error=ToolFailure(error.kind, str(error))
        )
    except Exception:
        logger.exception("Fallo inesperado al consultar el tiempo.")
        return ToolCallRecord(
            name,
            arguments,
            error=ToolFailure(
                "internal", "No se ha podido consultar el tiempo."
            ),
        )
    return ToolCallRecord(name, arguments, result=forecast)


def _failed(
    name: str,
    arguments: Mapping[str, Any] | str,
    kind: str,
    message: str,
) -> ToolCallRecord:
    """Registra y describe una llamada que no llega a ejecutarse."""
    logger.warning(
        "Llamada rechazada: herramienta=%r argumentos=%r error=%s",
        name,
        arguments,
        kind,
    )
    return ToolCallRecord(name, arguments, error=ToolFailure(kind, message))
