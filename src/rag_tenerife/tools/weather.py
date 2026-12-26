"""Pronóstico del tiempo en Tenerife con la API de Open-Meteo."""

import datetime as dt
import logging
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal
from zoneinfo import ZoneInfo

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

from rag_tenerife.core.config import Settings
from rag_tenerife.core.exceptions import WeatherError

logger = logging.getLogger(__name__)

CANARY_TIMEZONE = ZoneInfo("Atlantic/Canary")

# Sin ``type``, para que el esquema JSON no use una referencia.
Area = Literal["santa_cruz", "norte", "sur", "teide"]
# Recibe nada y devuelve el instante actual, con zona horaria.
type Clock = Callable[[], dt.datetime]


@dataclass(frozen=True)
class _Location:
    """Punto para el que se pide el pronóstico de una zona."""

    name: str
    latitude: float
    longitude: float


_LOCATIONS = {
    "santa_cruz": _Location("Santa Cruz de Tenerife", 28.4636, -16.2518),
    "norte": _Location("Puerto de la Cruz", 28.4140, -16.5446),
    "sur": _Location("Los Cristianos", 28.0520, -16.7180),
    "teide": _Location(
        "base del teleférico del Teide (no la cumbre)", 28.2546, -16.6261
    ),
}

# Campo de Open-Meteo de cada dato del pronóstico.
_DAILY_FIELDS = {
    "sky": "weather_code",
    "temperature_max_c": "temperature_2m_max",
    "temperature_min_c": "temperature_2m_min",
    "rain_probability_pct": "precipitation_probability_max",
    "wind_max_kmh": "wind_speed_10m_max",
}

# Códigos meteorológicos de la OMM que usa Open-Meteo.
_SKY = {
    0: "despejado",
    1: "mayormente despejado",
    2: "parcialmente nublado",
    3: "nublado",
    45: "niebla",
    48: "niebla con escarcha",
    51: "llovizna débil",
    53: "llovizna moderada",
    55: "llovizna intensa",
    56: "llovizna helada débil",
    57: "llovizna helada intensa",
    61: "lluvia débil",
    63: "lluvia moderada",
    65: "lluvia intensa",
    66: "lluvia helada débil",
    67: "lluvia helada intensa",
    71: "nevada débil",
    73: "nevada moderada",
    75: "nevada intensa",
    77: "granos de nieve",
    80: "chubascos débiles",
    81: "chubascos moderados",
    82: "chubascos violentos",
    85: "chubascos de nieve débiles",
    86: "chubascos de nieve intensos",
    95: "tormenta",
    96: "tormenta con granizo débil",
    99: "tormenta con granizo intenso",
}


class GetWeatherArgs(BaseModel):
    """Argumentos de ``get_weather``."""

    model_config = ConfigDict(extra="forbid")

    date: dt.date = Field(description="Día del pronóstico, en AAAA-MM-DD.")
    area: Area = Field(
        default="santa_cruz",
        description=(
            "Zona de Tenerife: santa_cruz (capital y área metropolitana; "
            "úsala si no se indica otra), norte, sur o teide."
        ),
    )

    @field_validator("date", mode="before")
    @classmethod
    def _iso_date_only(cls, value: Any) -> Any:
        """Rechaza marcas de tiempo y formatos distintos de AAAA-MM-DD."""
        if isinstance(value, str) and re.fullmatch(r"\d{4}-\d\d-\d\d", value):
            return value
        if type(value) is dt.date:
            return value
        raise ValueError("la fecha debe tener el formato AAAA-MM-DD")


@dataclass(frozen=True)
class WeatherForecast:
    """Pronóstico de un día en un punto de la isla."""

    date: dt.date
    area: str
    location: str
    sky: str
    temperature_max_c: float
    temperature_min_c: float
    rain_probability_pct: float
    wind_max_kmh: float


class _TransientError(Exception):
    """Fallo de la API que merece otro intento."""


class WeatherClient:
    """Consulta el pronóstico, con reintentos y registro de cada intento."""

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.Client | None = None,
        clock: Clock | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Guarda los ajustes y las dependencias que se quieran sustituir.

        Argumentos:
            settings: URL, tiempos de espera, reintentos y días admitidos.
            http_client: Cliente HTTP; por defecto se crea al usarlo.
            clock: Instante actual con zona horaria; por defecto el real.
            sleep: Espera entre reintentos, en segundos.
        """
        self._settings = settings
        self._http_client = http_client
        self._clock = clock or (lambda: dt.datetime.now(CANARY_TIMEZONE))
        self._sleep = sleep

    def today(self) -> dt.date:
        """Fecha actual en Canarias."""
        return self._clock().astimezone(CANARY_TIMEZONE).date()

    def get_weather(
        self,
        date: dt.date,
        area: Area = "santa_cruz",
        *,
        today: dt.date | None = None,
    ) -> WeatherForecast:
        """Devuelve el pronóstico de un día en una zona.

        Solo se reintentan los fallos transitorios (tiempo de espera,
        conexión, 429 y 5xx), con una espera que se duplica cada vez. El
        rango se cuenta desde ``today``; por defecto, la fecha actual.

        Lanza:
            WeatherError: La fecha está fuera del rango admitido, la API no
                responde o su respuesta no sirve.
        """
        self.check_range(date, area, today=today)
        attempts = self._settings.weather_max_retries + 1
        for attempt in range(1, attempts + 1):
            start = time.monotonic()
            try:
                forecast = self._request(date, area)
            except _TransientError as error:
                self._log_attempt(date, area, attempt, str(error), start)
                if attempt < attempts:
                    backoff = self._settings.weather_retry_backoff_s
                    self._sleep(backoff * 2 ** (attempt - 1))
            except WeatherError as error:
                self._log_attempt(date, area, attempt, str(error), start)
                raise
            else:
                self._log_attempt(date, area, attempt, None, start)
                return forecast
        raise WeatherError(
            "unavailable",
            f"El servicio del tiempo no responde tras {attempts} intentos. "
            "Prueba de nuevo más tarde.",
        )

    def check_range(
        self, date: dt.date, area: str, *, today: dt.date | None = None
    ) -> None:
        """Rechaza, sin llamar a la API, los días sin pronóstico.

        El rango se cuenta desde ``today``; por defecto, la fecha actual.

        Lanza:
            WeatherError: La fecha está fuera del rango admitido.
        """
        today = today or self.today()
        last = today + dt.timedelta(self._settings.weather_max_forecast_days)
        if today <= date <= last:
            return
        message = (
            f"No hay pronóstico para el {date.isoformat()}: solo desde hoy "
            f"({today.isoformat()}) hasta el {last.isoformat()}."
        )
        logger.warning(
            "get_weather fecha=%s zona=%s sin llamar a la API: %s",
            date,
            area,
            message,
        )
        raise WeatherError("out_of_range", message)

    def _request(self, date: dt.date, area: Area) -> WeatherForecast:
        """Hace una petición y convierte la respuesta en un pronóstico.

        Lanza:
            _TransientError: Conviene repetir la petición.
            WeatherError: Repetirla no serviría.
        """
        if self._http_client is None:
            self._http_client = httpx.Client()
        location = _LOCATIONS[area]
        try:
            response = self._http_client.get(
                self._settings.weather_api_url,
                params={
                    "latitude": location.latitude,
                    "longitude": location.longitude,
                    "daily": ",".join(_DAILY_FIELDS.values()),
                    "timezone": CANARY_TIMEZONE.key,
                    "start_date": date.isoformat(),
                    "end_date": date.isoformat(),
                },
                timeout=self._settings.weather_timeout_s,
            )
        except httpx.TimeoutException as error:
            raise _TransientError(
                f"tiempo de espera agotado ({type(error).__name__})"
            ) from error
        except (
            httpx.NetworkError,
            httpx.RemoteProtocolError,
            httpx.ProxyError,
        ) as error:
            raise _TransientError(
                f"fallo de conexión ({type(error).__name__})"
            ) from error
        except (httpx.HTTPError, httpx.InvalidURL) as error:
            raise WeatherError(
                "request_failed",
                "No se ha podido hacer la petición al servicio del tiempo "
                f"({type(error).__name__}).",
            ) from error

        status = response.status_code
        if status == 429 or status >= 500:
            raise _TransientError(f"HTTP {status}")
        if not response.is_success:
            raise WeatherError(
                "rejected",
                f"El servicio del tiempo ha rechazado la petición "
                f"(HTTP {status}).",
            )
        return _parse_forecast(response, date, area)

    def _log_attempt(
        self,
        date: dt.date,
        area: str,
        attempt: int,
        error: str | None,
        start: float,
    ) -> None:
        """Registra un intento, con su resultado o su error y su duración."""
        logger.log(
            logging.INFO if error is None else logging.WARNING,
            "get_weather fecha=%s zona=%s intento=%d/%d %s duración=%.2fs",
            date,
            area,
            attempt,
            self._settings.weather_max_retries + 1,
            "resultado=ok" if error is None else f"error={error!r}",
            time.monotonic() - start,
        )


def _parse_forecast(
    response: httpx.Response, date: dt.date, area: Area
) -> WeatherForecast:
    """Extrae del JSON los datos del día pedido.

    Lanza:
        WeatherError: No es JSON o falta algún dato.
    """
    try:
        daily = response.json()["daily"]
        if daily["time"][0] != date.isoformat():
            raise ValueError("unexpected day")
        values = {
            name: _number(daily[field][0])
            for name, field in _DAILY_FIELDS.items()
        }
    except (
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        # Un entero que no cabe en un float.
        OverflowError,
    ) as error:
        raise WeatherError(
            "bad_response",
            "El servicio del tiempo ha devuelto una respuesta incompleta o "
            "que no se entiende.",
        ) from error
    code = int(values.pop("sky"))
    return WeatherForecast(
        date=date,
        area=area,
        location=_LOCATIONS[area].name,
        sky=_SKY.get(code, f"sin descripción (código {code})"),
        **values,
    )


def _number(value: Any) -> float:
    """Exige un número finito: ``null`` es un dato que falta.

    Lanza:
        ValueError: No lo es.
    """
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("missing value")
    return value
