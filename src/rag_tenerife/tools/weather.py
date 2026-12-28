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

# Se omite ``type`` para evitar una referencia en el esquema JSON.
Area = Literal["santa_cruz", "norte", "sur", "teide"]
# Devuelve la fecha y la hora actuales con la zona horaria, sin recibir
# argumentos.
type Clock = Callable[[], dt.datetime]


@dataclass(frozen=True)
class _Location:
    """Punto de referencia para el pronóstico de una zona."""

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

# Correspondencia entre los datos del pronóstico y los campos de Open-Meteo.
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
    """Error transitorio de la API que permite repetir la solicitud."""


class WeatherClient:
    """Consulta el pronóstico y registra todos los intentos."""

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.Client | None = None,
        clock: Clock | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Inicializa el cliente meteorológico y sus dependencias.

        Argumentos:
            settings: URL, tiempos de espera, reintentos y días admitidos.
            http_client: Cliente HTTP. Si se omite, se crea en el primer uso.
            clock: Función que devuelve la fecha y la hora con la zona horaria.
                Por defecto, consulta el reloj del sistema.
            sleep: Función de espera entre reintentos. Recibe la duración en
                segundos.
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
        """Devuelve el pronóstico para un día y una zona determinados.

        Solo se repite la solicitud si se agota el tiempo de espera, falla la
        conexión o se recibe un código HTTP 429 o 5xx. El tiempo de espera
        entre intentos se duplica con cada reintento. El intervalo comienza en
        ``today``, cuyo valor predeterminado es la fecha actual.

        Excepciones:
            WeatherError: La fecha queda fuera del intervalo admitido, la API
                no responde o la respuesta no es válida.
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
        """Rechaza las fechas sin pronóstico antes de consultar la API.

        El intervalo comienza en ``today``, cuyo valor predeterminado es la
        fecha actual.

        Excepciones:
            WeatherError: La fecha queda fuera del intervalo admitido.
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
        """Envía una solicitud y convierte la respuesta en un pronóstico.

        Excepciones:
            _TransientError: El error es transitorio y se puede repetir la
                solicitud.
            WeatherError: El error no admite reintentos.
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
        """Registra la duración de cada intento y su resultado o error."""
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
    """Extrae del JSON los datos del día solicitado.

    Excepciones:
        WeatherError: El contenido no es JSON válido o faltan datos.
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
        # El entero supera el intervalo de valores que admite el tipo float.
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
    """Comprueba que el valor sea un número finito.

    El valor ``null`` indica que falta el dato.

    Excepciones:
        ValueError: El valor no es un número finito.
    """
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("missing value")
    return value
