"""Herramientas que puede invocar el modelo."""

from rag_tenerife.tools.registry import (
    GET_WEATHER_TOOL,
    ToolCallRecord,
    ToolFailure,
    run_tool_call,
)
from rag_tenerife.tools.weather import (
    GetWeatherArgs,
    WeatherClient,
    WeatherForecast,
)
