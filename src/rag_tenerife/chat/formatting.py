"""Textos con los que las interfaces describen fuentes y pronósticos."""

from rag_tenerife.chat.citations import Source
from rag_tenerife.tools import ToolCallRecord


def describe_call(call: ToolCallRecord) -> str:
    """Una línea con el pronóstico obtenido o el motivo del fallo."""
    if call.result is None:
        return f"Sin resultado: {call.error.message}"
    day = call.result
    return (
        f"{day.date.isoformat()}, {day.location}: {day.sky}, "
        f"{day.temperature_min_c:g} a {day.temperature_max_c:g} °C, "
        f"lluvia {day.rain_probability_pct:g} %, "
        f"viento hasta {day.wind_max_kmh:g} km/h"
    )


def describe_source(source: Source) -> str:
    """Una línea con el número, el lugar, la zona y las páginas."""
    pages = (
        f"pág. {source.page_start}"
        if source.page_start == source.page_end
        else f"págs. {source.page_start}-{source.page_end}"
    )
    return f"[{source.number}] {source.place} ({source.zone}), {pages}"
