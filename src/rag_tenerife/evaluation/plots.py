"""Gráficos de la evaluación (matplotlib, grupo ``eval``)."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

# Paleta de Okabe e Ito, distinguible con daltonismo.
_COLORS = {"Denso": "#0072B2", "BM25": "#E69F00", "Híbrido": "#009E73"}
_GROUP_WIDTH = 0.8
_REPETITION_COLORS = ("#56B4E9", "#CC79A7", "#D55E00")


def plot_overall(summary: pd.DataFrame) -> Figure:
    """Barras de cada métrica global, una por modo.

    Argumentos:
        summary: Salida de ``summarize``: una fila por modo.
    """
    questions = int(summary["Preguntas"].iloc[0])
    values = summary.drop(columns="Preguntas").T
    figure, axes = plt.subplots(figsize=(10, 4.5), layout="constrained")
    _grouped_bars(axes, values)
    axes.set_title(f"Recuperación por modo ({questions} preguntas)")
    axes.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    return figure


def plot_by_category(summary: pd.DataFrame, metrics: list[str]) -> Figure:
    """Un panel por métrica con las categorías en el eje horizontal.

    Argumentos:
        summary: Salida de ``summarize`` con ``by_category=True``.
        metrics: Columnas que se dibujan.
    """
    categories = list(dict.fromkeys(summary.index.get_level_values(0)))
    modes = list(dict.fromkeys(summary.index.get_level_values(1)))
    sizes = summary["Preguntas"].groupby(level=0, sort=False).first()
    figure, panels = plt.subplots(
        len(metrics),
        figsize=(10, 3.5 * len(metrics)),
        layout="constrained",
        squeeze=False,
    )
    for axes, metric in zip(panels[:, 0], metrics, strict=True):
        values = summary[metric].unstack().loc[categories, modes]
        values.index = [f"{name} (n={sizes[name]})" for name in categories]
        _grouped_bars(axes, values)
        axes.set_title(f"{metric} por categoría")
    panels[0, 0].legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    return figure


def plot_chunking(table: pd.DataFrame, metrics: list[str]) -> Figure:
    """Un panel por métrica y otro con los caracteres que recibe el modelo.

    Argumentos:
        table: Salida de ``chunking_table``.
        metrics: Columnas, entre 0 y 1, que se dibujan.
    """
    labelled = table.assign(
        Configuración=[
            f"{size}/{overlap}\n{count} fragm."
            for size, overlap, count in zip(
                table["Tamaño"],
                table["Solapamiento"],
                table["Fragmentos"],
                strict=True,
            )
        ]
    )
    order = list(dict.fromkeys(labelled["Configuración"]))
    modes = list(dict.fromkeys(labelled["Modo"]))
    columns = [*metrics, "Caracteres"]
    figure, panels = plt.subplots(
        len(columns),
        figsize=(12, 3.3 * len(columns)),
        layout="constrained",
        squeeze=False,
    )
    for axes, column in zip(panels[:, 0], columns, strict=True):
        values = labelled.pivot(
            index="Configuración", columns="Modo", values=column
        ).loc[order, modes]
        if column == "Caracteres":
            _grouped_bars(axes, values, limit=None, label="%.0f")
            axes.set_title("Caracteres de los fragmentos recuperados (media)")
        else:
            _grouped_bars(axes, values)
            axes.set_title(f"{column} por tamaño/solapamiento")
    panels[0, 0].legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    return figure


def plot_temperature(table: pd.DataFrame, variation: pd.DataFrame) -> Figure:
    """Afirmaciones sin respaldo por repetición y similitud entre ellas.

    Argumentos:
        table: Salida de ``temperature_table``.
        variation: Salida de ``variation_table``.
    """
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(10, 4), layout="constrained"
    )
    counts = table.pivot(
        index="Temperatura", columns="Repetición", values="Sin respaldo"
    )
    width = _GROUP_WIDTH / len(counts.columns)
    for number, repetition in enumerate(counts.columns):
        offset = (number - (len(counts.columns) - 1) / 2) * width
        bars = left.bar(
            [position + offset for position in range(len(counts.index))],
            counts[repetition],
            width,
            label=f"repetición {repetition}",
            color=_REPETITION_COLORS[number % len(_REPETITION_COLORS)],
        )
        left.bar_label(bars, fontsize=8, padding=2)
    left.set_xticks(range(len(counts.index)), [str(t) for t in counts.index])
    left.set_ylim(0, max(int(counts.to_numpy().max()) + 1, 4))
    left.yaxis.get_major_locator().set_params(integer=True)
    left.set_title("Afirmaciones sin respaldo según el juez")
    left.legend(frameon=False, fontsize=8)

    bars = right.bar(
        [str(t) for t in variation["Temperatura"]],
        # Como número: una columna entera de None no se puede dibujar.
        variation["Similitud media"].astype(float),
        color="#999999",
    )
    right.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    right.set_ylim(0, 1.12)
    right.set_title("Similitud media entre repeticiones")
    for axes in (left, right):
        axes.set_xlabel("Temperatura")
        axes.spines[["top", "right"]].set_visible(False)
    return figure


def _grouped_bars(
    axes: Axes,
    values: pd.DataFrame,
    *,
    limit: float | None = 1.12,
    label: str = "%.2f",
) -> None:
    """Dibuja un grupo de barras por fila y una barra por columna (modo)."""
    width = _GROUP_WIDTH / len(values.columns)
    positions = range(len(values.index))
    for number, mode in enumerate(values.columns):
        offset = (number - (len(values.columns) - 1) / 2) * width
        bars = axes.bar(
            [position + offset for position in positions],
            values[mode],
            width,
            label=mode,
            color=_COLORS.get(mode),
        )
        axes.bar_label(bars, fmt=label, fontsize=7, padding=2)
    axes.set_xticks(list(positions), values.index)
    if limit is not None:
        axes.set_ylim(0, limit)
        axes.set_yticks([0, 0.25, 0.5, 0.75, 1])
    axes.spines[["top", "right"]].set_visible(False)
