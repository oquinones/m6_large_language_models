"""Gráficos de la comparación de modos (matplotlib, grupo ``eval``)."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

# Paleta de Okabe e Ito, distinguible con daltonismo.
_COLORS = {"Denso": "#0072B2", "BM25": "#E69F00", "Híbrido": "#009E73"}
_GROUP_WIDTH = 0.8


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


def _grouped_bars(axes: Axes, values: pd.DataFrame) -> None:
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
        axes.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    axes.set_xticks(list(positions), values.index)
    axes.set_ylim(0, 1.12)
    axes.set_yticks([0, 0.25, 0.5, 0.75, 1])
    axes.spines[["top", "right"]].set_visible(False)
