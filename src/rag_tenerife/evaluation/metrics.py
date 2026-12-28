"""Funciones puras para calcular métricas a partir de identificadores.

La lista ``ranking`` contiene los fragmentos recuperados en orden decreciente
de relevancia.
"""

from collections.abc import Sequence, Set


def first_relevant_rank(
    ranking: Sequence[str], relevant: Set[str]
) -> int | None:
    """Devuelve la posición del primer fragmento relevante o ``None``.

    Las posiciones se numeran a partir de 1.
    """
    for position, chunk_id in enumerate(ranking, start=1):
        if chunk_id in relevant:
            return position
    return None


def hit_at_k(ranking: Sequence[str], relevant: Set[str], k: int) -> float:
    """Devuelve 1 si hay un resultado relevante entre los primeros ``k``."""
    return float(first_relevant_rank(ranking[:k], relevant) is not None)


def reciprocal_rank(ranking: Sequence[str], relevant: Set[str]) -> float:
    """Devuelve el inverso de la posición del primer fragmento relevante.

    Si no se recupera ninguno, devuelve 0.
    """
    rank = first_relevant_rank(ranking, relevant)
    return 0.0 if rank is None else 1 / rank


def recall_at_k(
    ranking: Sequence[str], groups: Sequence[Set[str]], k: int
) -> float:
    """Calcula la proporción de datos en los primeros ``k`` resultados.

    Cada elemento de ``groups`` agrupa los fragmentos que contienen un mismo
    dato. Basta con recuperar uno de ellos para contabilizar el dato.

    Excepciones:
        ValueError: No se ha especificado ningún dato esperado.
    """
    if not groups:
        raise ValueError("groups must not be empty")
    top = set(ranking[:k])
    return sum(not top.isdisjoint(group) for group in groups) / len(groups)
