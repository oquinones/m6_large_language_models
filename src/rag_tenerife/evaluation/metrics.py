"""Métricas de recuperación: funciones puras sobre identificadores.

``ranking`` es la lista de fragmentos recuperados, del mejor al peor.
"""

from collections.abc import Sequence, Set


def first_relevant_rank(
    ranking: Sequence[str], relevant: Set[str]
) -> int | None:
    """Posición (desde 1) del primer fragmento relevante, o ``None``."""
    for position, chunk_id in enumerate(ranking, start=1):
        if chunk_id in relevant:
            return position
    return None


def hit_at_k(ranking: Sequence[str], relevant: Set[str], k: int) -> float:
    """1 si algún fragmento relevante está entre los ``k`` primeros."""
    return float(first_relevant_rank(ranking[:k], relevant) is not None)


def reciprocal_rank(ranking: Sequence[str], relevant: Set[str]) -> float:
    """Inverso de la posición del primer relevante; 0 si no aparece."""
    rank = first_relevant_rank(ranking, relevant)
    return 0.0 if rank is None else 1 / rank


def recall_at_k(
    ranking: Sequence[str], groups: Sequence[Set[str]], k: int
) -> float:
    """Parte de los datos esperados presentes en los ``k`` primeros.

    Cada elemento de ``groups`` son los fragmentos que contienen un dato; el
    dato cuenta si se recupera cualquiera de ellos.

    Lanza:
        ValueError: No hay ningún dato esperado.
    """
    if not groups:
        raise ValueError("groups must not be empty")
    top = set(ranking[:k])
    return sum(not top.isdisjoint(group) for group in groups) / len(groups)
