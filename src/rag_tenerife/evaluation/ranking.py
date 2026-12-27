"""Compara los modos de búsqueda sobre las preguntas fijas."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import pandas as pd

from rag_tenerife.evaluation.dataset import (
    Category,
    RetrievalQuestion,
    evidence_groups,
    relevant_groups,
)
from rag_tenerife.evaluation.metrics import (
    first_relevant_rank,
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rag_tenerife.ingestion.models import Chunk
from rag_tenerife.retrieval.models import SearchMode, SearchResult

# Recibe la pregunta y el modo y devuelve ``k`` fragmentos como mucho.
type ModeRetriever = Callable[[str, SearchMode], list[SearchResult]]

MODE_LABELS = {
    SearchMode.DENSE: "Denso",
    SearchMode.SPARSE: "BM25",
    SearchMode.HYBRID: "Híbrido",
}
CATEGORY_LABELS = {
    Category.PLACE: "lugar",
    Category.PARAPHRASE: "paráfrasis",
    Category.TERMS: "términos",
    Category.FACTS: "datos",
}
# Cortes del acierto además de ``k``.
_HIT_CUTOFFS = (1, 3)
_QUESTION_COLUMNS = ["Id", "Categoría", "Pregunta"]


@dataclass(frozen=True)
class QuestionResult:
    """Lo que ha recuperado un modo para una pregunta."""

    question: RetrievalQuestion
    mode: SearchMode
    ranking: tuple[str, ...]
    rank: int | None
    metrics: dict[str, float]


def evaluate_retrieval(
    questions: Sequence[RetrievalQuestion],
    chunks: Sequence[Chunk],
    retrieve: ModeRetriever,
    *,
    k: int,
    allow_missing: bool = False,
) -> list[QuestionResult]:
    """Busca cada pregunta con los tres modos y calcula sus métricas.

    Las métricas son el acierto en 1, 3 y ``k`` (los cortes menores o iguales
    que ``k``), el recíproco de la posición (su media es el MRR) y el recall
    en ``k``.

    Con ``allow_missing``, un dato cuya cita no está entera en ningún
    fragmento cuenta como no recuperado, en vez de ser un error.

    Lanza:
        EvaluationError: Un dato esperado no está en los fragmentos y no se
            admite que falte.
    """
    cutoffs = sorted({cut for cut in (*_HIT_CUTOFFS, k) if cut <= k})
    # Se resuelven antes de buscar: un dato mal escrito no gasta llamadas.
    groups_of = evidence_groups if allow_missing else relevant_groups
    expected = [groups_of(question, chunks) for question in questions]
    results = []
    for question, groups in zip(questions, expected, strict=True):
        relevant = frozenset().union(*groups)
        for mode in MODE_LABELS:
            found = retrieve(question.question, mode)[:k]
            ranking = tuple(result.chunk.chunk_id for result in found)
            metrics = {
                f"Acierto@{cut}": hit_at_k(ranking, relevant, cut)
                for cut in cutoffs
            }
            metrics[f"MRR@{k}"] = reciprocal_rank(ranking, relevant)
            metrics[f"Recall@{k}"] = recall_at_k(ranking, groups, k)
            results.append(
                QuestionResult(
                    question,
                    mode,
                    ranking,
                    first_relevant_rank(ranking, relevant),
                    metrics,
                )
            )
    return results


def results_table(results: Sequence[QuestionResult]) -> pd.DataFrame:
    """Una fila por pregunta y modo, con sus métricas."""
    return pd.DataFrame(
        [
            {
                "Id": result.question.id,
                "Categoría": CATEGORY_LABELS[result.question.category],
                "Pregunta": result.question.question,
                "Modo": MODE_LABELS[result.mode],
                **result.metrics,
            }
            for result in results
        ]
    )


def summarize(
    table: pd.DataFrame, *, by_category: bool = False
) -> pd.DataFrame:
    """Media de cada métrica por modo, global o por categoría y modo.

    Con ``by_category``, la columna ``Preguntas`` da el tamaño de cada grupo.
    """
    keys = ["Categoría", "Modo"] if by_category else ["Modo"]
    labels = {*_QUESTION_COLUMNS, "Modo"}
    metrics = [name for name in table.columns if name not in labels]
    grouped = table.groupby(keys, sort=False)
    summary = grouped[metrics].mean()
    summary.insert(0, "Preguntas", grouped.size())
    return summary


def failure_table(results: Sequence[QuestionResult]) -> pd.DataFrame:
    """Preguntas en las que algún modo no pone primero un fragmento relevante.

    Cada columna de modo da la posición del primer relevante, o «fuera» si no
    está entre los recuperados.
    """
    rows: dict[str, dict[str, str]] = {}
    failed: set[str] = set()
    for result in results:
        question = result.question
        row = rows.setdefault(
            question.id,
            {
                "Id": question.id,
                "Categoría": CATEGORY_LABELS[question.category],
                "Pregunta": question.question,
            },
        )
        row[MODE_LABELS[result.mode]] = (
            "fuera" if result.rank is None else str(result.rank)
        )
        if result.rank != 1:
            failed.add(question.id)
    return pd.DataFrame(
        [row for key, row in rows.items() if key in failed],
        columns=[*_QUESTION_COLUMNS, *MODE_LABELS.values()],
    )


def compare_modes(
    results: Sequence[QuestionResult], mode: SearchMode, other: SearchMode
) -> dict[str, list[str]]:
    """Preguntas en las que ``mode`` queda mejor, igual o peor que ``other``.

    Se compara la posición del primer fragmento relevante.
    """
    ranks = {
        (result.question.id, result.mode): (
            float("inf") if result.rank is None else result.rank
        )
        for result in results
    }
    outcome: dict[str, list[str]] = {"mejor": [], "igual": [], "peor": []}
    for question_id in dict.fromkeys(r.question.id for r in results):
        first = ranks[question_id, mode]
        second = ranks[question_id, other]
        if first < second:
            outcome["mejor"].append(question_id)
        elif first > second:
            outcome["peor"].append(question_id)
        else:
            outcome["igual"].append(question_id)
    return outcome
