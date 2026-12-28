"""Compara los modos de búsqueda con las mismas preguntas de evaluación."""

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

# Recibe la pregunta y el modo de búsqueda y devuelve hasta ``k`` fragmentos.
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
# Umbrales adicionales a ``k`` para calcular la tasa de aciertos.
_HIT_CUTOFFS = (1, 3)
_QUESTION_COLUMNS = ["Id", "Categoría", "Pregunta"]


@dataclass(frozen=True)
class QuestionResult:
    """Resultados de un modo de búsqueda para una pregunta concreta."""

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
    """Evalúa cada pregunta con los tres modos de búsqueda.

    Calcula la tasa de aciertos en 1, 3 y ``k`` para los umbrales que no
    superan ``k``. También calcula el inverso de la posición del primer
    fragmento relevante, cuya media es el MRR, y el recall en ``k``.

    Si se activa ``allow_missing``, los datos cuya cita no aparece completa en
    ningún fragmento se contabilizan como no recuperados.

    Excepciones:
        EvaluationError: Falta un dato esperado y la configuración exige que
            esté presente.
    """
    cutoffs = sorted({cut for cut in (*_HIT_CUTOFFS, k) if cut <= k})
    # La validación previa evita realizar llamadas si un dato está mal escrito.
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
    """Genera una fila de métricas por pregunta y modo de búsqueda."""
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
    """Calcula las medias globales o por categoría para cada modo.

    Con ``by_category``, la columna ``Preguntas`` indica el tamaño de cada
    grupo.
    """
    keys = ["Categoría", "Modo"] if by_category else ["Modo"]
    labels = {*_QUESTION_COLUMNS, "Modo"}
    metrics = [name for name in table.columns if name not in labels]
    grouped = table.groupby(keys, sort=False)
    summary = grouped[metrics].mean()
    summary.insert(0, "Preguntas", grouped.size())
    return summary


def failure_table(results: Sequence[QuestionResult]) -> pd.DataFrame:
    """Identifica las preguntas sin acierto en el primer puesto en algún modo.

    La columna de cada modo indica la posición del primer fragmento relevante o
    muestra «fuera» si no se recuperó ninguno.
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
    """Compara los resultados de ``mode`` y ``other`` por pregunta.

    Indica si la posición del primer fragmento relevante mejora, se mantiene o
    empeora.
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
