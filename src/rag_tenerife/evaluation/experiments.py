"""Experimentos de parámetros: fragmentación y temperatura.

Cada configuración de fragmentación se ingiere e indexa en carpetas
temporales, con Qdrant local: no se toca ``data/`` ni el índice configurado.
"""

import tempfile
from collections.abc import Callable, Sequence, Set
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import combinations, product
from pathlib import Path
from statistics import mean

import pandas as pd
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_qdrant.sparse_embeddings import SparseEmbeddings

from rag_tenerife.chat.llm import create_llm
from rag_tenerife.chat.memory import TokenCounter
from rag_tenerife.chat.service import Retriever
from rag_tenerife.core.config import Settings
from rag_tenerife.evaluation.dataset import (
    EvaluationError,
    FaithfulnessQuestion,
    RetrievalQuestion,
    evidence_entries,
    evidence_groups,
    relevant_groups,
)
from rag_tenerife.evaluation.faithfulness import (
    FaithfulnessResult,
    evaluate_faithfulness,
)
from rag_tenerife.evaluation.ranking import (
    MODE_LABELS,
    QuestionResult,
    evaluate_retrieval,
    results_table,
    summarize,
)
from rag_tenerife.ingestion.models import Chunk
from rag_tenerife.ingestion.pipeline import CHUNKS_FILE_NAME, run_ingestion
from rag_tenerife.retrieval.embeddings import (
    create_dense_embeddings,
    create_sparse_embeddings,
)
from rag_tenerife.retrieval.indexing import index_chunks, load_chunks
from rag_tenerife.retrieval.models import SearchMode, SearchResult
from rag_tenerife.retrieval.searching import search

CHUNK_SIZES = (500, 800, 1200)
CHUNK_OVERLAPS = (0, 120, 200)
TEMPERATURES = (0.0, 0.2, 0.7)
REPETITIONS = 3
# Mayor que cualquier sección: cada lugar queda en un solo fragmento.
_WHOLE_SECTION = 1_000_000


@dataclass(frozen=True)
class SplitQuote:
    """Cita de evidencia que no cabe entera en ningún fragmento."""

    question_id: str
    place: str
    text: str


@dataclass(frozen=True)
class ChunkingRun:
    """Resultados de la recuperación con un tamaño y un solapamiento.

    Atributos:
        chunk_lengths: Caracteres de cada fragmento, con su encabezado, que es
            el texto que recibe el modelo.
        split_quotes: Citas partidas; en las métricas cuentan como datos que
            no se han recuperado.
    """

    chunk_size: int
    chunk_overlap: int
    chunk_lengths: dict[str, int]
    split_quotes: tuple[SplitQuote, ...]
    results: tuple[QuestionResult, ...]


@dataclass(frozen=True)
class TemperatureRun:
    """Una repetición de las preguntas de fidelidad a una temperatura."""

    temperature: float
    repetition: int
    outcomes: tuple[FaithfulnessResult, ...]


class _CachedQueryEmbeddings(Embeddings):
    """Calcula una sola vez el vector de cada pregunta.

    Así todas las configuraciones buscan con exactamente el mismo vector.
    """

    def __init__(self, embeddings: Embeddings) -> None:
        """Envuelve los embeddings que hacen el cálculo."""
        self._embeddings = embeddings
        self._queries: dict[str, list[float]] = {}

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Vectores de los fragmentos, sin guardar."""
        return self._embeddings.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        """Vector de la pregunta, calculado la primera vez."""
        if text not in self._queries:
            self._queries[text] = self._embeddings.embed_query(text)
        return self._queries[text]


def run_chunking_experiment(
    questions: Sequence[RetrievalQuestion],
    settings: Settings,
    *,
    sizes: Sequence[int] = CHUNK_SIZES,
    overlaps: Sequence[int] = CHUNK_OVERLAPS,
    dense_embeddings: Embeddings | None = None,
    sparse_embeddings: SparseEmbeddings | None = None,
) -> list[ChunkingRun]:
    """Ingiere, indexa y evalúa la guía con cada tamaño y solapamiento.

    Todo lo demás sale de ``settings``. Antes se comprueba que cada cita está
    en el texto de su lugar, para que una cita mal escrita no se confunda con
    una cita partida.

    Lanza:
        EvaluationError: Un solapamiento no es menor que el tamaño, o una cita
            no está en la guía.
        ConfigurationError: No hay clave de OpenAI.
    """
    grid = list(product(sizes, overlaps))
    if any(overlap >= size for size, overlap in grid):
        raise EvaluationError(
            "El solapamiento debe ser menor que el tamaño del fragmento."
        )
    dense = _CachedQueryEmbeddings(
        dense_embeddings or create_dense_embeddings(settings)
    )
    sparse = sparse_embeddings or create_sparse_embeddings()

    with tempfile.TemporaryDirectory(
        prefix="rag-experiment-", ignore_cleanup_errors=True
    ) as temporary:
        root = Path(temporary)
        whole = _isolated(settings, root / "whole", _WHOLE_SECTION, 0)
        reference = _ingest(whole)
        for question in questions:
            relevant_groups(question, reference)
        return [
            _run_chunking(
                questions,
                _isolated(settings, root / f"{size}-{overlap}", size, overlap),
                dense,
                sparse,
            )
            for size, overlap in grid
        ]


def _isolated(
    settings: Settings, folder: Path, size: int, overlap: int
) -> Settings:
    """Ajustes que escriben solo dentro de ``folder``."""
    return settings.model_copy(
        update={
            "chunk_size": size,
            "chunk_overlap": overlap,
            "processed_dir": folder / "processed",
            "qdrant_dir": folder / "qdrant",
            # Sin URL: nunca se toca la colección de un servidor.
            "qdrant_url": None,
        }
    )


def _ingest(settings: Settings) -> list[Chunk]:
    """Fragmentos de la guía con los ajustes dados."""
    run_ingestion(settings)
    return load_chunks(settings.processed_dir / CHUNKS_FILE_NAME)


def _run_chunking(
    questions: Sequence[RetrievalQuestion],
    settings: Settings,
    dense: Embeddings,
    sparse: SparseEmbeddings,
) -> ChunkingRun:
    """Indexa una configuración y la evalúa con los tres modos."""
    chunks = _ingest(settings)
    index_chunks(settings, dense_embeddings=dense, sparse_embeddings=sparse)

    def retrieve(question: str, mode: SearchMode) -> list[SearchResult]:
        """Busca en el índice de esta configuración."""
        return search(
            question,
            settings,
            mode=mode,
            dense_embeddings=dense,
            sparse_embeddings=sparse,
        )

    results = evaluate_retrieval(
        questions,
        chunks,
        retrieve,
        k=settings.retrieval_top_k,
        allow_missing=True,
    )
    split = tuple(
        SplitQuote(question.id, place, quote)
        for question in questions
        for (place, quote), found in zip(
            evidence_entries(question),
            evidence_groups(question, chunks),
            strict=True,
        )
        if not found
    )
    return ChunkingRun(
        settings.chunk_size,
        settings.chunk_overlap,
        {chunk.chunk_id: len(chunk.text) for chunk in chunks},
        split,
        tuple(results),
    )


def intact_question_ids(runs: Sequence[ChunkingRun]) -> frozenset[str]:
    """Preguntas sin ninguna cita partida en ninguna configuración."""
    every = {result.question.id for run in runs for result in run.results}
    split = {quote.question_id for run in runs for quote in run.split_quotes}
    return frozenset(every - split)


def chunking_table(
    runs: Sequence[ChunkingRun], *, question_ids: Set[str] | None = None
) -> pd.DataFrame:
    """Una fila por configuración y modo, con sus métricas medias.

    ``Caracteres`` es la media, por pregunta, de los caracteres de los
    fragmentos recuperados. Con ``question_ids`` solo se cuentan esas
    preguntas, también en ``Citas partidas``; si no queda ninguna, las
    métricas quedan sin valor.
    """
    rows = []
    for run in runs:
        results = [
            result
            for result in run.results
            if question_ids is None or result.question.id in question_ids
        ]
        split = [
            quote
            for quote in run.split_quotes
            if question_ids is None or quote.question_id in question_ids
        ]
        summary = summarize(results_table(results)) if results else None
        # Sin preguntas no hay medias: las columnas se mantienen vacías.
        empty = {
            "Preguntas": 0,
            **{name: None for r in run.results for name in r.metrics},
        }
        for mode, label in MODE_LABELS.items():
            totals = [
                sum(run.chunk_lengths[chunk_id] for chunk_id in result.ranking)
                for result in results
                if result.mode == mode
            ]
            rows.append(
                {
                    "Tamaño": run.chunk_size,
                    "Solapamiento": run.chunk_overlap,
                    "Modo": label,
                    "Fragmentos": len(run.chunk_lengths),
                    "Citas partidas": len(split),
                    **(
                        empty
                        if summary is None
                        else summary.loc[label].to_dict()
                    ),
                    "Caracteres": round(mean(totals)) if totals else None,
                }
            )
    return pd.DataFrame(rows).astype({"Preguntas": int})


def split_quote_table(runs: Sequence[ChunkingRun]) -> pd.DataFrame:
    """Una fila por cita partida, con las configuraciones que la parten."""
    configurations: dict[SplitQuote, list[str]] = {}
    for run in runs:
        for quote in run.split_quotes:
            configurations.setdefault(quote, []).append(
                f"{run.chunk_size}/{run.chunk_overlap}"
            )
    return pd.DataFrame(
        [
            {
                "Id": quote.question_id,
                "Lugar": quote.place,
                "Cita": quote.text,
                "La parten": ", ".join(names),
            }
            for quote, names in configurations.items()
        ],
        columns=["Id", "Lugar", "Cita", "La parten"],
    )


def paired_table(
    runs: Sequence[ChunkingRun], baseline: tuple[int, int]
) -> pd.DataFrame:
    """Compara pregunta a pregunta cada configuración con la de referencia.

    Cuenta las preguntas en las que el primer fragmento relevante sube o baja
    de posición y en las que aumenta o disminuye el recall.

    Argumentos:
        baseline: Tamaño y solapamiento de referencia.

    Lanza:
        EvaluationError: La configuración de referencia no está en ``runs``.
    """
    reference = next(
        (r for r in runs if (r.chunk_size, r.chunk_overlap) == baseline), None
    )
    if reference is None:
        raise EvaluationError(f"No se ha medido la referencia {baseline}.")
    before = {(r.question.id, r.mode): r for r in reference.results}
    rows = []
    for run in runs:
        if run is reference:
            continue
        for mode, label in MODE_LABELS.items():
            pairs = [
                (result, before[result.question.id, mode])
                for result in run.results
                if result.mode == mode
            ]
            ranks = [
                (result.rank or float("inf"), old.rank or float("inf"))
                for result, old in pairs
            ]
            recalls = [
                (result.metrics[name], old.metrics[name])
                for result, old in pairs
                for name in result.metrics
                if name.startswith("Recall@")
            ]
            rows.append(
                {
                    "Tamaño": run.chunk_size,
                    "Solapamiento": run.chunk_overlap,
                    "Modo": label,
                    "Sube": sum(new < old for new, old in ranks),
                    "Baja": sum(new > old for new, old in ranks),
                    "Gana datos": sum(new > old for new, old in recalls),
                    "Pierde datos": sum(new < old for new, old in recalls),
                }
            )
    return pd.DataFrame(rows)


def run_temperature_experiment(
    questions: Sequence[FaithfulnessQuestion],
    settings: Settings,
    *,
    retriever: Retriever,
    judge: BaseChatModel,
    llm_factory: Callable[[Settings], BaseChatModel] = create_llm,
    token_counter: TokenCounter | None = None,
    temperatures: Sequence[float] = TEMPERATURES,
    repetitions: int = REPETITIONS,
    max_workers: int = 2,
) -> list[TemperatureRun]:
    """Responde y juzga las preguntas varias veces con cada temperatura.

    Cada pregunta se busca una sola vez, así que todas las repeticiones reciben
    los mismos fragmentos. El resto de parámetros, ``top_p`` incluido, sale de
    ``settings``; el juez es el mismo para todas.

    Argumentos:
        llm_factory: Crea el modelo que responde a partir de los ajustes.
        max_workers: Repeticiones que se ejecutan a la vez.

    Lanza:
        ConfigurationError: No hay clave de OpenAI.
        RetrievalError: No se puede buscar.
    """
    found = {q.question.strip(): retriever(q.question) for q in questions}
    models = {
        temperature: llm_factory(
            settings.model_copy(update={"llm_temperature": temperature})
        )
        for temperature in temperatures
    }

    def run(job: tuple[float, int]) -> TemperatureRun:
        """Una repetición completa a una temperatura."""
        temperature, repetition = job
        outcomes = evaluate_faithfulness(
            questions,
            settings,
            llm=models[temperature],
            judge=judge,
            retriever=lambda query: list(found[query]),
            token_counter=token_counter,
        )
        return TemperatureRun(temperature, repetition, tuple(outcomes))

    jobs = product(temperatures, range(1, repetitions + 1))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(run, jobs))


def temperature_table(runs: Sequence[TemperatureRun]) -> pd.DataFrame:
    """Una fila por temperatura y repetición, con lo que dice el juez."""
    rows = []
    for run in runs:
        judged = [o.claims for o in run.outcomes if o.claims is not None]
        unsupported = [sum(not c.supported for c in cs) for cs in judged]
        rows.append(
            {
                "Temperatura": run.temperature,
                "Repetición": run.repetition,
                "Juzgadas": len(judged),
                "Afirmaciones": sum(len(claims) for claims in judged),
                "Sin respaldo": sum(unsupported),
                "Respuestas con alguna": sum(n > 0 for n in unsupported),
                "Errores": sum(o.error is not None for o in run.outcomes),
            }
        )
    return pd.DataFrame(rows)


def variation_table(runs: Sequence[TemperatureRun]) -> pd.DataFrame:
    """Cuánto cambian las repeticiones de cada temperatura.

    La similitud es la de ``difflib`` entre los textos (1 si son iguales),
    promediada en todas las parejas de repeticiones de cada pregunta. Solo se
    comparan las preguntas respondidas en todas las repeticiones. Un fallo del
    juez no es un veredicto: no cuenta como cambio.
    """
    rows = []
    for temperature in dict.fromkeys(run.temperature for run in runs):
        repeated = [run for run in runs if run.temperature == temperature]
        by_question = [
            outcomes
            for outcomes in zip(
                *(run.outcomes for run in repeated), strict=True
            )
            if all(o.answer is not None for o in outcomes)
        ]
        texts = [[o.answer.answer for o in group] for group in by_question]
        similarities = [
            SequenceMatcher(None, first, second, autojunk=False).ratio()
            for group in texts
            for first, second in combinations(group, 2)
        ]
        rows.append(
            {
                "Temperatura": temperature,
                "Preguntas": len(by_question),
                "Idénticas": sum(len(set(group)) == 1 for group in texts),
                "Similitud media": (
                    mean(similarities) if similarities else None
                ),
                "Cambian las fuentes": sum(
                    len({_cited(o) for o in group}) > 1
                    for group in by_question
                ),
                "Cambia el veredicto": sum(
                    len({_has_unsupported(o) for o in group} - {None}) > 1
                    for group in by_question
                ),
            }
        )
    return pd.DataFrame(rows)


def unsupported_table(runs: Sequence[TemperatureRun]) -> pd.DataFrame:
    """Una fila por afirmación que el juez no da por respaldada."""
    return pd.DataFrame(
        [
            {
                "Temperatura": run.temperature,
                "Repetición": run.repetition,
                "Id": outcome.question.id,
                "Afirmación": claim.claim,
                "Motivo del juez": claim.reason,
            }
            for run in runs
            for outcome in run.outcomes
            for claim in outcome.claims or ()
            if not claim.supported
        ],
        columns=[
            "Temperatura",
            "Repetición",
            "Id",
            "Afirmación",
            "Motivo del juez",
        ],
    )


def _cited(outcome: FaithfulnessResult) -> frozenset[int]:
    """Números de las fuentes que cita la respuesta."""
    return frozenset(source.number for source in outcome.answer.sources)


def _has_unsupported(outcome: FaithfulnessResult) -> bool | None:
    """Si hay algo sin respaldo; ``None`` si no se ha juzgado."""
    if outcome.claims is None:
        return None
    return any(not claim.supported for claim in outcome.claims)
