"""Experimentos sobre la fragmentación y la temperatura del modelo.

La ingesta y la indexación de cada configuración se realizan en directorios
temporales con Qdrant en modo local. El contenido de ``data/`` y el índice
configurado permanecen intactos.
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
CHUNK_OVERLAPS = (80, 120, 200)
TEMPERATURES = (0.0, 0.2, 0.7)
REPETITIONS = 3
# El tamaño supera la longitud de cualquier sección para que cada lugar ocupe
# un único fragmento.
_WHOLE_SECTION = 1_000_000


@dataclass(frozen=True)
class SplitQuote:
    """Cita de referencia que no aparece completa en ningún fragmento."""

    question_id: str
    place: str
    text: str


@dataclass(frozen=True)
class ChunkingRun:
    """Resultados para un tamaño de fragmento y un solapamiento dados.

    Atributos:
        chunk_lengths: Longitud de cada fragmento en caracteres, incluido el
            encabezado que recibe el modelo.
        split_quotes: Citas divididas entre fragmentos. Las métricas las
            contabilizan como datos no recuperados.
    """

    chunk_size: int
    chunk_overlap: int
    chunk_lengths: dict[str, int]
    split_quotes: tuple[SplitQuote, ...]
    results: tuple[QuestionResult, ...]


@dataclass(frozen=True)
class TemperatureRun:
    """Repetición de la prueba de fidelidad a una temperatura determinada."""

    temperature: float
    repetition: int
    outcomes: tuple[FaithfulnessResult, ...]


class _CachedQueryEmbeddings(Embeddings):
    """Calcula una sola vez el vector de cada pregunta.

    Todas las configuraciones utilizan el mismo vector para cada consulta.
    """

    def __init__(self, embeddings: Embeddings) -> None:
        """Inicializa el generador de vectores que realiza los cálculos."""
        self._embeddings = embeddings
        self._queries: dict[str, list[float]] = {}

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Calcula los vectores de los fragmentos sin almacenarlos."""
        return self._embeddings.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        """Devuelve el vector calculado en el primer uso de la pregunta."""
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
    """Procesa y evalúa la guía con cada combinación de tamaño y solapamiento.

    Los demás parámetros proceden de ``settings``. Antes de la ingesta y la
    indexación se comprueba que cada cita aparezca en el texto del lugar
    correspondiente. Así se distinguen los errores de transcripción de las
    citas divididas entre fragmentos.

    Excepciones:
        EvaluationError: El solapamiento iguala o supera el tamaño del
            fragmento, o falta una cita en la guía.
        ConfigurationError: Falta la clave de OpenAI.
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
    """Limita la escritura de archivos al directorio ``folder``."""
    return settings.model_copy(
        update={
            "chunk_size": size,
            "chunk_overlap": overlap,
            "processed_dir": folder / "processed",
            "qdrant_dir": folder / "qdrant",
            # Al omitir la URL, se evita modificar las colecciones del
            # servidor.
            "qdrant_url": None,
        }
    )


def _ingest(settings: Settings) -> list[Chunk]:
    """Genera los fragmentos de la guía con la configuración indicada."""
    run_ingestion(settings)
    return load_chunks(settings.processed_dir / CHUNKS_FILE_NAME)


def _run_chunking(
    questions: Sequence[RetrievalQuestion],
    settings: Settings,
    dense: Embeddings,
    sparse: SparseEmbeddings,
) -> ChunkingRun:
    """Indexa la guía y evalúa los tres modos de búsqueda."""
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
    """Identifica las preguntas sin citas divididas en ninguna prueba."""
    every = {result.question.id for run in runs for result in run.results}
    split = {quote.question_id for run in runs for quote in run.split_quotes}
    return frozenset(every - split)


def chunking_table(
    runs: Sequence[ChunkingRun], *, question_ids: Set[str] | None = None
) -> pd.DataFrame:
    """Resume las métricas por configuración y modo de búsqueda.

    La columna ``Caracteres`` muestra el promedio de caracteres recuperados por
    pregunta. El filtro ``question_ids`` limita todos los cálculos a las
    preguntas seleccionadas, incluido el recuento de ``Citas partidas``. Si la
    selección queda vacía, las métricas quedan sin valor.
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
        # Si no hay preguntas, las columnas de promedios quedan vacías.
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
    """Enumera las configuraciones que dividen cada cita, una fila por cita."""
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
    """Compara cada configuración con la de referencia para cada pregunta.

    Cuenta las preguntas en las que mejora o empeora la posición del primer
    fragmento relevante y aquellas en las que aumenta o disminuye el valor de
    recall.

    Argumentos:
        baseline: Tamaño de los fragmentos y solapamiento de referencia.

    Excepciones:
        EvaluationError: La configuración de referencia no figura en ``runs``.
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
    """Genera y evalúa varias respuestas por pregunta y temperatura.

    Cada búsqueda se ejecuta una sola vez para que todas las repeticiones
    utilicen los mismos fragmentos. Los demás parámetros, incluido ``top_p``,
    proceden de ``settings``. El juez es el mismo en todas las pruebas.

    Argumentos:
        llm_factory: Crea el modelo de respuesta a partir de la configuración.
        max_workers: Número de repeticiones que se ejecutan en paralelo.

    Excepciones:
        ConfigurationError: Falta la clave de OpenAI.
        RetrievalError: No se puede realizar la búsqueda.
    """
    found = {q.question.strip(): retriever(q.question) for q in questions}
    models = {
        temperature: llm_factory(
            settings.model_copy(update={"llm_temperature": temperature})
        )
        for temperature in temperatures
    }

    def run(job: tuple[float, int]) -> TemperatureRun:
        """Ejecuta una repetición completa a la temperatura indicada."""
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
    """Resume el dictamen del juez por temperatura y repetición."""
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
    """Mide la variación entre repeticiones para cada temperatura.

    Para cada pregunta se promedia la similitud que calcula ``difflib`` entre
    los textos de todos los pares de repeticiones. El valor 1 indica que los
    textos son idénticos. Solo se comparan preguntas con respuesta en todas las
    repeticiones. Los fallos del juez se excluyen del recuento de cambios de
    dictamen.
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
    """Genera una fila por cada afirmación sin respaldo según el juez."""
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
    """Devuelve los números de las fuentes citadas en la respuesta."""
    return frozenset(source.number for source in outcome.answer.sources)


def _has_unsupported(outcome: FaithfulnessResult) -> bool | None:
    """Indica si alguna afirmación carece de respaldo.

    Devuelve ``None`` si aún no se ha evaluado la respuesta.
    """
    if outcome.claims is None:
        return None
    return any(not claim.supported for claim in outcome.claims)
