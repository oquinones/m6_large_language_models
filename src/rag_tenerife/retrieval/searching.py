"""Recupera de Qdrant los fragmentos relacionados con una pregunta."""

from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_qdrant.sparse_embeddings import SparseEmbeddings
from pydantic import TypeAdapter
from qdrant_client import QdrantClient, models

from rag_tenerife.core.config import Settings
from rag_tenerife.core.exceptions import RetrievalError
from rag_tenerife.ingestion.models import Chunk
from rag_tenerife.retrieval.embeddings import (
    create_dense_embeddings,
    create_sparse_embeddings,
)
from rag_tenerife.retrieval.models import SearchMode, SearchResult
from rag_tenerife.retrieval.store import (
    CONTENT_KEY,
    DENSE_VECTOR_NAME,
    METADATA_KEY,
    SPARSE_VECTOR_NAME,
    PublishedIndex,
    open_published_index,
    qdrant_errors,
)

# Número mínimo de candidatos que se solicitan por vector para la fusión.
_MIN_FUSION_CANDIDATES = 20
_CHUNK_ADAPTER = TypeAdapter(Chunk)


def search(
    question: str,
    settings: Settings,
    *,
    mode: SearchMode | str = SearchMode.HYBRID,
    k: int | None = None,
    client: QdrantClient | None = None,
    dense_embeddings: Embeddings | None = None,
    sparse_embeddings: SparseEmbeddings | None = None,
) -> list[SearchResult]:
    """Devuelve los fragmentos en orden decreciente de relevancia.

    Si la publicación de un índice nuevo elimina la colección consultada
    durante la búsqueda, la consulta se repite una vez en el índice nuevo.

    Argumentos:
        question: Pregunta o texto de la consulta.
        settings: Colección, número de resultados y modelo de embeddings.
        mode: Modo de búsqueda. El modo ``hybrid`` combina los resultados de
            ``dense`` y ``sparse`` mediante RRF. El modo ``sparse`` funciona
            sin OpenAI ni clave de API.
        k: Número máximo de resultados. El valor predeterminado es
            ``retrieval_top_k``.
        client: Cliente de Qdrant abierto. Se trata como una conexión a un
            servidor y se mantiene abierto. Si se omite, se utiliza la
            configuración del proyecto.
        dense_embeddings: Generador de vectores densos. Por defecto, se utiliza
            OpenAI.
        sparse_embeddings: Generador de vectores dispersos. Por defecto, se
            utiliza BM25.

    Excepciones:
        RetrievalError: La pregunta, el modo o ``k`` no son válidos, falta el
            índice o falla el cálculo de vectores o la consulta. También se
            produce si el modelo de embeddings difiere del utilizado al
            indexar, salvo en el modo ``sparse``.
        ConfigurationError: La búsqueda requiere OpenAI y falta la clave de
            API.
    """
    try:
        mode = SearchMode(mode)
    except ValueError as error:
        raise RetrievalError(f"Modo de búsqueda desconocido: {mode}") from (
            error
        )
    limit = settings.retrieval_top_k if k is None else k
    if limit < 1:
        raise RetrievalError("El número de resultados (k) debe ser 1 o más.")
    if not question.strip():
        raise RetrievalError("La pregunta está vacía.")

    if mode != SearchMode.SPARSE and dense_embeddings is None:
        dense_embeddings = create_dense_embeddings(settings)
    if mode != SearchMode.DENSE and sparse_embeddings is None:
        sparse_embeddings = create_sparse_embeddings()

    name = settings.qdrant_collection
    with (
        qdrant_errors(f"consultar el índice {name!r}"),
        open_published_index(settings, client) as index,
    ):
        _check_model(index, mode, settings)
        vectors = _embed_question(
            question, mode, dense_embeddings, sparse_embeddings
        )
        with qdrant_errors(
            f"buscar en el índice {name!r} (si has cambiado de modelo de "
            "embeddings, vuelve a indexar)"
        ):
            try:
                points = _query(index, vectors, limit)
            except Exception:
                if not _was_deleted(index):
                    raise
                # Se vuelve a resolver el alias porque se ha publicado otro
                # índice.
                with open_published_index(settings, index.client) as latest:
                    _check_model(latest, mode, settings)
                    points = _query(latest, vectors, limit)
            return [_to_result(point) for point in points]


def _check_model(
    index: PublishedIndex, mode: SearchMode, settings: Settings
) -> None:
    """Verifica el modelo de embeddings si el modo elegido lo requiere."""
    if mode != SearchMode.SPARSE and not index.was_built_with(
        settings.embedding_model
    ):
        raise RetrievalError(
            f"El índice {settings.qdrant_collection!r} se creó con otro "
            f"modelo de embeddings, no con {settings.embedding_model!r}. "
            "Vuelve a indexar con `python -m rag_tenerife.retrieval index`."
        )


def _query(
    index: PublishedIndex, vectors: dict[str, Any], limit: int
) -> list[models.ScoredPoint]:
    """Consulta la colección del índice."""
    return index.client.query_points(
        collection_name=index.collection,
        limit=limit,
        with_payload=True,
        **_query_arguments(vectors, limit),
    ).points


def _was_deleted(index: PublishedIndex) -> bool:
    """Indica si la colección del índice ya no existe."""
    try:
        return not index.client.collection_exists(index.collection)
    except Exception:
        # Si no se puede verificar la existencia de la colección, se informa
        # del error de consulta.
        return False


def _embed_question(
    question: str,
    mode: SearchMode,
    dense: Embeddings | None,
    sparse: SparseEmbeddings | None,
) -> dict[str, Any]:
    """Calcula los vectores de consulta que requiere el modo elegido."""
    vectors: dict[str, Any] = {}
    try:
        if mode != SearchMode.SPARSE:
            vectors[DENSE_VECTOR_NAME] = dense.embed_query(question)
        if mode != SearchMode.DENSE:
            vector = sparse.embed_query(question)
            vectors[SPARSE_VECTOR_NAME] = models.SparseVector(
                indices=vector.indices, values=vector.values
            )
    except Exception as error:
        # Solo se registra el tipo de error, sin encadenar la excepción
        # original. El mensaje de OpenAI podría exponer parte de la clave en la
        # traza.
        raise RetrievalError(
            "No se ha podido calcular el embedding de la pregunta "
            f"({type(error).__name__}). Revisa la clave, la conexión y la "
            "cuota de OpenAI."
        ) from None
    return vectors


def _query_arguments(vectors: dict[str, Any], limit: int) -> dict[str, Any]:
    """Construye la consulta con un vector o con la fusión RRF de varios."""
    if len(vectors) == 1:
        ((name, vector),) = vectors.items()
        return {"query": vector, "using": name}
    candidates = max(limit * 4, _MIN_FUSION_CANDIDATES)
    return {
        "prefetch": [
            models.Prefetch(query=vector, using=name, limit=candidates)
            for name, vector in vectors.items()
        ],
        "query": models.FusionQuery(fusion=models.Fusion.RRF),
    }


def _to_result(point: models.ScoredPoint) -> SearchResult:
    """Reconstruye el fragmento guardado en un punto."""
    payload = point.payload or {}
    chunk = _CHUNK_ADAPTER.validate_python(
        {**payload[METADATA_KEY], "text": payload[CONTENT_KEY]}
    )
    return SearchResult(chunk=chunk, score=point.score)
