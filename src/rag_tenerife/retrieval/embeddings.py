"""Modelos de embeddings densos (OpenAI) y dispersos (BM25)."""

import logging

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import FastEmbedSparse
from langchain_qdrant.sparse_embeddings import SparseEmbeddings

from rag_tenerife.core.config import Settings
from rag_tenerife.core.exceptions import ConfigurationError, RetrievalError

SPARSE_MODEL_NAME = "Qdrant/bm25"
SPARSE_LANGUAGE = "spanish"
# El tiempo de espera máximo por solicitud a OpenAI evita que una búsqueda
# bloquee indefinidamente el índice local para las demás sesiones.
REQUEST_TIMEOUT_SECONDS = 15

logger = logging.getLogger(__name__)


def create_dense_embeddings(settings: Settings) -> Embeddings:
    """Devuelve el cliente de embeddings de OpenAI.

    Excepciones:
        ConfigurationError: Falta la clave de API.
    """
    if settings.openai_api_key is None:
        raise ConfigurationError(
            "Falta la clave de OpenAI: define OPENAI_API_KEY en el fichero "
            ".env o en el entorno. Sin ella solo se puede buscar en modo "
            "sparse sobre un índice ya creado."
        )
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )


def create_sparse_embeddings() -> SparseEmbeddings:
    """Devuelve el modelo BM25 en español.

    En el primer uso, descarga de Hugging Face la lista de palabras vacías y la
    guarda en la caché de fastembed.

    Excepciones:
        RetrievalError: No se puede descargar o cargar el modelo.
    """
    logger.info(
        "Cargando el modelo %s (la primera vez se descarga).",
        SPARSE_MODEL_NAME,
    )
    try:
        return FastEmbedSparse(
            model_name=SPARSE_MODEL_NAME, language=SPARSE_LANGUAGE
        )
    except Exception as error:
        raise RetrievalError(
            f"No se puede cargar el modelo {SPARSE_MODEL_NAME}; la primera "
            f"vez hace falta conexión para descargarlo ({error})."
        ) from error
