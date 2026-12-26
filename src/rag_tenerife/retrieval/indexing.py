"""Indexa en Qdrant los fragmentos que ha generado la ingesta."""

import json
import logging
import shutil
import uuid
from contextlib import nullcontext
from dataclasses import asdict, fields
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_qdrant.sparse_embeddings import SparseEmbeddings, SparseVector
from pydantic import TypeAdapter, ValidationError
from qdrant_client import QdrantClient, models

from rag_tenerife.core.config import Settings
from rag_tenerife.core.exceptions import RetrievalError
from rag_tenerife.ingestion.models import Chunk
from rag_tenerife.ingestion.pipeline import CHUNKS_FILE_NAME
from rag_tenerife.retrieval.embeddings import (
    create_dense_embeddings,
    create_sparse_embeddings,
)
from rag_tenerife.retrieval.models import IndexSummary
from rag_tenerife.retrieval.store import (
    CONTENT_KEY,
    DENSE_VECTOR_NAME,
    METADATA_KEY,
    SPARSE_VECTOR_NAME,
    IndexPointer,
    alias_target,
    check_alias_name_is_free,
    indexing_lock,
    is_index_folder_name,
    is_version_name,
    new_folder_name,
    new_version_name,
    open_client,
    qdrant_errors,
    write_pointer,
)

# Espacio de nombres fijo de los identificadores de punto; no cambiar.
_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "rag-tenerife/chunks")
_CHUNK_ADAPTER = TypeAdapter(Chunk)
_CHUNK_FIELDS = frozenset(item.name for item in fields(Chunk))

logger = logging.getLogger(__name__)


def index_chunks(
    settings: Settings,
    *,
    client: QdrantClient | None = None,
    dense_embeddings: Embeddings | None = None,
    sparse_embeddings: SparseEmbeddings | None = None,
) -> IndexSummary:
    """Publica un índice con exactamente los fragmentos de ``chunks.jsonl``.

    Todos los embeddings se calculan antes de abrir Qdrant. Los puntos se
    escriben en un sitio nuevo (una subcarpeta de ``qdrant_dir`` en local, una
    colección en un servidor) y solo cuando está completo se publica: un
    fallo, una interrupción o la muerte del proceso anteriores dejan el índice
    anterior como estaba. Después se borra lo que ya no se usa. Cada fragmento
    tiene siempre el mismo identificador.

    Argumentos:
        settings: Rutas, colección y modelo de embeddings.
        client: Cliente de Qdrant ya abierto; se usa como un servidor y no se
            cierra. Por defecto se abre lo que indiquen los ajustes.
        dense_embeddings: Embeddings densos; por defecto los de OpenAI.
        sparse_embeddings: Embeddings dispersos; por defecto BM25.

    Devuelve:
        Número de fragmentos indexados y colección.

    Lanza:
        RetrievalError: Falta ``chunks.jsonl`` o no es válido, fallan los
            embeddings, hay otra indexación local en marcha o no se puede
            escribir en Qdrant.
        ConfigurationError: No hay clave de OpenAI.
    """
    chunks = load_chunks(settings.processed_dir / CHUNKS_FILE_NAME)
    if dense_embeddings is None:
        dense_embeddings = create_dense_embeddings(settings)
    if sparse_embeddings is None:
        sparse_embeddings = create_sparse_embeddings()
    points = _build_points(chunks, dense_embeddings, sparse_embeddings)

    name = settings.qdrant_collection
    with qdrant_errors(f"escribir el índice {name!r}"):
        if client is None and not settings.qdrant_url:
            _index_locally(settings, points)
        else:
            context = (
                open_client(settings)
                if client is None
                else nullcontext(client)
            )
            with context as server:
                _index_on_server(
                    server, name, settings.embedding_model, points
                )

    return IndexSummary(chunks=len(points), collection=name)


def load_chunks(path: Path) -> list[Chunk]:
    """Lee el fichero de fragmentos, un objeto JSON por línea.

    Lanza:
        RetrievalError: El fichero no existe, no se puede leer, está vacío o
            alguna línea no es un fragmento válido o repite identificador.
    """
    if not path.is_file():
        raise RetrievalError(
            f"No existe {path}. Genera los fragmentos con "
            "`python -m rag_tenerife.ingestion`."
        )
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise RetrievalError(f"No se puede leer {path}: {error}") from error

    chunks: list[Chunk] = []
    seen: set[str] = set()
    # No ``splitlines``: el texto puede llevar separadores de línea Unicode.
    for number, line in enumerate(content.split("\n"), start=1):
        if not line.strip():
            continue
        chunk = _parse_chunk(line, f"{path}, línea {number}")
        if chunk.chunk_id in seen:
            raise RetrievalError(
                f"{path}, línea {number}: identificador repetido "
                f"{chunk.chunk_id!r}."
            )
        seen.add(chunk.chunk_id)
        chunks.append(chunk)
    if not chunks:
        raise RetrievalError(f"El fichero de fragmentos está vacío: {path}")
    return chunks


def _parse_chunk(line: str, where: str) -> Chunk:
    """Convierte una línea del fichero en un fragmento."""
    try:
        data = json.loads(line)
        if not isinstance(data, dict) or set(data) != _CHUNK_FIELDS:
            expected = ", ".join(sorted(_CHUNK_FIELDS))
            raise RetrievalError(
                f"{where}: se esperaba un objeto con las claves {expected}."
            )
        chunk = _CHUNK_ADAPTER.validate_python(data)
    except (json.JSONDecodeError, ValidationError) as error:
        raise RetrievalError(f"{where}: fragmento no válido. {error}") from (
            error
        )
    if not chunk.chunk_id.strip() or not chunk.text.strip():
        raise RetrievalError(f"{where}: fragmento sin identificador o texto.")
    return chunk


def _build_points(
    chunks: list[Chunk], dense: Embeddings, sparse: SparseEmbeddings
) -> list[models.PointStruct]:
    """Calcula los dos vectores de cada fragmento y forma los puntos."""
    texts = [chunk.text for chunk in chunks]
    try:
        dense_vectors: list[list[float]] = dense.embed_documents(texts)
        sparse_vectors: list[SparseVector] = sparse.embed_documents(texts)
    except Exception as error:
        # Solo el tipo y sin encadenar: el mensaje de OpenAI puede repetir
        # parte de la clave y saldría en la traza.
        raise RetrievalError(
            "No se han podido calcular los embeddings "
            f"({type(error).__name__}). Revisa la clave, la conexión y la "
            "cuota de OpenAI. El índice no se ha modificado."
        ) from None
    if not len(dense_vectors) == len(sparse_vectors) == len(chunks):
        raise RetrievalError(
            "Los embeddings no corresponden a los fragmentos. El índice no "
            "se ha modificado."
        )

    points = []
    for chunk, dense_vector, sparse_vector in zip(
        chunks, dense_vectors, sparse_vectors, strict=True
    ):
        metadata = asdict(chunk)
        text = metadata.pop("text")
        points.append(
            models.PointStruct(
                id=str(uuid.uuid5(_ID_NAMESPACE, chunk.chunk_id)),
                vector={
                    DENSE_VECTOR_NAME: dense_vector,
                    SPARSE_VECTOR_NAME: models.SparseVector(
                        indices=sparse_vector.indices,
                        values=sparse_vector.values,
                    ),
                },
                payload={CONTENT_KEY: text, METADATA_KEY: metadata},
            )
        )
    return points


def _index_locally(
    settings: Settings, points: list[models.PointStruct]
) -> None:
    """Construye un Qdrant nuevo en su subcarpeta y lo publica."""
    root = settings.qdrant_dir
    with indexing_lock(root):
        folder = root / new_folder_name()
        try:
            with open_client(settings, folder) as qdrant:
                _write_collection(qdrant, settings.qdrant_collection, points)
        except BaseException:
            _remove_folder(folder)
            raise
        # Si falla la publicación no se borra ``folder``: lo hará la
        # siguiente indexación.
        write_pointer(
            root, IndexPointer(folder.name, settings.embedding_model)
        )
        _remove_old_folders(root, keep=folder.name)


def _index_on_server(
    client: QdrantClient,
    alias: str,
    model: str,
    points: list[models.PointStruct],
) -> None:
    """Crea una colección nueva y hace que el alias apunte a ella."""
    check_alias_name_is_free(client, alias)
    target = new_version_name(alias, model)
    try:
        _write_collection(client, target, points)
    except BaseException:
        _delete_collection(client, target)
        raise
    # Si falla la publicación no se borra ``target``: no se sabe si el alias
    # ha llegado a cambiar.
    replaced = alias_target(client, alias)
    _publish(client, alias, target, replaced)
    # Solo se borra la que se acaba de sustituir: cualquier otra puede ser la
    # que está construyendo otra indexación.
    if replaced is not None and is_version_name(replaced, alias):
        _delete_replaced(client, alias, replaced)


def _write_collection(
    client: QdrantClient, name: str, points: list[models.PointStruct]
) -> None:
    """Crea la colección con los dos vectores y guarda los puntos."""
    client.create_collection(
        collection_name=name,
        vectors_config={
            DENSE_VECTOR_NAME: models.VectorParams(
                size=len(points[0].vector[DENSE_VECTOR_NAME]),
                distance=models.Distance.COSINE,
            )
        },
        # Sin el modificador IDF las palabras comunes pesan como las raras.
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: models.SparseVectorParams(
                modifier=models.Modifier.IDF
            )
        },
    )
    client.upsert(collection_name=name, points=points, wait=True)


def _publish(
    client: QdrantClient, alias: str, target: str, replaced: str | None
) -> None:
    """Hace que el alias ``alias`` apunte a ``target`` en un solo paso."""
    operations: list[models.AliasOperations] = []
    if replaced is not None:
        operations.append(
            models.DeleteAliasOperation(
                delete_alias=models.DeleteAlias(alias_name=alias)
            )
        )
    operations.append(
        models.CreateAliasOperation(
            create_alias=models.CreateAlias(
                collection_name=target, alias_name=alias
            )
        )
    )
    client.update_collection_aliases(change_aliases_operations=operations)


def _delete_replaced(client: QdrantClient, alias: str, name: str) -> None:
    """Borra la colección sustituida, salvo que el alias apunte a ella."""
    try:
        if alias_target(client, alias) == name:
            return
    except Exception as error:
        logger.warning(
            "No se ha podido borrar la colección %r: %s", name, error
        )
        return
    _delete_collection(client, name)


def _delete_collection(client: QdrantClient, name: str) -> None:
    """Borra una colección; si no puede, solo avisa."""
    try:
        client.delete_collection(name)
    except Exception as error:
        logger.warning(
            "No se ha podido borrar la colección %r: %s", name, error
        )


def _remove_old_folders(root: Path, keep: str) -> None:
    """Borra las subcarpetas de índices anteriores; no toca nada más."""
    try:
        for path in root.iterdir():
            if (
                path.name != keep
                and is_index_folder_name(path.name)
                and path.is_dir()
                and not path.is_symlink()
                and not path.is_junction()
            ):
                _remove_folder(path)
    except OSError as error:
        logger.warning(
            "No se han podido borrar los índices antiguos de %s: %s",
            root,
            error,
        )


def _remove_folder(folder: Path) -> None:
    """Borra la subcarpeta de un índice; si no puede, solo avisa."""
    try:
        shutil.rmtree(folder)
    except FileNotFoundError:
        pass
    except OSError as error:
        logger.warning(
            "No se ha podido borrar %s; se intentará en la siguiente "
            "indexación: %s",
            folder,
            error,
        )
