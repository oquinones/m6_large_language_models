"""Acceso a los índices de Qdrant y gestión de clientes y errores.

En modo local, cada indexación crea un índice en un subdirectorio de
``qdrant_dir``. Para publicarlo, se sustituye el archivo ``index.json``, que
identifica el subdirectorio activo y el modelo de embeddings utilizado.

En un servidor, cada indexación crea una colección con el nombre
``<colección>__<huella del modelo>_<aleatorio>``. Para publicarla, se actualiza
el alias ``<colección>`` para que apunte a ella. Los clientes que ya están
abiertos siguen este mismo procedimiento.
"""

import hashlib
import json
import os
import re
import sqlite3
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

from pydantic import TypeAdapter, ValidationError
from qdrant_client import QdrantClient

from rag_tenerife.core.config import Settings
from rag_tenerife.core.exceptions import RagTenerifeError, RetrievalError

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
CONTENT_KEY = "page_content"
METADATA_KEY = "metadata"
POINTER_FILE_NAME = "index.json"
# Archivo que bloquea ``qdrant_dir`` mientras dura una indexación local.
LOCK_FILE_NAME = "index.lock"
_FOLDER_PREFIX = "index-"
# Mensaje que indica que otro cliente de Qdrant utiliza el directorio local.
_LOCKED_MESSAGE = "already accessed"
# Longitud de la huella del modelo y del componente aleatorio del nombre.
_NAME_PART_LENGTH = 12
# Número de reintentos de apertura si se publica un índice durante la
# operación.
_ATTEMPTS = 20
# Plazo máximo e intervalo entre reintentos si Windows bloquea el archivo de
# referencia.
_BUSY_TIMEOUT_SECONDS = 5.0
_BUSY_WAIT_SECONDS = 0.002


@dataclass(frozen=True)
class IndexPointer:
    """Índice local publicado: su subcarpeta y su modelo de embeddings."""

    folder: str
    embedding_model: str


@dataclass(frozen=True)
class PublishedIndex:
    """Índice abierto y disponible para consultas."""

    client: QdrantClient
    collection: str
    # Huella del modelo de embeddings; ``None`` si no se conoce.
    model_tag: str | None

    def was_built_with(self, model: str) -> bool:
        """Indica si el índice se creó con ``model``."""
        return self.model_tag == _model_tag(model)


_POINTER_ADAPTER = TypeAdapter(IndexPointer)


@contextmanager
def open_client(
    settings: Settings, folder: Path | None = None
) -> Iterator[QdrantClient]:
    """Abre un cliente de Qdrant y lo cierra al finalizar.

    Argumentos:
        settings: Configuración con la dirección del servidor si se omite
            ``folder``.
        folder: Directorio de la instancia local de Qdrant.

    Excepciones:
        RetrievalError: No se puede abrir Qdrant. Esto puede ocurrir si otro
            proceso utiliza el directorio local.
    """
    client = _create_client(settings, folder)
    try:
        yield client
    finally:
        client.close()


@contextmanager
def open_published_index(
    settings: Settings, client: QdrantClient | None = None
) -> Iterator[PublishedIndex]:
    """Abre el índice publicado.

    Argumentos:
        settings: Nombre de la colección y ubicación de Qdrant.
        client: Cliente abierto que se trata como una conexión a un servidor y
            se mantiene abierto.

    Excepciones:
        RetrievalError: El índice no existe o no se puede abrir.
    """
    name = settings.qdrant_collection
    if client is None and not settings.qdrant_url:
        opened, pointer = _open_local_index(settings)
        try:
            if not opened.collection_exists(name):
                raise _missing_index(name)
            yield PublishedIndex(
                opened, name, _model_tag(pointer.embedding_model)
            )
        finally:
            opened.close()
        return

    context = open_client(settings) if client is None else nullcontext(client)
    with context as server:
        target = alias_target(server, name)
        if target is None:
            check_alias_name_is_free(server, name)
            raise _missing_index(name)
        tag = None
        if is_version_name(target, name):
            tag = target.removeprefix(f"{name}__")[:_NAME_PART_LENGTH]
        yield PublishedIndex(server, target, tag)


@contextmanager
def indexing_lock(root: Path) -> Iterator[None]:
    """Impide que dos procesos indexen simultáneamente en ``root``.

    El bloqueo se implementa mediante una transacción exclusiva de SQLite. El
    sistema lo libera incluso si el proceso termina de forma inesperada.

    Excepciones:
        RetrievalError: Hay otra indexación en curso o no se puede utilizar
            ``root``.
    """
    try:
        root.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(
            root / LOCK_FILE_NAME, timeout=0, isolation_level=None
        )
    except (OSError, sqlite3.Error) as error:
        raise RetrievalError(
            f"No se puede abrir Qdrant en {root}: {error}"
        ) from error
    try:
        try:
            connection.execute("BEGIN EXCLUSIVE")
        except sqlite3.Error as error:
            raise RetrievalError(
                f"No se puede bloquear {root} para indexar ({error}). Si hay "
                "otra indexación en marcha, espera a que termine."
            ) from error
        yield
    finally:
        connection.close()


def new_folder_name() -> str:
    """Nombre de la subcarpeta de un índice local nuevo."""
    return f"{_FOLDER_PREFIX}{uuid.uuid4().hex}"


def is_index_folder_name(name: str) -> bool:
    """Indica si ``name`` es una subcarpeta creada por una indexación."""
    return re.fullmatch(f"{_FOLDER_PREFIX}[0-9a-f]{{32}}", name) is not None


def read_pointer(root: Path) -> IndexPointer | None:
    """Devuelve el índice local publicado o ``None`` si no existe.

    Excepciones:
        RetrievalError: No se puede leer el archivo de referencia o su
            contenido no es válido.
    """
    path = root / POINTER_FILE_NAME
    try:
        content = _retry_if_busy(lambda: path.read_bytes())
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as error:
        raise RetrievalError(f"No se puede leer {path}: {error}") from error
    try:
        pointer = _POINTER_ADAPTER.validate_json(content)
    except ValidationError:
        pointer = None
    # La validación del nombre limita el acceso a los subdirectorios de
    # ``root``.
    if pointer is None or not is_index_folder_name(pointer.folder):
        raise RetrievalError(
            f"El fichero {path} no es válido. Vuelve a indexar con "
            "`python -m rag_tenerife.retrieval index`."
        )
    return pointer


def write_pointer(root: Path, pointer: IndexPointer) -> None:
    """Publica el índice local mediante la sustitución atómica del puntero."""
    path = root / POINTER_FILE_NAME
    temporary = root / f"{POINTER_FILE_NAME}.tmp"
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(asdict(pointer), file)
        file.flush()
        os.fsync(file.fileno())
    _retry_if_busy(lambda: temporary.replace(path))


@contextmanager
def qdrant_errors(action: str) -> Iterator[None]:
    """Convierte los fallos de Qdrant en ``RetrievalError``."""
    try:
        yield
    except RagTenerifeError:
        raise
    except Exception as error:
        raise RetrievalError(f"No se ha podido {action}: {error}") from error


def new_version_name(alias: str, model: str) -> str:
    """Nombre de una colección nueva del índice ``alias``."""
    suffix = uuid.uuid4().hex[:_NAME_PART_LENGTH]
    return f"{alias}__{_model_tag(model)}_{suffix}"


def is_version_name(name: str, alias: str) -> bool:
    """Indica si ``name`` es una colección creada para el índice ``alias``."""
    part = f"[0-9a-f]{{{_NAME_PART_LENGTH}}}"
    return re.fullmatch(f"{re.escape(alias)}__{part}_{part}", name) is not None


def check_alias_name_is_free(client: QdrantClient, alias: str) -> None:
    """Comprueba que el alias del índice no coincida con una colección.

    Excepciones:
        RetrievalError: Ya existe una colección con el nombre ``alias``.
    """
    names = {item.name for item in client.get_collections().collections}
    if alias in names:
        raise RetrievalError(
            f"Qdrant ya tiene una colección llamada {alias!r}, que es el "
            "nombre que necesita el alias del índice. Bórrala o cambia "
            "QDRANT_COLLECTION."
        )


def alias_target(client: QdrantClient, alias: str) -> str | None:
    """Colección a la que apunta ``alias``, o ``None`` si no existe."""
    for item in client.get_aliases().aliases:
        if item.alias_name == alias:
            return item.collection_name
    return None


def _open_local_index(
    settings: Settings,
) -> tuple[QdrantClient, IndexPointer]:
    """Abre el subdirectorio del índice publicado.

    Si se publica otro índice durante la apertura, es posible que ya se esté
    eliminando el directorio anterior. En ese caso, se abre el nuevo.
    """
    name = settings.qdrant_collection
    root = settings.qdrant_dir
    pointer = read_pointer(root)
    for _ in range(_ATTEMPTS):
        if pointer is None:
            raise _missing_index(name)
        folder = root / pointer.folder
        client, failure = None, None
        # Al intentar abrir un directorio inexistente, se crearía uno vacío.
        if folder.is_dir():
            try:
                client = _create_client(settings, folder)
            except RetrievalError as error:
                failure = error
        latest = read_pointer(root)
        if latest == pointer:
            if client is not None:
                return client, pointer
            raise failure or _missing_index(name)
        if client is not None:
            client.close()
        pointer = latest
    raise RetrievalError(
        f"El índice {name!r} no deja de cambiar; vuelve a intentarlo."
    )


def _missing_index(name: str) -> RetrievalError:
    """Error que indica que el índice solicitado no existe."""
    return RetrievalError(
        f"No existe el índice {name!r}. Créalo con "
        "`python -m rag_tenerife.retrieval index`."
    )


def _retry_if_busy[T](action: Callable[[], T]) -> T:
    """Reintenta la operación si Windows mantiene el archivo bloqueado.

    Windows impide sustituir un archivo mientras otro proceso lo lee.
    """
    deadline = time.monotonic() + _BUSY_TIMEOUT_SECONDS
    while True:
        try:
            return action()
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(_BUSY_WAIT_SECONDS)


def _model_tag(model: str) -> str:
    """Genera una huella del modelo válida para el nombre de una colección."""
    return hashlib.sha256(model.encode()).hexdigest()[:_NAME_PART_LENGTH]


def _create_client(settings: Settings, folder: Path | None) -> QdrantClient:
    """Abre la carpeta local ``folder`` o el servidor de ``qdrant_url``."""
    location = settings.qdrant_url if folder is None else str(folder)
    try:
        if folder is None:
            return QdrantClient(url=location)
        return QdrantClient(path=location)
    except Exception as error:
        if _LOCKED_MESSAGE in str(error):
            raise RetrievalError(
                f"El índice de {location} está en uso por otro proceso. "
                "Ciérralo (o usa un servidor Qdrant con QDRANT_URL) y vuelve "
                "a intentarlo."
            ) from error
        raise RetrievalError(
            f"No se puede abrir Qdrant en {location}: {error}"
        ) from error
