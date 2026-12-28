"""Genera ``chunks.jsonl`` y los archivos de imagen a partir de la guía."""

import json
import logging
import re
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

import yaml

from rag_tenerife.core.config import Settings
from rag_tenerife.core.exceptions import ConfigurationError, IngestionError
from rag_tenerife.ingestion.chunking import IMAGES_DIR_NAME, chunk_sections
from rag_tenerife.ingestion.extraction import extract_items
from rag_tenerife.ingestion.models import Chunk, ImageItem, IngestionSummary
from rag_tenerife.ingestion.sections import build_sections, find_outline
from rag_tenerife.ingestion.structure import check_outline, load_structure

CHUNKS_FILE_NAME = "chunks.jsonl"
EXCLUDED_KEY = "excluded_sha256"
# Solo se eliminan archivos cuyos nombres siguen el patrón de las imágenes
# generadas durante la ingesta.
_GENERATED_IMAGE = re.compile(
    r"p\d{2,}_\d+\.(?:png|jpe?g|jpx|jb2|jxr|tiff?|bmp|gif)"
)

logger = logging.getLogger(__name__)


def run_ingestion(settings: Settings) -> IngestionSummary:
    """Extrae, divide y guarda el contenido de la guía.

    Si el archivo ``<nombre del PDF>.sections.yaml`` se encuentra junto al PDF,
    las zonas y los lugares detectados deben coincidir exactamente con los que
    enumera.

    Los resultados se generan en un directorio temporal y luego se trasladan a
    su destino. Si alguna etapa falla, se conservan los resultados anteriores.

    Argumentos:
        settings: Rutas y parámetros de fragmentación.

    Devuelve:
        Número de fragmentos, número de imágenes y lista de lugares detectados.

    Excepciones:
        IngestionError: No se puede leer el PDF, identificar secciones, validar
            la estructura o guardar los resultados.
        ConfigurationError: La lista de imágenes excluidas o el archivo de
            estructura contiene errores.
    """
    excluded = load_excluded_images(settings.excluded_images_path)
    structure_path = settings.pdf_path.with_name(
        f"{settings.pdf_path.stem}.sections.yaml"
    )
    expected = load_structure(structure_path)
    items = [
        item
        for item in extract_items(settings.pdf_path)
        if not (isinstance(item, ImageItem) and item.sha256 in excluded)
    ]
    sections = build_sections(items)
    if not sections:
        raise IngestionError(
            "No se ha reconocido ninguna sección de lugares en el PDF: "
            f"{settings.pdf_path}"
        )
    if expected is not None:
        check_outline(find_outline(items), expected, structure_path)
    chunks = chunk_sections(
        sections, settings.chunk_size, settings.chunk_overlap
    )

    images = [item for item in items if isinstance(item, ImageItem)]
    _save_output(settings.processed_dir, images, chunks)

    return IngestionSummary(
        chunks=len(chunks),
        images=len(images),
        places=tuple(section.place for section in sections),
    )


def load_excluded_images(path: Path) -> frozenset[str]:
    """Devuelve las huellas SHA-256 de las imágenes que se deben excluir.

    Argumentos:
        path: Archivo YAML con una lista en la clave ``excluded_sha256``.

    Devuelve:
        Huellas en minúsculas o un conjunto vacío si el archivo no existe.

    Excepciones:
        ConfigurationError: No se puede leer el archivo o su estructura es
            incorrecta.
    """
    if not path.exists():
        logger.warning("No existe la lista de imágenes excluidas: %s", path)
        return frozenset()
    try:
        content = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise ConfigurationError(
            f"No se puede leer la lista de imágenes excluidas {path}: {error}"
        ) from error

    if content is None:
        return frozenset()
    hashes = content.get(EXCLUDED_KEY) if isinstance(content, dict) else None
    if not isinstance(hashes, list) or not all(
        isinstance(value, str) for value in hashes
    ):
        raise ConfigurationError(
            f"La lista de imágenes excluidas {path} debe tener la clave "
            f"'{EXCLUDED_KEY}' con una lista de huellas SHA-256."
        )
    return frozenset(value.strip().lower() for value in hashes)


def _save_output(
    processed_dir: Path, images: list[ImageItem], chunks: list[Chunk]
) -> None:
    """Genera la salida en una carpeta temporal y la mueve a su destino.

    Las imágenes obsoletas se borran solo cuando la nueva salida se encuentra
    en el directorio de destino.

    Excepciones:
        IngestionError: La salida no se puede escribir o mover a su destino.
    """
    folder = processed_dir / IMAGES_DIR_NAME
    try:
        processed_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".ingestion-", dir=processed_dir, ignore_cleanup_errors=True
        ) as temporary:
            staging = Path(temporary)
            for image in images:
                (staging / image.name).write_bytes(image.data)
            _write_chunks(staging / CHUNKS_FILE_NAME, chunks)

            folder.mkdir(exist_ok=True)
            moves = [
                (staging / image.name, folder / image.name) for image in images
            ]
            moves.append(
                (staging / CHUNKS_FILE_NAME, processed_dir / CHUNKS_FILE_NAME)
            )
            _replace_files(processed_dir, moves)
    except OSError as error:
        raise IngestionError(
            f"No se puede guardar el resultado en {processed_dir}: {error}"
        ) from error
    _delete_stale_images(folder, images)


def _replace_files(
    processed_dir: Path, moves: list[tuple[Path, Path]]
) -> None:
    """Traslada todos los archivos nuevos a sus destinos en una sola operación.

    Antes de sobrescribir los archivos, se crean copias de seguridad. Si falla
    el traslado, se intenta restaurar el contenido anterior y eliminar los
    archivos nuevos que no existían previamente.

    Argumentos:
        processed_dir: Directorio de las copias de seguridad.
        moves: Pares de archivos de origen y destino. Cada destino debe ser
            único.

    Excepciones:
        OSError: No se pudo copiar o trasladar un archivo. Se conserva el
            estado anterior.
        IngestionError: Falló el traslado y no se pudieron restaurar los
            resultados anteriores. Se conservan las copias de seguridad.
    """
    backup = Path(tempfile.mkdtemp(prefix=".backup-", dir=processed_dir))
    try:
        for _, target in moves:
            if target.exists():
                shutil.copyfile(target, backup / target.name)
        for source, target in moves:
            source.replace(target)
    except BaseException as error:
        # Para evitar resultados parciales tras una interrupción, se comprueba
        # en el disco qué archivos se sustituyeron. La interrupción podría
        # ocurrir entre el traslado de un archivo y el registro de la
        # operación.
        replaced = [target for source, target in moves if not source.exists()]
        failed = _restore_files(replaced, backup)
        if failed:
            names = ", ".join(str(path) for path in failed)
            raise IngestionError(
                f"No se ha podido guardar el resultado en {processed_dir} "
                f"({error}) ni restaurar el anterior. Las copias de la salida "
                f"anterior se conservan en {backup}. Sin restaurar: {names}"
            ) from error
        _remove_backup(backup)
        raise
    _remove_backup(backup)


def _restore_files(replaced: list[Path], backup: Path) -> list[Path]:
    """Revierte los cambios e identifica los que no se pudieron deshacer."""
    failed = []
    for target in replaced:
        previous = backup / target.name
        try:
            if previous.exists():
                previous.replace(target)
            else:
                target.unlink()
        except OSError:
            failed.append(target)
    return failed


def _remove_backup(backup: Path) -> None:
    """Elimina las copias anteriores sin propagar errores."""
    try:
        shutil.rmtree(backup)
    except OSError as error:
        logger.warning(
            "No se puede borrar la copia temporal %s: %s", backup, error
        )


def _write_chunks(path: Path, chunks: list[Chunk]) -> None:
    """Escribe el archivo de fragmentos, un objeto JSON por línea."""
    lines = [json.dumps(asdict(c), ensure_ascii=False) for c in chunks]
    path.write_text(
        "".join(f"{line}\n" for line in lines), encoding="utf-8", newline="\n"
    )


def _delete_stale_images(folder: Path, images: list[ImageItem]) -> None:
    """Elimina las imágenes que la última ejecución dejó de generar.

    Como los resultados nuevos ya están disponibles, los errores de eliminación
    solo se registran.
    """
    current = {image.name for image in images}
    try:
        paths = list(folder.iterdir())
    except OSError as error:
        logger.warning(
            "No se pueden buscar imágenes obsoletas en %s: %s", folder, error
        )
        return
    for path in paths:
        if path.name not in current and _GENERATED_IMAGE.fullmatch(path.name):
            try:
                path.unlink()
            except OSError as error:
                logger.warning(
                    "No se puede borrar la imagen obsoleta %s: %s", path, error
                )
