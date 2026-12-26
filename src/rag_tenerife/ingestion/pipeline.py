"""Convierte la guía en ``chunks.jsonl`` y sus ficheros de imagen."""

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
# Nombres que la ingesta da a las imágenes; otros ficheros nunca se borran.
_GENERATED_IMAGE = re.compile(
    r"p\d{2,}_\d+\.(?:png|jpe?g|jpx|jb2|jxr|tiff?|bmp|gif)"
)

logger = logging.getLogger(__name__)


def run_ingestion(settings: Settings) -> IngestionSummary:
    """Extrae, fragmenta y guarda la guía.

    Si junto al PDF hay un fichero ``<nombre del PDF>.sections.yaml``, las
    zonas y los lugares encontrados deben ser exactamente los que enumera.

    La salida se genera en una carpeta temporal y solo después se mueve a su
    destino. Un fallo al generarla o moverla deja la anterior como estaba.

    Argumentos:
        settings: Rutas y parámetros de fragmentación.

    Devuelve:
        Número de fragmentos y de imágenes, y los lugares encontrados.

    Lanza:
        IngestionError: El PDF no se puede leer, no tiene ninguna sección o
            no tiene la estructura esperada, o no se puede escribir la salida.
        ConfigurationError: La lista de imágenes excluidas o el fichero con
            la estructura esperada no es válido.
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
    """Devuelve los SHA-256 de las imágenes que hay que descartar.

    Argumentos:
        path: Fichero YAML con una lista bajo ``excluded_sha256``.

    Devuelve:
        Huellas en minúsculas; ninguna si el fichero no existe.

    Lanza:
        ConfigurationError: El fichero no se puede leer o tiene otra forma.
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

    Las imágenes obsoletas se borran solo cuando la nueva salida ya está en
    su sitio.

    Lanza:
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
    """Mueve cada fichero nuevo sobre su destino, todos o ninguno.

    Primero se copian los ficheros que se van a sobrescribir. Si un
    movimiento falla, los destinos ya reemplazados recuperan su contenido
    anterior y los que no existían se eliminan.

    Argumentos:
        processed_dir: Carpeta donde se hacen las copias.
        moves: Pares de fichero nuevo y destino. Los nombres de destino deben
            ser únicos.

    Lanza:
        OSError: No se puede copiar o mover un fichero; no ha cambiado nada.
        IngestionError: Un movimiento ha fallado y no se ha podido restaurar
            la salida anterior; las copias se conservan.
    """
    backup = Path(tempfile.mkdtemp(prefix=".backup-", dir=processed_dir))
    try:
        for _, target in moves:
            if target.exists():
                shutil.copyfile(target, backup / target.name)
        for source, target in moves:
            source.replace(target)
    except BaseException as error:
        # También ante interrupciones: no debe quedar una salida a medias.
        # Lo sustituido se deduce del disco, porque una interrupción puede
        # llegar justo después de mover un fichero y antes de anotarlo.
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
    """Deshace los reemplazos y devuelve los que no se han podido deshacer."""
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
    """Borra las copias de la salida anterior; fallar no es un error."""
    try:
        shutil.rmtree(backup)
    except OSError as error:
        logger.warning(
            "No se puede borrar la copia temporal %s: %s", backup, error
        )


def _write_chunks(path: Path, chunks: list[Chunk]) -> None:
    """Escribe el fichero de fragmentos, un objeto JSON por línea."""
    lines = [json.dumps(asdict(c), ensure_ascii=False) for c in chunks]
    path.write_text(
        "".join(f"{line}\n" for line in lines), encoding="utf-8", newline="\n"
    )


def _delete_stale_images(folder: Path, images: list[ImageItem]) -> None:
    """Borra las imágenes de ejecuciones anteriores que ya no se generan.

    La nueva salida ya está en su sitio, así que los fallos solo se registran.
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
