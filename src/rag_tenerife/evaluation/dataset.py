"""Preguntas fijas de la evaluación y fragmentos relevantes de cada una."""

from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)

from rag_tenerife.core.exceptions import RagTenerifeError
from rag_tenerife.ingestion.models import Chunk

DATASET_PATH = Path(__file__).with_name("questions.yaml")


class EvaluationError(RagTenerifeError):
    """Las preguntas de evaluación no son válidas o no casan con la guía."""


class Category(StrEnum):
    """Forma de preguntar en las pruebas de recuperación."""

    PLACE = "lugar"
    PARAPHRASE = "parafrasis"
    TERMS = "terminos"
    FACTS = "datos"


class QuestionKind(StrEnum):
    """Lo que pone a prueba una pregunta de fidelidad."""

    ANSWERABLE = "answerable"
    UNANSWERABLE = "unanswerable"
    FALSE_PREMISE = "false_premise"


class _Entry(BaseModel):
    """Base de las entradas del fichero: sin campos desconocidos."""

    model_config = ConfigDict(extra="forbid", frozen=True)


# Cita literal de la guía; vacía o en blanco estaría en cualquier fragmento.
Quote = Annotated[str, Field(pattern=r"\S")]


class PlacedQuote(_Entry):
    """Dato que está en un lugar distinto del principal de la pregunta."""

    place: str
    text: Quote


class RetrievalQuestion(_Entry):
    """Pregunta con los datos que deben aparecer en lo recuperado.

    Atributos:
        place: Lugar principal de la guía en el que está la respuesta.
        evidence: Textos literales de la guía; cada uno es un dato esperado.
            Los de otro lugar indican también cuál.
    """

    id: str
    category: Category
    question: str
    place: str
    evidence: tuple[Quote | PlacedQuote, ...] = Field(min_length=1)


class FaithfulnessQuestion(_Entry):
    """Pregunta que responde el chat y cuyo resultado revisa el juez."""

    id: str
    kind: QuestionKind
    question: str
    expected: str


class JudgeControl(_Entry):
    """Respuesta preparada para probar al juez.

    Atributos:
        planted: Fallo puesto a propósito, o que no tiene ninguno.
    """

    id: str
    question: str
    answer: str
    planted: str


class EvaluationDataset(_Entry):
    """Contenido del fichero de preguntas."""

    retrieval: tuple[RetrievalQuestion, ...] = Field(min_length=1)
    faithfulness: tuple[FaithfulnessQuestion, ...]
    judge_controls: tuple[JudgeControl, ...]

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        """Exige que ningún identificador se repita."""
        ids = [
            entry.id
            for group in (
                self.retrieval,
                self.faithfulness,
                self.judge_controls,
            )
            for entry in group
        ]
        if len(ids) != len(set(ids)):
            raise ValueError("hay identificadores repetidos")
        return self


def load_dataset(path: Path = DATASET_PATH) -> EvaluationDataset:
    """Lee las preguntas de evaluación.

    Lanza:
        EvaluationError: El fichero no se puede leer o no es válido.
    """
    try:
        content = yaml.safe_load(path.read_text(encoding="utf-8"))
        return EvaluationDataset.model_validate(content)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise EvaluationError(
            f"No se pueden leer las preguntas de {path.name}: {error}"
        ) from error
    except ValidationError as error:
        raise EvaluationError(
            f"El fichero {path.name} no es válido: {error}"
        ) from error


def evidence_entries(
    question: RetrievalQuestion,
) -> tuple[tuple[str, str], ...]:
    """Lugar y cita literal de cada dato esperado de una pregunta."""
    return tuple(
        (entry.place, entry.text)
        if isinstance(entry, PlacedQuote)
        else (question.place, entry)
        for entry in question.evidence
    )


def evidence_groups(
    question: RetrievalQuestion, chunks: Sequence[Chunk]
) -> tuple[frozenset[str], ...]:
    """Fragmentos que contienen entera la cita de cada dato esperado.

    Devuelve un conjunto de identificadores por dato, vacío si ningún
    fragmento del lugar contiene la cita. El encabezado de zona y lugar no
    cuenta como texto.
    """
    return tuple(
        frozenset(
            chunk.chunk_id
            for chunk in chunks
            if chunk.place == place and quote in chunk.text.partition("\n")[2]
        )
        for place, quote in evidence_entries(question)
    )


def relevant_groups(
    question: RetrievalQuestion, chunks: Sequence[Chunk]
) -> tuple[frozenset[str], ...]:
    """Fragmentos que contienen cada dato esperado de una pregunta.

    Devuelve un conjunto de identificadores por dato. Con el solapamiento, un
    mismo dato puede estar en dos fragmentos y basta recuperar uno. El
    encabezado de zona y lugar no cuenta como texto.

    Lanza:
        EvaluationError: Algún dato no está en ningún fragmento del lugar.
    """
    groups = evidence_groups(question, chunks)
    for (place, quote), found in zip(
        evidence_entries(question), groups, strict=True
    ):
        if not found:
            raise EvaluationError(
                f"{question.id}: {quote!r} no está en ningún fragmento de "
                f"{place!r}."
            )
    return groups
