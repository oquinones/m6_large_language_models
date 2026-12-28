"""Preguntas de evaluación y fragmentos relevantes para cada una."""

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
    """Las preguntas de evaluación son inválidas o no coinciden con la guía."""


class Category(StrEnum):
    """Categoría de la pregunta según su formulación."""

    PLACE = "lugar"
    PARAPHRASE = "parafrasis"
    TERMS = "terminos"
    FACTS = "datos"


class QuestionKind(StrEnum):
    """Aspecto de la fidelidad que evalúa la pregunta."""

    ANSWERABLE = "answerable"
    UNANSWERABLE = "unanswerable"
    FALSE_PREMISE = "false_premise"


class _Entry(BaseModel):
    """Modelo base que rechaza los campos desconocidos del archivo."""

    model_config = ConfigDict(extra="forbid", frozen=True)


# La cita debe contener texto. Una cadena vacía coincidiría con cualquier
# fragmento.
Quote = Annotated[str, Field(pattern=r"\S")]


class PlacedQuote(_Entry):
    """Dato asociado a un lugar distinto del principal de la pregunta."""

    place: str
    text: Quote


class RetrievalQuestion(_Entry):
    """Pregunta y datos que se espera recuperar.

    Atributos:
        place: Lugar principal de la guía que contiene la respuesta.
        evidence: Pasajes literales de la guía. Cada uno representa un dato
            esperado e identifica el lugar si difiere del principal.
    """

    id: str
    category: Category
    question: str
    place: str
    evidence: tuple[Quote | PlacedQuote, ...] = Field(min_length=1)


class FaithfulnessQuestion(_Entry):
    """Pregunta cuya respuesta genera el asistente y evalúa el juez."""

    id: str
    kind: QuestionKind
    question: str
    expected: str


class JudgeControl(_Entry):
    """Respuesta de control para evaluar al juez.

    Atributos:
        planted: Tipo de error introducido deliberadamente o indicación de que
            la respuesta es fiel.
    """

    id: str
    question: str
    answer: str
    planted: str


class EvaluationDataset(_Entry):
    """Contenido del archivo de preguntas."""

    retrieval: tuple[RetrievalQuestion, ...] = Field(min_length=1)
    faithfulness: tuple[FaithfulnessQuestion, ...]
    judge_controls: tuple[JudgeControl, ...]

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        """Comprueba que los identificadores sean únicos."""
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

    Excepciones:
        EvaluationError: El archivo no se puede leer o no es válido.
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
    """Devuelve el lugar y la cita literal de cada dato esperado."""
    return tuple(
        (entry.place, entry.text)
        if isinstance(entry, PlacedQuote)
        else (question.place, entry)
        for entry in question.evidence
    )


def evidence_groups(
    question: RetrievalQuestion, chunks: Sequence[Chunk]
) -> tuple[frozenset[str], ...]:
    """Identifica los fragmentos que contienen cada cita completa.

    Devuelve un conjunto de identificadores por dato. El conjunto queda vacío
    si ningún fragmento del lugar contiene la cita completa. Se excluye del
    análisis el encabezado de zona y lugar.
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
    """Identifica los fragmentos que contienen los datos esperados.

    Devuelve un conjunto de identificadores por dato. Si el solapamiento hace
    que un dato aparezca en dos fragmentos, basta con recuperar uno. Se excluye
    del análisis el encabezado de zona y lugar.

    Excepciones:
        EvaluationError: Ningún fragmento del lugar contiene uno de los datos
            esperados.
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
