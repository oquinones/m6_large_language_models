"""Modelo de lenguaje: creación, llamada y estado de sus respuestas."""

from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_openai import ChatOpenAI

from rag_tenerife.core.config import Settings
from rag_tenerife.core.exceptions import ChatError, ConfigurationError


def create_llm(settings: Settings) -> BaseChatModel:
    """Devuelve el modelo de chat de OpenAI con los parámetros configurados.

    Lanza:
        ConfigurationError: No hay clave de la API.
    """
    if settings.openai_api_key is None:
        raise ConfigurationError(
            "Falta la clave de OpenAI: define OPENAI_API_KEY en el fichero "
            ".env o en el entorno."
        )
    return ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        top_p=settings.llm_top_p,
        max_tokens=settings.llm_max_tokens,
        api_key=settings.openai_api_key,
    )


def bind_tools(
    llm: BaseChatModel, tools: Sequence[dict[str, Any]]
) -> Any | None:
    """Devuelve el modelo con las herramientas, o ``None`` si no las admite."""
    bind = getattr(llm, "bind_tools", None)
    if bind is None:
        return None
    try:
        return bind(list(tools))
    except NotImplementedError:
        return None


def invoke_llm(llm: BaseChatModel, messages: list[BaseMessage]) -> AIMessage:
    """Pide una respuesta al modelo.

    Lanza:
        ChatError: La llamada falla.
    """
    try:
        return llm.invoke(messages)
    except Exception as error:
        # Solo el tipo y sin encadenar: el mensaje de OpenAI puede repetir
        # parte de la clave y saldría en la traza.
        raise ChatError(
            "No se ha podido obtener respuesta del modelo "
            f"({type(error).__name__}). Revisa la clave, el modelo "
            "(LLM_MODEL), la conexión y la cuota de OpenAI."
        ) from None


def is_truncated(message: AIMessage) -> bool:
    """Indica si la respuesta se cortó al llegar al máximo de tokens."""
    metadata = message.response_metadata
    # La API Responses usa ``incomplete_details`` en vez de ``finish_reason``.
    details = metadata.get("incomplete_details") or {}
    return (
        metadata.get("finish_reason") == "length"
        or details.get("reason") == "max_output_tokens"
    )
