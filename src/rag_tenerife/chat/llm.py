"""Creación del modelo de lenguaje, consultas y estado de las respuestas."""

import json
from collections.abc import Generator, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    message_chunk_to_message,
)
from langchain_core.messages.tool import invalid_tool_call, tool_call
from langchain_openai import ChatOpenAI

from rag_tenerife.core.config import Settings
from rag_tenerife.core.exceptions import ChatError, ConfigurationError

# El tiempo de espera máximo por solicitud evita que una conexión bloqueada
# retrase la respuesta indefinidamente.
REQUEST_TIMEOUT_SECONDS = 60


def create_llm(settings: Settings) -> BaseChatModel:
    """Devuelve el modelo de chat de OpenAI con los parámetros configurados.

    Excepciones:
        ConfigurationError: Falta la clave de API.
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
        timeout=REQUEST_TIMEOUT_SECONDS,
    )


def bind_tools(
    llm: BaseChatModel, tools: Sequence[dict[str, Any]]
) -> Any | None:
    """Devuelve el modelo con las herramientas o ``None`` si no las admite."""
    bind = getattr(llm, "bind_tools", None)
    if bind is None:
        return None
    try:
        return bind(list(tools))
    except NotImplementedError:
        return None


def invoke_llm(llm: BaseChatModel, messages: list[BaseMessage]) -> AIMessage:
    """Solicita una respuesta al modelo.

    Excepciones:
        ChatError: La llamada al modelo falla.
    """
    try:
        return llm.invoke(messages)
    except Exception as error:
        # Solo se registra el tipo de error, sin encadenar la excepción
        # original. El mensaje de OpenAI podría exponer parte de la clave en la
        # traza.
        raise _model_error(type(error).__name__) from None


def stream_llm(
    llm: BaseChatModel, messages: list[BaseMessage]
) -> Generator[str, None, AIMessage]:
    """Entrega la respuesta a medida que el modelo la genera.

    El generador produce los fragmentos de texto no vacíos. Al finalizar,
    devuelve el mensaje completo, incluidas las llamadas a herramientas y los
    metadatos. Este valor se obtiene mediante ``yield from``.

    Excepciones:
        ChatError: La llamada falla antes de la transmisión o durante ella, o
            el modelo no devuelve ningún contenido.
    """
    total = None
    try:
        for chunk in llm.stream(messages):
            total = chunk if total is None else total + chunk
            if text := str(chunk.text):
                yield text
        reply = None if total is None else _to_message(total)
    except Exception as error:
        # Se protege la clave del mismo modo que en ``invoke_llm``.
        raise _model_error(type(error).__name__) from None
    if reply is None:
        raise _model_error("respuesta vacía")
    return reply


def is_truncated(message: AIMessage) -> bool:
    """Indica si el límite de tokens interrumpió la respuesta."""
    metadata = message.response_metadata
    # La API Responses usa ``incomplete_details`` en vez de ``finish_reason``.
    details = metadata.get("incomplete_details") or {}
    return (
        metadata.get("finish_reason") == "length"
        or details.get("reason") == "max_output_tokens"
    )


def _to_message(total: AIMessage) -> AIMessage:
    """Reconstruye el mensaje completo a partir de los fragmentos recibidos.

    LangChain interpreta los argumentos de cada fragmento como JSON parcial y
    completa los que llegan incompletos o con errores de formato. Para procesar
    todas las llamadas de manera uniforme, los argumentos se vuelven a
    interpretar como en una respuesta sin transmisión progresiva.

    Si el modelo entrega el mensaje completo, se devuelve sin cambios.
    """
    if not isinstance(total, AIMessageChunk):
        return total
    message = message_chunk_to_message(total)
    if not total.tool_call_chunks:
        return message
    calls, invalid = [], []
    for chunk in total.tool_call_chunks:
        name, text, call_id = chunk["name"], chunk["args"], chunk["id"]
        try:
            args = json.loads(text or "{}", strict=False) or {}
        except json.JSONDecodeError:
            args = None
        if isinstance(args, dict):
            calls.append(tool_call(name=name or "", args=args, id=call_id))
        else:
            invalid.append(
                invalid_tool_call(
                    name=name, args=text, id=call_id, error="JSON no válido"
                )
            )
    return message.model_copy(
        update={"tool_calls": calls, "invalid_tool_calls": invalid}
    )


def _model_error(cause: str) -> ChatError:
    """Error de una llamada al modelo que no produjo ninguna respuesta."""
    return ChatError(
        f"No se ha podido obtener respuesta del modelo ({cause}). Revisa la "
        "clave, el modelo (LLM_MODEL), la conexión y la cuota de OpenAI."
    )
