"""Excepciones de la aplicación."""


class RagTenerifeError(Exception):
    """Clase base de todos los errores de la aplicación."""


class ConfigurationError(RagTenerifeError):
    """La configuración falta o no es válida."""


class IngestionError(RagTenerifeError):
    """La guía no se puede convertir en fragmentos."""


class RetrievalError(RagTenerifeError):
    """Los fragmentos no se pueden indexar o buscar."""


class ChatError(RagTenerifeError):
    """No se puede responder a la pregunta."""
