"""Excepciones de la aplicación."""


class RagTenerifeError(Exception):
    """Clase base de todos los errores de la aplicación."""


class ConfigurationError(RagTenerifeError):
    """La configuración falta o no es válida."""


class IngestionError(RagTenerifeError):
    """La guía no se puede convertir en fragmentos."""
