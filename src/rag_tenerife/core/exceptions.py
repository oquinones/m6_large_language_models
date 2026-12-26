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


class WeatherError(RagTenerifeError):
    """No se puede obtener el pronóstico.

    ``kind`` identifica el tipo de fallo para quien tenga que tratarlo.
    """

    def __init__(self, kind: str, message: str) -> None:
        """Guarda el tipo de fallo y el mensaje para el usuario."""
        super().__init__(message)
        self.kind = kind
