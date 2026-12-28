"""Excepciones de la aplicación."""


class RagTenerifeError(Exception):
    """Clase base de todos los errores de la aplicación."""


class ConfigurationError(RagTenerifeError):
    """La configuración está ausente o no es válida."""


class IngestionError(RagTenerifeError):
    """La guía no se puede convertir en fragmentos."""


class RetrievalError(RagTenerifeError):
    """Los fragmentos no se pueden indexar o buscar."""


class ChatError(RagTenerifeError):
    """No se puede responder a la pregunta."""


class WeatherError(RagTenerifeError):
    """Error al obtener el pronóstico.

    El atributo ``kind`` identifica el tipo de error y permite decidir cómo
    gestionarlo.
    """

    def __init__(self, kind: str, message: str) -> None:
        """Guarda el tipo de fallo y el mensaje para el usuario."""
        super().__init__(message)
        self.kind = kind
