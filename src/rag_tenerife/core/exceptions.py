"""Application exceptions."""


class RagTenerifeError(Exception):
    """Base class for all application errors."""


class ConfigurationError(RagTenerifeError):
    """The configuration is missing or not valid."""
