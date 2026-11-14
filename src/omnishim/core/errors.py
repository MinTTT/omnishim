"""omnishim.core.errors - exception hierarchy."""

from __future__ import annotations


class OmnishimError(Exception):
    """Base class for every omnishim error."""


class CheckpointError(OmnishimError):
    """A checkpoint could not be read or is not a supported Cellpose 4 network."""


class UnknownComponentError(OmnishimError, KeyError):
    """An encoder/decoder name is not present in the registry."""

    def __str__(self) -> str:  # keep KeyError quoting out of the message
        return str(self.args[0]) if self.args else "unknown component"


class ModelNotFoundError(OmnishimError, FileNotFoundError):
    """A checkpoint name could not be resolved to an existing file."""


class RegistryCollisionError(OmnishimError):
    """Two components tried to register under the same name."""
