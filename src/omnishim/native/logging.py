"""Library-safe replacement for upstream's terminal application logging setup."""
import io
import logging


def get_logger(name=None, color=None):
    return logging.getLogger(name or "omnishim.native.omnipose")


def set_color(*args, **kwargs):
    """Terminal styling belongs to the host application."""


def set_colors(*args, **kwargs):
    """Terminal styling belongs to the host application."""


def silence(*args, **kwargs):
    """Do not change other libraries' log levels when importing a model."""


class TqdmToLogger(io.StringIO):
    def __init__(self, logger, level=None):
        super().__init__()
        self.logger = logger
        self.level = logging.INFO if level is None else level
        self._buf = ""

    def write(self, buf):
        self._buf = buf.strip("\r\n\t ")
        return len(buf)

    def flush(self):
        if self._buf:
            self.logger.log(self.level, self._buf)
            self._buf = ""
