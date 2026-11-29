class PyLSMError(Exception):
    """Base class for every error PyLSM raises on purpose."""


class CorruptionError(PyLSMError):
    """A file on disk failed a checksum or has an impossible layout."""


class ClosedError(PyLSMError):
    """The database was used after close()."""
