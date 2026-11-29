"""PyLSM: a crash-safe LSM-tree key-value store written in pure Python."""

from .batch import WriteBatch
from .db import DB, Options
from .errors import ClosedError, CorruptionError, PyLSMError

__all__ = ["DB", "ClosedError", "CorruptionError", "Options", "PyLSMError", "WriteBatch"]
__version__ = "0.1.0"
