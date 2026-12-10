from .._lazy import load_submodule
from .hybrid import HybridKnowledge
from .sqlite_fts import SQLiteKnowledge

__all__ = ["SQLiteKnowledge", "HybridKnowledge"]


def __getattr__(name: str):
    return load_submodule(__name__, name)
