"""Import submodules on first attribute access, so ``kognios.models.anthropic`` just works."""

from importlib import import_module
from importlib.util import find_spec


def load_submodule(package: str, name: str):
    target = f"{package}.{name}"
    if not name.startswith("_") and find_spec(target):
        return import_module(target)
    raise AttributeError(f"module {package!r} has no attribute {name!r}")
