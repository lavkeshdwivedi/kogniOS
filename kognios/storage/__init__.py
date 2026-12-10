from .._lazy import load_submodule


def __getattr__(name: str):
    return load_submodule(__name__, name)
