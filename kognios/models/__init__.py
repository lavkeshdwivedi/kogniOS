from .._lazy import load_submodule
from .azure import AzureOpenAIModel
from .vertex import VertexAIModel

__all__ = ["AzureOpenAIModel", "VertexAIModel"]


def __getattr__(name: str):
    return load_submodule(__name__, name)
