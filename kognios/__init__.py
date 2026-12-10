"""Kogni·OS. Public names are imported on first use, so light entry points start fast."""

from importlib import import_module
from typing import TYPE_CHECKING

from ._lazy import load_submodule

try:
    from importlib.metadata import version

    __version__ = version("kognios")
except Exception:
    __version__ = "unknown"

if TYPE_CHECKING:
    from .agent import Agent
    from .team import Team
    from .tools.registry import tool, ToolRegistry
    from .memory.short_term import ShortTermMemory
    from .memory.long_term import LongTermMemory
    from .knowledge.sqlite_fts import SQLiteKnowledge
    from .knowledge.numpy_vector import NumpyVectorKnowledge
    from .knowledge.hybrid import HybridKnowledge
    from .models.anthropic import AnthropicModel
    from .models.openai import OpenAIModel
    from .models.groq import GroqModel
    from .models.gemini import GeminiModel
    from .models.ollama import OllamaModel
    from .models.mistral import MistralModel
    from .models.cohere import CohereModel
    from .models.bedrock import BedrockModel
    from .models.xai import XAIModel
    from .models.chain import ModelChain, collect_keys, free_tier_chain
    from .models.together import TogetherModel
    from .models.azure import AzureOpenAIModel
    from .models.vertex import VertexAIModel
    from .mcp import MCPClient
    from .eval import AgentEvaluator, EvalCase, EvalReport
    from .guardrails import GuardrailError, block_keywords, max_length, pii_scrubber
    from .tracing import Tracer
    from .checkpoint import (
        ApprovalRequired,
        Checkpoint,
        MemoryCheckpointStore,
        SQLiteCheckpointStore,
    )
    from .plugins import load_plugins, discover_all, list_plugins

_EXPORTS = {
    ".agent": ["Agent"],
    ".team": ["Team"],
    ".tools.registry": ["tool", "ToolRegistry"],
    ".memory.short_term": ["ShortTermMemory"],
    ".memory.long_term": ["LongTermMemory"],
    ".knowledge.sqlite_fts": ["SQLiteKnowledge"],
    ".knowledge.numpy_vector": ["NumpyVectorKnowledge"],
    ".knowledge.hybrid": ["HybridKnowledge"],
    ".models.anthropic": ["AnthropicModel"],
    ".models.openai": ["OpenAIModel"],
    ".models.groq": ["GroqModel"],
    ".models.gemini": ["GeminiModel"],
    ".models.ollama": ["OllamaModel"],
    ".models.mistral": ["MistralModel"],
    ".models.cohere": ["CohereModel"],
    ".models.bedrock": ["BedrockModel"],
    ".models.xai": ["XAIModel"],
    ".models.chain": ["ModelChain", "collect_keys", "free_tier_chain"],
    ".models.together": ["TogetherModel"],
    ".models.azure": ["AzureOpenAIModel"],
    ".models.vertex": ["VertexAIModel"],
    ".mcp": ["MCPClient"],
    ".eval": ["AgentEvaluator", "EvalCase", "EvalReport"],
    ".guardrails": ["GuardrailError", "block_keywords", "max_length", "pii_scrubber"],
    ".tracing": ["Tracer"],
    ".checkpoint": [
        "ApprovalRequired",
        "Checkpoint",
        "MemoryCheckpointStore",
        "SQLiteCheckpointStore",
    ],
    ".plugins": ["load_plugins", "discover_all", "list_plugins"],
}
_MODULE_FOR = {name: module for module, names in _EXPORTS.items() for name in names}

__all__ = [
    "Agent",
    "Team",
    "tool",
    "ToolRegistry",
    "ShortTermMemory",
    "LongTermMemory",
    "SQLiteKnowledge",
    "NumpyVectorKnowledge",
    "AnthropicModel",
    "OpenAIModel",
    "GroqModel",
    "GeminiModel",
    "OllamaModel",
    "MistralModel",
    "CohereModel",
    "BedrockModel",
    "XAIModel",
    "ModelChain",
    "collect_keys",
    "free_tier_chain",
    "TogetherModel",
    "AzureOpenAIModel",
    "VertexAIModel",
    "HybridKnowledge",
    "MCPClient",
    "AgentEvaluator",
    "EvalCase",
    "EvalReport",
    "GuardrailError",
    "block_keywords",
    "max_length",
    "pii_scrubber",
    "Tracer",
    "ApprovalRequired",
    "Checkpoint",
    "MemoryCheckpointStore",
    "SQLiteCheckpointStore",
    "load_plugins",
    "discover_all",
    "list_plugins",
]


def __getattr__(name: str):
    module = _MODULE_FOR.get(name)
    if module is None:
        return load_submodule(__name__, name)
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
