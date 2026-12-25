"""ContextMemory: a fast, local-first temporal memory layer for AI systems."""

from .api import MemoryClient, from_reader_client
from .engine.edge_extractor import EdgeExtractor
from .engine.embedder import OllamaEmbedder, OpenAICompatEmbedder, auto_embedder

__all__ = [
    "EdgeExtractor",
    "MemoryClient",
    "OllamaEmbedder",
    "OpenAICompatEmbedder",
    "auto_embedder",
    "from_reader_client",
]
__version__ = "0.5.0"