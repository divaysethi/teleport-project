"""Context-Aware Retrieval Engine: a local RAG pipeline with strategy benchmarking."""

from .embeddings import Embedder, SentenceTransformerEmbedder, VertexEmbeddingAdapter
from .expansion import LexicalQueryExpander, QueryExpander, VertexQueryExpander
from .pipeline import RAGPipeline
from .retriever import Retriever
from .store import Hit, InMemoryVectorStore, VectorStore

__all__ = [
    "Embedder",
    "Hit",
    "InMemoryVectorStore",
    "LexicalQueryExpander",
    "QueryExpander",
    "RAGPipeline",
    "Retriever",
    "SentenceTransformerEmbedder",
    "VectorStore",
    "VertexEmbeddingAdapter",
    "VertexQueryExpander",
]
