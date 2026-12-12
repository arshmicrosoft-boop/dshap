"""Input adapters: turn files into arrays plus stable row identity."""

from __future__ import annotations

from dshap.ingest.embeddings import EmbeddingData, EmbeddingError, read_embeddings
from dshap.ingest.hashing import canonical_json, file_sha256, record_sha256
from dshap.ingest.hf import record_hash_hex
from dshap.ingest.tabular import IngestError, TabularData, read_csv, train_validation_split

__all__ = [
    "EmbeddingData",
    "EmbeddingError",
    "IngestError",
    "TabularData",
    "canonical_json",
    "file_sha256",
    "read_csv",
    "read_embeddings",
    "record_hash_hex",
    "record_sha256",
    "train_validation_split",
]
