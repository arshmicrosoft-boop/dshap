"""Value text rows with KNN-Shapley.

If ``sentence-transformers`` is installed, this uses a real MiniLM embedding.
Otherwise it falls back to a deterministic hashed bag-of-words embedding so the
example still runs offline. The backend is printed; no silent switch.

    uv run --extra text python examples/03_text_embeddings_knn.py
    uv run python examples/03_text_embeddings_knn.py
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

from dshap.knn import knn_shapley

TEXTS = [
    "the film was wonderful and moving",
    "a brilliant performance from the lead",
    "I loved every minute of it",
    "great story and acting",
    "beautiful, inspiring, and warm",
    "a joyful watch with friends",
    "the film was boring and dull",
    "terrible acting and no story",
    "I hated every minute of it",
    "a messy plot that goes nowhere",
    "ugly, pointless, and far too long",
    "a painful watch with friends",
]
LABELS = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=np.int64)


def hashed_embedding(text: str, *, dim: int = 128) -> np.ndarray:
    """Deterministic signed bag-of-words embedding, for offline use only."""
    vector = np.zeros(dim, dtype=np.float64)
    for token in re.findall(r"[a-z']+", text.lower()):
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        position = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[position] += sign
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm else vector


def embed(texts: list[str]) -> tuple[np.ndarray, str]:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return np.vstack([hashed_embedding(text) for text in texts]), "hashed fallback"
    try:
        model = SentenceTransformer("all-MiniLM-L6-v2")
        vectors = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    except Exception:
        return np.vstack([hashed_embedding(text) for text in texts]), "hashed fallback"
    return np.asarray(vectors, dtype=np.float64), "sentence-transformers MiniLM"


def main() -> int:
    vectors, backend = embed(TEXTS)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(TEXTS))
    validation_size = 4
    validation = np.sort(order[:validation_size])
    training = np.sort(order[validation_size:])

    result = knn_shapley(
        vectors[training],
        LABELS[training],
        vectors[validation],
        LABELS[validation],
        k=3,
        seed=0,
    )
    ranking = np.argsort(-result.phi)

    print(f"backend: {backend}")
    print(f"training rows: {len(training)}  validation rows: {len(validation)}")
    print()
    print(f"{'rank':>5}  {'label':>5}  {'phi':>12}  text")
    for rank, local_index in enumerate(ranking, start=1):
        original = int(training[local_index])
        print(
            f"{rank:>5}  {LABELS[original]:>5}  {result.phi[local_index]:>12.6f}  {TEXTS[original]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
