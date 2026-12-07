"""Synthetic IMDB-like verification for the HF ingestion pipeline.

Exercises the exact same code path as bench_hf.py (HashingVectorizer +
JL projection embeddings -> vectors.npy -> KNN-Shapley -> nu_full)
without requiring HF Hub network access.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from dshap.ingest.hf import HfDatasetSpec, write_jsonl, export_embeddings
from dshap.knn.exact import knn_shapley


# --- Synthetic IMDB-like data ------------------------------------------------
POSITIVE = [
    "great film loved it amazing performance",
    "excellent movie highly recommend brilliant acting",
    "best picture of the year wonderful story",
    "fantastic acting great script superb direction",
    "masterpiece must see incredible cast",
    "outstanding performance excellent direction",
    "great movie enjoyed every minute",
    "brilliant film superb acting great plot",
    "amazing movie loved the story",
    "excellent film great cast wonderful",
]
NEGATIVE = [
    "terrible movie waste of time bad acting",
    "worst film ever boring terrible script",
    "awful acting poor direction bad movie",
    "hated it terrible film waste money",
    "boring movie bad plot poor acting",
    "terrible acting bad direction awful film",
    "worst movie of the year terrible",
    "bad film poor script awful acting",
    "awful movie terrible story boring",
    "poor acting bad film terrible direction",
]

examples: list[dict] = []
for i in range(5000):
    if i % 2 == 0:
        examples.append({"text": POSITIVE[i % len(POSITIVE)], "label": 1})
    else:
        examples.append({"text": NEGATIVE[i % len(NEGATIVE)], "label": 0})

# Add near-duplicate clones (Sybil/first-seen dedup target)
for i in range(100):
    src = examples[i * 2]
    examples.append({"text": src["text"] + " great", "label": src["label"]})

n = len(examples)
print(f"synthetic dataset: {n} rows ({n-100} original + 100 clones)")

# --- Export: JSONL + vectors.npy + labels.txt -------------------------------
out_dir = Path("benchmarks/hf_runs/synthetic_imdb")
out_dir.mkdir(parents=True, exist_ok=True)

records = [
    {
        "row_id": f"row-{i:06d}",
        "content_hash": f"hash-{i:064x}",
        "label": ex["label"],
        "timestamp": i,
    }
    for i, ex in enumerate(examples)
]
n_written = write_jsonl(iter(records), out_dir / "data.jsonl")
print(f"wrote {n_written} records to data.jsonl")

# Compute embeddings via HashingVectorizer + JL projection (dim=64)
t0 = time.perf_counter()
embed_info = export_embeddings(
    examples,
    HfDatasetSpec(
        dataset="synthetic-imdb",
        split="train",
        text_field="text",
        embed_model="hashing",
        embed_dim=64,
        max_rows=n,
    ),
    out_dir / "vectors.npy",
    out_dir / "labels.txt",
)
elapsed = time.perf_counter() - t0
print(f"embeddings: {embed_info['n']} x {embed_info['dim']} in {elapsed:.3f}s")

# --- Load and split ----------------------------------------------------------
from dshap.ingest.embeddings import read_embeddings, train_validation_split_embeddings

data = read_embeddings(out_dir / "vectors.npy", out_dir / "labels.txt")
n_val = 500
val_fraction = n_val / data.n
train, validation = train_validation_split_embeddings(
    data, validation_fraction=val_fraction, seed=0
)
validation = validation.take(range(n_val))
print(f"train: {train.n}, validation: {validation.n} (M={n_val})")

# --- KNN-Shapley valuation ---------------------------------------------------
t0 = time.perf_counter()
result = knn_shapley(
    train.vectors,
    train.labels,
    validation.vectors,
    validation.labels,
    k=10,
    sybil_epsilon=None,
    seed=0,
    utility="discrete",
    precision="float64",
    query_batch_size=None,
)
elapsed = time.perf_counter() - t0
phi = np.asarray(result.phi)

print(f"\n=== KNN-Shapley Results ===")
print(f"nu_full      : {result.nu_full:.6f}")
print(f"phi_sum      : {phi.sum():.6f}")
print(f"phi range    : [{phi.min():.6f}, {phi.max():.6f}]")
print(f"positive/zero: {np.sum(phi > 0)} / {np.sum(phi == 0)}")
print(f"elapsed      : {elapsed:.3f}s")
print(f"branch       : {result.branch}")

# --- First-seen dedup check --------------------------------------------------
print(f"\n=== First-seen dedup (clones should get ~0 phi) ===")
clone_phi = phi[-100:]
source_phi = phi[:100:2]
print(f"clone phi max |abs|: {np.max(np.abs(clone_phi)):.2e}")
print(f"clones all ~zero   : {np.all(np.abs(clone_phi) < 1e-9)}")
print(f"source phi min     : {np.min(source_phi):.6f}")
print(f"sources positive   : {np.all(source_phi > 0)}")

# --- Verdict ----------------------------------------------------------------
nu_full = result.nu_full
print(f"\n=== Verdict ===")
if 0.70 <= nu_full <= 0.95:
    print(f"PASS: nu_full={nu_full:.4f} is non-trivial (semantic signal present)")
else:
    print(f"WARN: nu_full={nu_full:.4f} outside expected 0.70-0.95 range")
