#!/usr/bin/env python3
"""Hugging Face production-condition benchmark harness for dshap.

Downloads clean structured splits from the Hugging Face Hub, exports them into
the standard dshap benchmark manifest format, and runs KNN-Shapley valuation
plus first-seen-deduplication checks under production conditions.

Benchmark tiers:

* Sanity tier   (5k-10k rows)   — correctness bounds, first-seen dedup clones
* Throughput tier (100k-500k rows) — streaming ingestion speed, flat RAM
* Full stress tier (10 GiB+)    — replicate README benchmarks

Usage:
    # Sanity tier: IMDB binary classification, hashing embeddings (offline)
    python scripts/bench_hf.py --dataset stanfordnlp/imdb --split train --max-rows 5000 \
        --embed-model hashing --k 5 --run-dedup

    # Throughput tier: ag_news multi-class
    python scripts/bench_hf.py --dataset fancyzhx/ag_news --split train --max-rows 200000 \
        --embed-model hashing --k 10 --precision float32

    # Full stress: fineweb streamed subset (unlabeled systems stress test)
    python scripts/bench_hf.py --dataset HuggingFaceFW/fineweb --split train \
        --max-rows 200000 --embed-model hashing --streaming --precision float32

Outputs are written to ./benchmarks/hf_runs/<dataset>/<timestamp>/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from dshap.ingest.embeddings import (  # noqa: E402
    read_embeddings,
    train_validation_split_embeddings,
)
from dshap.ingest.hf import HfDatasetSpec, export  # noqa: E402
from dshap.knn.exact import knn_shapley  # noqa: E402

try:
    import dshap_python as dshap
except Exception:  # pragma: no cover
    dshap = None

RESULTS_ROOT = Path("benchmarks/hf_runs")


def utc_now_stamp() -> str:
    """Return a UTC timestamp string for run output directories."""
    return time.strftime("%Y%m%d-%H%M%S", time.gmtime())


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the HF benchmark harness."""
    parser = argparse.ArgumentParser(
        description="Run a Hugging Face production-condition dshap benchmark."
    )
    parser.add_argument("--dataset", required=True, help="HF dataset id (e.g. imdb, ag_news)")
    parser.add_argument("--config", default=None, help="HF config name")
    parser.add_argument("--split", default="train", help="dataset split")
    parser.add_argument("--text-field", default=None, help="text column name")
    parser.add_argument("--label-field", default="label", help="label column name")
    parser.add_argument("--id-field", default=None, help="stable id column name")
    parser.add_argument("--timestamp-field", default=None, help="unix timestamp column name")
    parser.add_argument("--max-rows", type=int, default=None, help="hard row cap")
    parser.add_argument(
        "--embed-model",
        default="hashing",
        help="None | hashing | deterministic | sentence-transformers model name",
    )
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--embed-batch-size", type=int, default=64)
    parser.add_argument(
        "--precision",
        choices=("float32", "float64"),
        default="float32",
        help="similarity dtype for KNN (float32 halves memory, ~2x batch size)",
    )
    parser.add_argument(
        "--query-batch-size",
        type=int,
        default=None,
        help="queries per batch (None = derive from memory budget)",
    )
    parser.add_argument(
        "--validation-size",
        type=int,
        default=500,
        help="fixed validation set size M (default: 500; keeps valuation O(N log N))",
    )
    parser.add_argument(
        "--include-embedding-in-jsonl",
        action="store_true",
        default=False,
        help="embed float vector in each JSONL line (larger files)",
    )
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--k", type=int, default=10, help="KNN neighbourhood size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--sybil-epsilon", type=float, default=None, help="near-duplicate dedup radius"
    )
    parser.add_argument(
        "--run-dedup", action="store_true", help="append clones and verify first-seen dedup"
    )
    parser.add_argument(
        "--n-clones", type=int, default=3, help="number of clones to append per original"
    )
    parser.add_argument(
        "--out", default=None, help="output directory (default: benchmarks/hf_runs/<dataset>/<ts>)"
    )
    return parser.parse_args()


def build_spec(args: argparse.Namespace) -> HfDatasetSpec:
    """Build an :class:`HfDatasetSpec` from parsed CLI arguments."""
    return HfDatasetSpec(
        dataset=args.dataset,
        config=args.config,
        split=args.split,
        text_field=args.text_field,
        label_field=args.label_field,
        id_field=args.id_field,
        timestamp_field=args.timestamp_field,
        embed_model=args.embed_model,
        embed_dim=args.embed_dim,
        embed_batch_size=args.embed_batch_size,
        streaming=args.streaming,
        trust_remote_code=args.trust_remote_code,
        cache_dir=args.cache_dir,
        max_rows=args.max_rows,
        seed=args.seed,
        include_embedding_in_jsonl=args.include_embedding_in_jsonl,
    )


def export_dataset(spec: HfDatasetSpec, out_dir: Path) -> dict:
    """Load a dataset split and export it; return export metadata with timings."""
    t0 = time.perf_counter()
    info = export(spec, out_dir)
    elapsed = time.perf_counter() - t0
    info["export_seconds"] = elapsed
    info["jsonl_mib_per_s"] = (
        (info["jsonl_bytes"] / (1024 * 1024)) / elapsed if elapsed > 0 else 0.0
    )
    return info


def load_valuation_arrays(
    vectors_path: str,
    labels_path: str,
    validation_size: int = 1000,
    seed: int = 0,
) -> tuple[object, object]:
    """Load embeddings/labels and split into train and validation sets.

    Uses a fixed validation size ``M`` (not a fraction of ``N``) so that
    valuation scales as O(N log N) rather than O(N^2 log N) as N grows.
    """
    data = read_embeddings(vectors_path, labels_path)
    n = data.n
    # Derive a fraction that yields approximately ``validation_size`` validation rows.
    validation_fraction = min(max(validation_size / n, 1.0 / n), 0.9)
    train, validation = train_validation_split_embeddings(
        data, validation_fraction=validation_fraction, seed=seed
    )
    # Trim validation to exactly ``validation_size`` if the split overshot.
    if validation.n > validation_size:
        validation = validation.take(range(validation_size))
    return train, validation


def run_knn_shapley(
    train: object,
    validation: object,
    k: int,
    sybil_epsilon: float | None,
    seed: int,
    precision: str = "float32",
    query_batch_size: int | None = None,
) -> dict[str, Any]:
    """Run exact KNN-Shapley valuation and return diagnostics plus phi stats."""
    t0 = time.perf_counter()
    result = knn_shapley(
        train.vectors,
        train.labels,
        validation.vectors,
        validation.labels,
        k=k,
        sybil_epsilon=sybil_epsilon,
        seed=seed,
        utility="discrete",
        precision=precision,
        query_batch_size=query_batch_size,
    )
    elapsed = time.perf_counter() - t0
    phi = np.asarray(result.phi, dtype=np.float64)
    return {
        "phi": phi,
        "elapsed_seconds": elapsed,
        "n": result.n,
        "n_queries": result.n_queries,
        "k": result.k,
        "query_batch_size": result.query_batch_size,
        "estimated_peak_bytes": result.estimated_peak_bytes,
        "nu_full": result.nu_full,
        "branch": result.branch,
        "phi_sum": float(phi.sum()),
        "phi_min": float(phi.min()),
        "phi_max": float(phi.max()),
        "n_positive": int(np.sum(phi > 0)),
        "n_zero": int(np.sum(phi == 0.0)),
        "n_negative": int(np.sum(phi < 0)),
    }


def merkle_root_from_jsonl(path: str | Path) -> dict:
    """Rust streaming RFC 6962 root over the JSONL lines (row hashes)."""
    if dshap is None:
        raise RuntimeError("dshap_python extension not built; cannot stream-ingest")
    t0 = time.perf_counter()
    root, count = dshap.streaming_ingest(
        str(path), records_per_chunk=100_000, solidity_compatible=False
    )
    elapsed = time.perf_counter() - t0
    size_bytes = Path(path).stat().st_size
    return {
        "root": root,
        "count": count,
        "elapsed_seconds": elapsed,
        "size_mib": size_bytes / (1024 * 1024),
        "mib_per_s": (size_bytes / (1024 * 1024)) / elapsed if elapsed > 0 else 0.0,
    }


def run_dedup_check(
    out_dir: Path,
    n_clones: int,
    seed: int,
    k: int,
    precision: str = "float32",
    query_batch_size: int | None = None,
) -> dict:
    """Append near-duplicate (clone) rows and verify first-seen dedup zeros them.

    Design (deterministic, independent of the random train/validation split):

    * ``train`` = all original vectors + exact-copy clones appended at the end.
    * ``validation`` = the first ``n_clones`` original vectors (used as queries).

    Because deterministic embeddings are content-addressed, each clone's vector
    is identical to its source row's vector (distance 0). For query = source i,
    both source i (train index i) and clone i (train index N+i) sit at distance
    0, so they form the top of that query's neighbourhood and cluster together.
    First-seen dedup awards 100% of the cluster's value to the source (lowest
    index) and 0.0 to the clone. Efficiency (``Σ φ == ν_full``) is preserved.

    Both runs use the Rust engine internally (filter_first_seen_unique_fast is
    O(N log N)), not a Python O(N^2) loop.
    """
    from dshap.ingest.embeddings import EmbeddingData

    vectors_path = out_dir / "vectors.npy"
    labels_path = out_dir / "labels.txt"
    if not vectors_path.exists():
        raise FileNotFoundError(f"{vectors_path} not found; cannot run dedup check")

    data = read_embeddings(vectors_path, labels_path)
    n_original = data.n
    n_clones_appended = min(n_clones, n_original)
    clone_source_indices = list(range(n_clones_appended))

    # train = originals + exact-copy clones appended after.
    clone_vectors = data.vectors[clone_source_indices].copy()
    clone_labels = data.labels[clone_source_indices].copy()
    all_vectors = np.vstack([data.vectors, clone_vectors])
    all_labels = np.concatenate([data.labels, clone_labels])
    n_total = n_original + n_clones_appended

    train = EmbeddingData(
        vectors=all_vectors,
        labels=all_labels,
        label_names=data.label_names,
        row_ids=tuple(f"row-{i:06d}" for i in range(n_total)),
        row_sha256=tuple("x" * 64 for _ in range(n_total)),
    )
    # validation = the source rows themselves, so each source is its own query's
    # nearest neighbour (distance 0) and its identical clone clusters with it.
    validation = EmbeddingData(
        vectors=data.vectors[clone_source_indices],
        labels=data.labels[clone_source_indices],
        label_names=data.label_names,
        row_ids=tuple(f"row-{i:06d}" for i in clone_source_indices),
        row_sha256=tuple("x" * 64 for _ in clone_source_indices),
    )

    # Run without dedup (baseline) and with first-seen Sybil dedup.
    # Both use the Rust engine internally (O(N log N) dedup).
    result_no_dedup = run_knn_shapley(
        train, validation, k=k, sybil_epsilon=None, seed=seed,
        precision=precision, query_batch_size=query_batch_size,
    )
    result_dedup = run_knn_shapley(
        train, validation, k=k, sybil_epsilon=0.15, seed=seed,
        precision=precision, query_batch_size=query_batch_size,
    )

    phi_no = result_no_dedup["phi"]
    phi_yes = result_dedup["phi"]

    # Clone rows occupy train indices n_original .. n_total-1.
    clone_phi = phi_yes[n_original:]
    source_phi = phi_yes[:n_clones_appended]

    return {
        "skipped": False,
        "n_original": n_original,
        "n_clones_appended": n_clones_appended,
        "n_train": train.n,
        "n_validation": validation.n,
        "clones_all_zero": bool(np.all(clone_phi == 0.0)),
        "clone_phi_max": float(np.max(np.abs(clone_phi))) if clone_phi.size else 0.0,
        "sources_all_positive": bool(np.all(source_phi > 0.0)),
        "source_phi_min": float(np.min(source_phi)) if source_phi.size else 0.0,
        "efficiency_preserved": bool(
            abs(float(phi_yes.sum()) - result_dedup["nu_full"]) < 1e-9
        ),
        "no_dedup_phi_sum": float(phi_no.sum()),
        "dedup_phi_sum": float(phi_yes.sum()),
        "nu_full": result_dedup["nu_full"],
    }


def to_jsonable(obj: object) -> object:
    """Recursively convert numpy types to JSON-serializable Python natives."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


def main() -> int:
    """Run one Hugging Face benchmark tier and write a summary JSON."""
    args = parse_args()
    spec = build_spec(args)

    if args.out:
        out_dir = Path(args.out)
    else:
        out_dir = RESULTS_ROOT / spec.dataset.replace("/", "__") / utc_now_stamp()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"dataset : {spec.dataset} [{spec.split}]")
    print(f"config  : {spec.config}")
    print(f"max_rows: {spec.max_rows}")
    print(f"output  : {out_dir}")
    print()

    # --- Tier classification ----------------------------------------------
    # Labeled datasets (imdb, ag_news) are semantic quality tests.
    # Unlabeled datasets (fineweb) use pseudo-labels and are systems stress tests only.
    _unlabeled_datasets = {"huggingfacefw/fineweb"}
    is_systems_test = spec.dataset.lower() in _unlabeled_datasets
    data_tier = "systems" if is_systems_test else "semantic"
    if data_tier == "systems":
        print(
            "tier      : systems (unlabeled scale stress test - throughput/RAM only)"
        )
    else:
        print("tier      : semantic (labeled data-quality valuation test)")
    print()

    # --- Export ---------------------------------------------------------
    info = export_dataset(spec, out_dir)
    print(f"exported {info['n']} rows -> {info['jsonl_path']} ({info['jsonl_bytes']} bytes)")
    print(f"export_seconds : {info['export_seconds']:.3f}")
    print(f"jsonl MiB/s    : {info['jsonl_mib_per_s']:.2f}")
    if "n" in info and info.get("vectors_path"):
        print(f"vectors        : {info['vectors_path']} ({info['n']} x {info['dim']})")
        print(f"embed_model    : {info.get('embed_model')}")
    print()

    # --- Merkle ingestion benchmark -------------------------------------
    merkle = merkle_root_from_jsonl(out_dir / "data.jsonl")
    print(f"merkle root       : {merkle['root']}")
    print(f"rows ingested     : {merkle['count']}")
    print(f"ingest_seconds    : {merkle['elapsed_seconds']:.3f}")
    print(f"ingest MiB/s      : {merkle['mib_per_s']:.2f}")
    print()

    # --- KNN-Shapley valuation ------------------------------------------
    vectors_path = out_dir / "vectors.npy"
    labels_path = out_dir / "labels.txt"
    if not vectors_path.exists():
        print("No vectors.npy produced (embed_model is None); skipping valuation.")
        summary = {
            "dataset": spec.dataset,
            "split": spec.split,
            "tier": data_tier,
            "n": info["n"],
            "export": info,
            "merkle": merkle,
            "valuation": None,
        }
    else:
        train, validation = load_valuation_arrays(
            str(vectors_path), str(labels_path), validation_size=args.validation_size
        )
        k = args.k
        val = run_knn_shapley(
            train,
            validation,
            k,
            args.sybil_epsilon,
            args.seed,
            precision=args.precision,
            query_batch_size=args.query_batch_size,
        )
        print(f"train rows        : {val['n']}")
        print(f"validation rows   : {val['n_queries']}")
        print(f"k                 : {val['k']}")
        print(f"branch            : {val['branch']}")
        print(f"valuation_seconds : {val['elapsed_seconds']:.3f}")
        print(f"peak_bytes        : {val['estimated_peak_bytes'] / (1024*1024):.2f} MiB")
        print(f"nu_full           : {val['nu_full']:.6f}")
        print(f"phi_sum           : {val['phi_sum']:.6f}")
        print(f"phi range         : [{val['phi_min']:.6f}, {val['phi_max']:.6f}]")
        print(f"positive/zero/neg : {val['n_positive']} / {val['n_zero']} / {val['n_negative']}")
        val_summary = {k: v for k, v in val.items() if k != "phi"}
        summary = {
            "dataset": spec.dataset,
            "split": spec.split,
            "tier": data_tier,
            "n": info["n"],
            "export": info,
            "merkle": merkle,
            "valuation": val_summary,
        }

    # --- First-seen dedup check -----------------------------------------
    if args.run_dedup:
        print()
        print("=== First-seen dedup check ===")
        checks = run_dedup_check(
            out_dir,
            args.n_clones,
            args.seed,
            k=args.k,
            precision=args.precision,
            query_batch_size=args.query_batch_size,
        )
        print(f"originals : {checks['n_original']}")
        print(f"clones    : {checks['n_clones_appended']}")
        print(
            f"train     : {checks['n_train']}  validation(queries) : {checks['n_validation']}"
        )
        print(
            f"clones all zero     : {checks['clones_all_zero']} "
            f"(max |phi| = {checks['clone_phi_max']:.2e})"
        )
        print(
            f"sources all positive: {checks['sources_all_positive']} "
            f"(min phi = {checks['source_phi_min']:.6f})"
        )
        print(f"efficiency preserved: {checks['efficiency_preserved']}")
        print(f"no-dedup phi sum    : {checks['no_dedup_phi_sum']:.6f}")
        print(f"dedup   phi sum     : {checks['dedup_phi_sum']:.6f}")
        summary["dedup"] = checks

    # --- Write summary --------------------------------------------------
    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(to_jsonable(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print()
    print(f"summary written -> {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
