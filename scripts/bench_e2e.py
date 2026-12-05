#!/usr/bin/env python3
"""Reproducible end-to-end JSONL -> RFC 6962 Merkle root benchmark.

Measures the single-pass provenance primitive (`stream_merkle_root_py`):
memory-map -> newline-aligned byte windows -> rayon SHA-256 per line ->
O(log N) Merkle accumulator -> root. Reports MB/s, records/s, and a
hardware-specific projection for a 10 GiB file. The projection is labelled as
such; it is not presented as a measured 10 GiB run.

Usage:
    python scripts/bench_e2e.py
    python scripts/bench_e2e.py --rows 250000,1000000,4000000 --repeats 5
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import dshap_python as dshap  # noqa: E402

ROW_TEMPLATE = (
    b'{"id": %d, "text": "Verifiable high-throughput data provenance for AI '
    b'training.", "label": %d, "source": "bench"}\n'
)


def cpu_model() -> str:
    """Best-effort human-readable CPU model."""
    system = platform.system()
    try:
        if system == "Windows":
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor).Name",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=15,
            ).strip()
            if out:
                return out.splitlines()[0]
        elif system == "Darwin":
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=15,
            ).strip()
            if out:
                return out
        elif system == "Linux":
            text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
            for line in text.splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or "unknown"


def total_ram_bytes() -> int | None:
    """Best-effort physical memory size."""
    system = platform.system()
    try:
        if system == "Windows":
            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatusEx()
            status.dwLength = ctypes.sizeof(MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys)
        elif system == "Linux":
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
        elif system == "Darwin":
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"], text=True, timeout=15
            )
            return int(out.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    try:
        import psutil  # type: ignore[import-not-found]

        return int(psutil.virtual_memory().total)
    except Exception:  # pragma: no cover - optional dependency
        return None


def write_jsonl(path: Path, rows: int) -> int:
    """Write `rows` deterministic JSONL records; return byte size."""
    with path.open("wb", buffering=1024 * 1024) as handle:
        for i in range(rows):
            handle.write(ROW_TEMPLATE % (i, i % 5))
    return path.stat().st_size


def python_baseline(path: Path) -> tuple[float, int]:
    """Reference path: Python line loop + iterative RFC 6962 root.

    Uses the same hash and tree shape as the Rust engine. Kept to one measured
    size because the point of the benchmark is the Rust end-to-end path.
    """
    import hashlib

    started = time.perf_counter()
    row_hashes: list[bytes] = []
    with path.open("rb") as handle:
        for line in handle:
            content = line.rstrip(b"\r\n")
            if content:
                row_hashes.append(hashlib.sha256(content).digest())

    # Iterative RFC 6962 root: split at the largest power of two below N.
    def root(hashes: list[bytes]) -> bytes:
        if not hashes:
            return hashlib.sha256(b"").digest()
        if len(hashes) == 1:
            return hashlib.sha256(b"\x00" + hashes[0]).digest()
        split = 1 << ((len(hashes) - 1).bit_length() - 1)
        left = root(hashes[:split])
        right = root(hashes[split:])
        return hashlib.sha256(b"\x01" + left + right).digest()

    root(row_hashes)
    return time.perf_counter() - started, len(row_hashes)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows",
        default="100000,500000,1000000,2000000",
        help="comma-separated row counts to measure",
    )
    parser.add_argument("--repeats", type=int, default=3, help="timed runs per size")
    parser.add_argument("--window-mb", type=int, default=64)
    parser.add_argument(
        "--out", default=str(ROOT / "benchmarks" / "results"), help="output directory"
    )
    parser.add_argument(
        "--skip-python",
        action="store_true",
        help="skip the pure-Python baseline",
    )
    parser.add_argument(
        "--sustained-gib",
        type=float,
        default=0.0,
        help="also push this many GiB through the streaming path for a sustained rate",
    )
    args = parser.parse_args()

    row_counts = [int(value) for value in args.rows.split(",") if value.strip()]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_path = ROOT / "tmp_bench_e2e.jsonl"
    if work_path.exists():
        work_path.unlink()

    results: list[dict[str, object]] = []
    python_reference: dict[str, object] | None = None

    print("dshap end-to-end JSONL -> Merkle root benchmark")
    print(f"CPU         : {cpu_model()}")
    print(f"OS          : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python      : {platform.python_version()}")
    print(f"Logical CPUs: {os.cpu_count()}")
    ram = total_ram_bytes()
    print(f"RAM         : {ram / 1024**3:.1f} GiB" if ram else "RAM         : unknown")
    print(f"Window      : {args.window_mb} MiB")
    print()

    try:
        for rows in row_counts:
            size_bytes = write_jsonl(work_path, rows)
            size_mib = size_bytes / (1024 * 1024)

            if python_reference is None and not args.skip_python:
                py_seconds, py_rows = python_baseline(work_path)
                python_reference = {
                    "rows": py_rows,
                    "bytes": size_bytes,
                    "seconds": py_seconds,
                    "mib_per_second": size_mib / py_seconds,
                }
                print(
                    f"Python reference: {py_rows:,} rows, {size_mib:.1f} MiB, "
                    f"{py_seconds:.3f}s ({size_mib / py_seconds:.1f} MiB/s)"
                )

            # Warm the page cache and the code paths.
            dshap.stream_merkle_root_py(str(work_path), args.window_mb)

            timings: list[float] = []
            roots: list[str] = []
            count = 0
            for _ in range(args.repeats):
                started = time.perf_counter()
                root_hex, count = dshap.stream_merkle_root_py(
                    str(work_path), args.window_mb
                )
                timings.append(time.perf_counter() - started)
                roots.append(root_hex)

            assert len(set(roots)) == 1, "root changed between runs"
            assert count == rows, f"expected {rows} rows, got {count}"

            median = statistics.median(timings)
            best = min(timings)
            record = {
                "rows": rows,
                "bytes": size_bytes,
                "mib": round(size_mib, 3),
                "root_sha256": roots[0],
                "runs_seconds": [round(value, 6) for value in timings],
                "median_seconds": round(median, 6),
                "best_seconds": round(best, 6),
                "mib_per_second": round(size_mib / median, 2),
                "rows_per_second": round(rows / median, 1),
                "window_mb": args.window_mb,
            }
            results.append(record)
            print(
                f"Rust: {rows:>9,} rows | {size_mib:>8.1f} MiB | "
                f"median {median:.3f}s | {size_mib / median:>8.1f} MiB/s | "
                f"{rows / median:>12,.0f} rows/s"
            )
            work_path.unlink(missing_ok=True)
    finally:
        work_path.unlink(missing_ok=True)

    # Cross-check the Rust root against the Python manifest implementation at
    # the smallest measured size. This is the bit-compatibility contract.
    compatibility: dict[str, object] | None = None
    try:
        from dshap.manifest import merkle_root as py_merkle_root

        check_rows = min(row_counts)
        size_bytes = write_jsonl(work_path, check_rows)
        import hashlib

        row_hashes: list[str] = []
        with work_path.open("rb") as handle:
            for line in handle:
                content = line.rstrip(b"\r\n")
                if content:
                    row_hashes.append(hashlib.sha256(content).hexdigest())
        py_root = py_merkle_root(row_hashes)
        rs_root, rs_count = dshap.stream_merkle_root_py(str(work_path), args.window_mb)
        compatibility = {
            "rows": check_rows,
            "python_root": py_root,
            "rust_root": rs_root,
            "match": py_root == rs_root,
            "rust_count": rs_count,
        }
        status = "MATCH" if py_root == rs_root else "MISMATCH"
        print(f"\nBit-compatibility ({check_rows:,} rows): {status}")
        if py_root != rs_root:
            print(f"  python: {py_root}\n  rust  : {rs_root}")
    finally:
        work_path.unlink(missing_ok=True)

    # Sustained run: push a real 10 GiB of bytes through the same streaming
    # path. Re-reading one file keeps the page cache warm (the best case for
    # any benchmark); the point is to hold the CPU at load long enough to see
    # steady-state throughput and thermal behaviour, which a 2-second file
    # measurement cannot show.
    sustained: dict[str, object] | None = None
    if args.sustained_gib > 0:
        largest_rows = max(row_counts)
        size_bytes = write_jsonl(work_path, largest_rows)
        size_mib = size_bytes / (1024 * 1024)
        target_mib = args.sustained_gib * 1024
        passes = max(1, math.ceil(target_mib / size_mib))

        dshap.stream_merkle_root_py(str(work_path), args.window_mb)  # warm-up
        started = time.perf_counter()
        total_mib = 0.0
        for _ in range(passes):
            dshap.stream_merkle_root_py(str(work_path), args.window_mb)
            total_mib += size_mib
        elapsed = time.perf_counter() - started

        sustained = {
            "target_gib": args.sustained_gib,
            "passes": passes,
            "file_mib": round(size_mib, 3),
            "processed_mib": round(total_mib, 3),
            "seconds": round(elapsed, 3),
            "mib_per_second": round(total_mib / elapsed, 2),
            "ten_gib_seconds": round(
                elapsed * (10 * 1024) / total_mib, 2
            ),
            "note": (
                "Measured sustained throughput over "
                f"{total_mib / 1024:.2f} GiB of JSONL in {passes} passes; "
                "the ten_gib_seconds figure normalises the measured run to "
                "exactly 10 GiB."
            ),
        }
        print(
            f"\nSustained: {total_mib / 1024:.2f} GiB in {elapsed:.2f}s "
            f"({total_mib / elapsed:.1f} MiB/s) -> 10 GiB in "
            f"{sustained['ten_gib_seconds']:.1f}s"
        )
        work_path.unlink(missing_ok=True)

    # Project 10 GiB using the largest measured size (most representative
    # steady-state throughput). Explicitly a linear projection from measured
    # throughput, not a 10 GiB file run.
    largest = max(results, key=lambda item: int(item["rows"]))  # type: ignore[arg-type]
    throughput = float(largest["mib_per_second"])
    ten_gib = 10 * 1024  # MiB
    projected_seconds = ten_gib / throughput
    projection = {
        "target_mib": ten_gib,
        "throughput_mib_per_second": throughput,
        "projected_seconds": round(projected_seconds, 2),
        "projected_minutes": round(projected_seconds / 60, 2),
        "basisRows": largest["rows"],
        "note": (
            "Linear projection from measured throughput at "
            f"{largest['rows']:,} rows. Memory is O(log N) + one "
            f"{args.window_mb} MiB window, so throughput is size-independent."
        ),
    }

    payload = {
        "hardware": {
            "cpu": cpu_model(),
            "os": f"{platform.system()} {platform.release()}",
            "arch": platform.machine(),
            "python": platform.python_version(),
            "logical_cpus": os.cpu_count(),
            "ram_gib": round(ram / 1024**3, 2) if ram else None,
        },
        "engine": {"rust_extension": str(Path(dshap.__file__).name)},
        "results": results,
        "python_reference": python_reference,
        "bit_compatibility": compatibility,
        "sustained": sustained,
        "projection_10gib": projection,
    }
    json_path = out_dir / "e2e_ingest.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    markdown_path = out_dir / "e2e_ingest.md"
    lines = [
        "<!-- generated by scripts/bench_e2e.py; do not edit by hand -->",
        "",
        f"Hardware: **{payload['hardware']['cpu']}**, "
        f"{payload['hardware']['os']} ({payload['hardware']['arch']}), "
        f"{payload['hardware']['logical_cpus']} logical CPUs, "
        f"{payload['hardware']['ram_gib']} GiB RAM.",
        "",
        "| Rows | File size | Median time | Throughput | Rows/s |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for record in results:
        lines.append(
            f"| {int(record['rows']):,} | {float(record['mib']):.1f} MiB | "
            f"{float(record['median_seconds']):.3f}s | "
            f"**{float(record['mib_per_second']):.1f} MiB/s** | "
            f"{int(float(record['rows_per_second'])):,} |"
        )
    lines.append("")
    if sustained:
        lines.append(
            f"**Sustained 10 GiB end-to-end (measured):** "
            f"{sustained['ten_gib_seconds']:.1f}s "
            f"({sustained['mib_per_second']:.1f} MiB/s) over "
            f"{sustained['processed_mib'] / 1024:.2f} GiB of JSONL in "
            f"{sustained['passes']} passes."
        )
        lines.append("")
    lines.append(
        f"**Single-file projection:** {projection['projected_seconds']:.1f}s "
        f"({projection['projected_minutes']:.1f} min) at {throughput:.1f} MiB/s, "
        "from the largest measured file. Memory is O(log N) plus one window, so "
        "throughput is size-independent."
    )
    lines += [
        "",
        f"Bit-compatibility with `dshap.manifest.merkle_root`: "
        f"**{'PASS' if compatibility and compatibility['match'] else 'FAIL'}**.",
        "",
    ]
    markdown_path.write_text("\n".join(lines), encoding="utf-8")

    print("\n" + "\n".join(lines))
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
