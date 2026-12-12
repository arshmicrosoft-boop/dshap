#!/usr/bin/env python3
"""
Guided setup for dshap — checks prerequisites, builds the PyO3 extension, and
verifies everything works before you rely on it.

Run it once after cloning:

    python tools/bootstrap.py              # interactive; asks before changing anything
    python tools/bootstrap.py --yes        # non-interactive, accept defaults
    python tools/bootstrap.py --check-only # report only, change nothing
    python tools/bootstrap.py --skip-contracts  # skip the Foundry/Noir section

Exit code is 0 when every required step passes, 1 otherwise.

This file is deliberately *not* named ``setup.py``. The package build backend is
hatchling (with maturin for the extension) and is configured entirely in
``pyproject.toml``; a root-level ``setup.py`` makes ``pip install .``,
``python -m build`` and every editor assume a setuptools build that does not
exist here. The name is the whole problem, so the name changed.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

# This file lives in tools/, so the repository root is one level up.
ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv"
DIST = ROOT / "dist"
CONTRACTS = ROOT / "contracts"
OPENZEPPELIN = CONTRACTS / "lib" / "openzeppelin-contracts"
PREFERS_UV = shutil.which("uv") is not None

OK, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"
USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def paint(text: str, color: str) -> str:
    codes = {"green": "32", "yellow": "33", "red": "31", "cyan": "36", "bold": "1"}
    if not USE_COLOR:
        return text
    return f"\033[{codes.get(color, '0')}m{text}\033[0m"


def banner(text: str) -> None:
    print()
    print(paint(f"== {text} ==", "bold"))


@dataclass
class Results:
    rows: list[tuple[str, str, str]] = field(default_factory=list)

    def add(self, item: str, status: str, detail: str = "") -> None:
        self.rows.append((item, status, detail))
        tag = {"PASS": paint("PASS", "green"), "WARN": paint("WARN", "yellow"),
               "FAIL": paint("FAIL", "red"), "SKIP": paint("SKIP", "cyan")}[status]
        line = f"  [{tag}] {item}"
        if detail:
            line += f"  - {detail}"
        print(line)

    @property
    def ok(self) -> bool:
        return all(status != FAIL for _, status, _ in self.rows)


def run(cmd: list[str], cwd: Path | None = None) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            cmd, cwd=cwd or ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        )
    except FileNotFoundError:
        return False, f"command not found: {cmd[0]}"
    return proc.returncode == 0, proc.stdout.strip()


def which(name: str) -> str | None:
    return shutil.which(name)


def ask_yes(args: argparse.Namespace, prompt: str, default: bool = True) -> bool:
    if args.yes:
        return True
    if args.check_only:
        return False
    suffix = "[Y/n]" if default else "[y/N]"
    answer = input(f"  {prompt} {suffix} ").strip().lower()
    if not answer:
        return default
    return answer in ("y", "yes")


def venv_python() -> Path:
    if platform.system() == "Windows":
        return VENV / "Scripts" / "python.exe"
    return VENV / "bin" / "python"


# ---------------------------------------------------------------- checks

def check_python(args, results: Results) -> None:
    v = sys.version_info
    detail = f"{platform.python_version()} on {platform.system()} {platform.machine()}"
    if v >= (3, 11):
        results.add("Python >= 3.11", OK, detail)
    else:
        results.add("Python >= 3.11", FAIL, f"{detail} — install Python 3.12 from python.org")


def check_rust(args, results: Results) -> None:
    cargo = which("cargo")
    rustc = which("rustc")
    if cargo and rustc:
        _, version = run(["cargo", "--version"])
        results.add("Rust toolchain", OK, version)
    else:
        results.add("Rust toolchain", FAIL,
                    "install from https://rustup.rs (needed to build the PyO3 extension)")


def check_uv(args, results: Results) -> None:
    if which("uv"):
        _, version = run(["uv", "--version"])
        results.add("uv (dependency resolver)", OK, version)
    else:
        results.add("uv (dependency resolver)", WARN,
                    "not found; will fall back to plain pip + venv "
                    "(pip install -e .). Install with: pip install uv")


def check_forge(args, results: Results) -> None:
    if which("forge"):
        _, version = run(["forge", "--version"])
        results.add("Foundry (forge)", OK, version.splitlines()[0] if version else "found")
    else:
        results.add("Foundry (forge)", WARN,
                    "optional; needed for contracts. Install: "
                    "curl -L https://foundry.paradigm.xyz | bash && foundryup")


def check_noir(args, results: Results) -> None:
    if which("nargo"):
        _, version = run(["nargo", "--version"])
        results.add("Noir (nargo)", OK, version)
    else:
        results.add("Noir (nargo)", WARN,
                    "optional; needed for the ZK circuit. Install: "
                    "https://noir-lang.org/docs/getting_started/installation")


def check_git(args, results: Results) -> None:
    if which("git"):
        results.add("git", OK)
    else:
        results.add("git", WARN, "optional for setup, required to clone/contribute")


# ---------------------------------------------------------------- steps

def sync_environment(args, results: Results) -> bool:
    if args.check_only:
        results.add("Sync dependencies", SKIP, "--check-only")
        return True

    if PREFERS_UV:
        ok, out = run(["uv", "sync", "--frozen", "--extra", "api", "--python", "3.12"])
        if not ok:
            results.add("Sync dependencies (uv)", FAIL, out.splitlines()[-1] if out else "uv sync failed")
            return False
        results.add("Sync dependencies (uv --frozen --extra api)", OK)
        return True

    # Fallback: plain venv + pip
    if not VENV.exists():
        ok, out = run([sys.executable, "-m", "venv", str(VENV)])
        if not ok:
            results.add("Create virtualenv", FAIL, out)
            return False
    py = str(venv_python())
    ok, out = run([py, "-m", "pip", "install", "--upgrade", "pip"])
    if not ok:
        results.add("Upgrade pip", FAIL, out)
        return False
    ok, out = run([py, "-m", "pip", "install", "-e", ".[api]"])
    if not ok:
        results.add("pip install -e .[api]", FAIL, out.splitlines()[-1] if out else "")
        return False
    results.add("Install dshap-engine (pip)", OK)
    return True


def build_extension(args, results: Results) -> bool:
    if args.check_only:
        results.add("Build PyO3 extension", SKIP, "--check-only")
        return True

    py = str(venv_python()) if VENV.exists() else sys.executable

    if PREFERS_UV:
        ok, out = run(["uv", "pip", "install", "maturin"])
        if not ok:
            results.add("Install maturin", FAIL, out)
            return False
        cmd = ["uv", "run", "maturin", "build", "--release",
               "--manifest-path", "crates/dshap-python/Cargo.toml", "--out", "dist"]
    else:
        ok, out = run([py, "-m", "pip", "install", "maturin"])
        if not ok:
            results.add("Install maturin", FAIL, out)
            return False
        cmd = [py, "-m", "maturin", "build", "--release",
               "--manifest-path", "crates/dshap-python/Cargo.toml", "--out", "dist"]

    ok, out = run(cmd)
    if not ok:
        tail = out.splitlines()[-1] if out else "maturin build failed"
        results.add("Build dshap_python wheel", FAIL, tail)
        return False
    wheels = sorted(DIST.glob("dshap_python-*.whl"))
    if not wheels:
        results.add("Build dshap_python wheel", FAIL, "no wheel produced in dist/")
        return False
    wheel = wheels[-1]

    if PREFERS_UV:
        ok, out = run(["uv", "pip", "install", "--force-reinstall", "--no-deps", str(wheel)])
    else:
        ok, out = run([py, "-m", "pip", "install", "--force-reinstall", "--no-deps", str(wheel)])
    if not ok:
        results.add("Install dshap_python wheel", FAIL, out.splitlines()[-1] if out else "")
        return False
    results.add("Build & install dshap_python", OK, wheel.name)
    return True


def smoke_test(args, results: Results) -> None:
    if args.check_only:
        results.add("Smoke test (import + Merkle root)", SKIP, "--check-only")
        return

    if PREFERS_UV:
        cmd = ["uv", "run", "python"]
    else:
        cmd = [str(venv_python())] if VENV.exists() else [sys.executable]

    code = r"""
import json, tempfile, os
import dshap
import dshap_python

row = json.dumps({"id": 1, "x": [1.0, 2.0], "label": "a"}).encode() + b"\n" * 3
with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
    f.write(row)
    path = f.name
try:
    root, n = dshap_python.stream_merkle_root_py(path, window_mb=1)
    assert n == 1, n
    hashes = [h for _, h in dshap_python.hash_file_lines(path)]
    print("dshap module:", dshap.__file__)
    print("rows:", n, "root:", root[:16] + "...")
finally:
    os.unlink(path)
"""
    ok, out = run(cmd + ["-c", code])
    if ok:
        results.add("Smoke test", OK, "extension imports; stream_merkle_root_py works")
    else:
        results.add("Smoke test", FAIL, (out or "unknown error").splitlines()[-1])


def check_contracts(args, results: Results) -> None:
    if args.skip_contracts:
        results.add("Contracts (Foundry)", SKIP, "--skip-contracts")
        return
    if args.check_only:
        state = "dependency present" if OPENZEPPELIN.exists() else "dependency MISSING (contracts/lib)"
        results.add("Contracts (Foundry)", WARN if not OPENZEPPELIN.exists() else OK, state)
        return
    if not which("forge"):
        results.add("Contracts (Foundry)", SKIP, "forge not installed")
        return
    if not OPENZEPPELIN.exists():
        if not ask_yes(args, "OpenZeppelin dependency missing. Install into contracts/lib now?", default=True):
            results.add("Contracts dependency", WARN, "skipped; run: cd contracts && forge install OpenZeppelin/openzeppelin-contracts@v5.0.0 --no-git")
            return
        ok, out = run(["forge", "install", "OpenZeppelin/openzeppelin-contracts@v5.0.0", "--no-git"], cwd=CONTRACTS)
        if not ok:
            results.add("Contracts dependency", FAIL, out.splitlines()[-1] if out else "forge install failed")
            return
        results.add("Contracts dependency", OK, "OpenZeppelin v5.0.0")
    ok, out = run(["forge", "build"], cwd=CONTRACTS)
    if ok:
        results.add("forge build", OK)
    else:
        results.add("forge build", FAIL, out.splitlines()[-1] if out else "compile error")


def main() -> int:
    parser = argparse.ArgumentParser(description="Guided setup for dshap")
    parser.add_argument("--yes", "-y", action="store_true", help="accept defaults for all prompts")
    parser.add_argument("--check-only", action="store_true", help="report environment only; change nothing")
    parser.add_argument("--skip-contracts", action="store_true", help="skip the Foundry/contracts section")
    args = parser.parse_args()

    print(paint("dshap guided setup", "bold"))
    print(f"root: {ROOT}")
    if args.check_only:
        print(paint("(check-only mode: nothing will be modified)", "cyan"))
    # Avoid cp1252 crashes on Windows when printing unicode.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    results = Results()

    banner("Prerequisites")
    check_python(args, results)
    check_rust(args, results)
    check_uv(args, results)
    check_git(args, results)
    check_forge(args, results)
    check_noir(args, results)

    banner("Python environment & extension")
    if sync_environment(args, results):
        build_extension(args, results)
        smoke_test(args, results)
    else:
        results.add("Python environment", FAIL, "aborting remaining Python steps")

    banner("Contracts (optional)")
    check_contracts(args, results)

    banner("Summary")
    for item, status, detail in results.rows:
        print(f"  {status:4}  {item}{(' — ' + detail) if detail else ''}")
    failures = sum(1 for _, s, _ in results.rows if s == FAIL)
    warnings = sum(1 for _, s, _ in results.rows if s == WARN)
    print()
    if failures:
        print(paint(f"{failures} required step(s) failed. Fix the items marked FAIL above.", "red"))
        return 1
    print(paint(f"Setup complete. {warnings} optional item(s) need attention.", "green"))
    print("Next: uv run pytest   |   see README.md -> Verify it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
