"""Release metadata must not drift.

The version lives in three places that humans edit by hand: ``pyproject.toml``,
the Cargo workspace, and ``CHANGELOG.md``. Every one of them has been wrong at
some point in a pre-release, and a published wheel whose version disagrees with
its changelog is unfixable on PyPI — uploads are immutable. These tests are
cheap and they catch the mistake before a tag exists.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path) -> dict[str, object]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _python_version() -> str:
    project = _load(ROOT / "pyproject.toml")["project"]
    assert isinstance(project, dict)
    version = project["version"]
    assert isinstance(version, str)
    return version


def _workspace_version() -> str:
    workspace = _load(ROOT / "Cargo.toml")["workspace"]
    assert isinstance(workspace, dict)
    package = workspace["package"]
    assert isinstance(package, dict)
    version = package["version"]
    assert isinstance(version, str)
    return version


def test_python_and_rust_versions_agree() -> None:
    assert _python_version() == _workspace_version()


@pytest.mark.parametrize("crate", ["dshap-core", "dshap-python", "dshap-stylus"])
def test_crates_inherit_the_workspace_version(crate: str) -> None:
    """A crate that hardcodes its own version is how the numbers drift apart."""
    manifest = _load(ROOT / "crates" / crate / "Cargo.toml")
    package = manifest["package"]
    assert isinstance(package, dict)
    assert package.get("version", {}).get("workspace") is True, (
        f"{crate}/Cargo.toml must use `version.workspace = true`"
    )


def test_changelog_documents_the_current_version() -> None:
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    version = _python_version()
    headings = re.findall(r"^## \[([^\]]+)\]", changelog, flags=re.MULTILINE)
    assert "Unreleased" in headings, "CHANGELOG.md must keep an [Unreleased] section"
    assert version in headings, f"CHANGELOG.md has no `## [{version}]` section"


def test_readme_does_not_promise_a_missing_file() -> None:
    """Every repo-relative markdown link in the README must resolve.

    The README is the front door, and it previously linked a BENCHMARKS file and
    documented a module that did not exist. Broken links are cheap to check.
    """
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    targets = re.findall(r"\]\(([^)#][^)]*)\)", readme)
    missing = sorted(
        target
        for target in targets
        if not target.startswith(("http://", "https://", "mailto:"))
        and not (ROOT / target.split("#", 1)[0]).exists()
    )
    assert not missing, f"README links to missing paths: {missing}"
