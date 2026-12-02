"""Package version lookup that never invents a number."""

from __future__ import annotations

from importlib import metadata

_DISTRIBUTION = "dshap-engine"


def package_version() -> str:
    """Return the installed distribution version, or a local-build marker."""
    try:
        return metadata.version(_DISTRIBUTION)
    except metadata.PackageNotFoundError:
        return "0.0.0+unknown"
