"""dshap-engine: Data Shapley valuation with an oracle-backed correctness harness."""

from __future__ import annotations

from dshap._version import package_version
from dshap.exact import ExactResult, exact_shapley
from dshap.games import AdditiveGame, SyntheticGame
from dshap.gshap import GShapleyResult, IncrementalModel, gshap_shapley
from dshap.permutation import (
    PermutationResult,
    Truncation,
    draw_permutation,
    permutation_rng,
    scan_permutation,
)
from dshap.prune import (
    PruneError,
    PrunePlan,
    filter_values,
    plan_prune,
    row_position,
    write_prune_report,
    write_pruned_csv,
    write_pruned_embeddings,
)
from dshap.tmc import ShapleyResult, tmc_shapley
from dshap.value import (
    CachedValueFunction,
    DictCache,
    ValueCache,
    ValueFunction,
    subset_key,
)

__version__ = package_version()

__all__ = [
    "AdditiveGame",
    "CachedValueFunction",
    "DictCache",
    "ExactResult",
    "GShapleyResult",
    "IncrementalModel",
    "PermutationResult",
    "PruneError",
    "PrunePlan",
    "ShapleyResult",
    "SyntheticGame",
    "Truncation",
    "ValueCache",
    "ValueFunction",
    "__version__",
    "draw_permutation",
    "exact_shapley",
    "filter_values",
    "gshap_shapley",
    "package_version",
    "permutation_rng",
    "plan_prune",
    "row_position",
    "scan_permutation",
    "subset_key",
    "tmc_shapley",
    "write_prune_report",
    "write_pruned_csv",
    "write_pruned_embeddings",
]
