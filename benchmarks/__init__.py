# -*- coding: utf-8 -*-

"""
End-to-end goal-directed benchmarking for PepFlex's molecule operators.

**This package is not part of the ``pepflex`` wheel, and that is deliberate.**
It lives beside the library rather than inside it because it is a *test of* the
library, not a feature of it: it pulls in an optional, unmaintained third-party
package (``guacamol``), it ships a compatibility shim for that package's
dependencies, and nothing a user imports from ``pepflex`` needs any of it. A
benchmark harness in the wheel would make every installation carry the cost of
a measurement only the project's maintainers and reviewers run. ``setuptools``
is already configured with ``packages.find`` restricted to ``pepflex*`` and
``pepflex_lib*``, so this directory is excluded without any change to
``pyproject.toml``.

Why it exists
-------------

PepFlex reimplements Graph-GA, a method with published benchmark numbers. That
is **not** evidence that the reimplementation is correct. A subtly broken
operator still produces valid molecules and plausible-looking runs -- the exact
failure mode this project has hit repeatedly, with a ring cut that duplicated
atoms, a mutation operator set in which four of twelve rules were dead code, and
a peptide assembler that silently branched. Unit tests catch none of those as a
*system*; only an end-to-end optimisation against an objective with a known
achievable range does.

Layout
------

``_compat``
    Why ``guacamol`` will not import on a current SciPy, and the one-alias shim
    that fixes it. Read this before trusting a number.
``oracles``
    The registry. GuacaMol's own twenty goal-directed v2 tasks, plus two local
    oracles that are **not** GuacaMol and are named so.
``budget``
    The hard call budget, and the reasoning behind "a cache hit is free".
``metrics``
    Top-1/10/100 means and the PMO-style AUC, each with its definition.
``starting_sets``
    Where the initial population comes from, and the largest caveat on every
    number here: it is not ChEMBL.
``harness``
    :class:`~benchmarks.harness.BenchmarkConfig`,
    :func:`~benchmarks.harness.run_benchmark`, and the provenance record.
``configs``
    The fast smoke configuration and the convention-budget one.

Usage::

    python -m benchmarks list
    python -m benchmarks run celecoxib_rediscovery --preset measured -o results/

References:
    Brown, N. et al. GuacaMol: Benchmarking Models for De Novo Molecular
    Design. *J. Chem. Inf. Model.* 2019, 59, 1096. DOI: 10.1021/acs.jcim.8b00839

    Gao, W.; Fu, T.; Sun, J.; Coley, C. W. Sample Efficiency Matters: A
    Benchmark for Practical Molecular Optimization. *NeurIPS* 2022.

    Jensen, J. H. A graph-based genetic algorithm and generative model/Monte
    Carlo tree search for the exploration of chemical space. *Chem. Sci.* 2019,
    10, 3567. DOI: 10.1039/C8SC05372C
"""

from ._compat import (GUACAMOL_INSTALL_HINT, guacamol_available,
                      guacamol_unavailable_reason)
from .budget import DEFAULT_BUDGET, BudgetedOracle, BudgetExhausted
from .configs import (FULL_SUITE, MEASURED_TASKS, PRESETS, build_preset,
                      full_config, measured_config, smoke_config)
from .harness import BenchmarkConfig, BenchmarkResult, run_benchmark, write_result
from .metrics import auc_top_k, quality_metrics, top_k_mean, trajectory
from .oracles import ORACLES, OracleSpec, build_oracle, get_oracle_spec, oracle_names
from .starting_sets import load_starting_set, starting_set_digest

__all__ = [
    "GUACAMOL_INSTALL_HINT",
    "guacamol_available",
    "guacamol_unavailable_reason",
    "DEFAULT_BUDGET",
    "BudgetedOracle",
    "BudgetExhausted",
    "ORACLES",
    "OracleSpec",
    "build_oracle",
    "get_oracle_spec",
    "oracle_names",
    "load_starting_set",
    "starting_set_digest",
    "top_k_mean",
    "quality_metrics",
    "auc_top_k",
    "trajectory",
    "BenchmarkConfig",
    "BenchmarkResult",
    "run_benchmark",
    "write_result",
    "smoke_config",
    "measured_config",
    "full_config",
    "build_preset",
    "FULL_SUITE",
    "MEASURED_TASKS",
    "PRESETS",
]
