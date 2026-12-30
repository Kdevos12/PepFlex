# -*- coding: utf-8 -*-

"""
The two configurations: one that fits in a test suite, one that is the benchmark.

There are deliberately two, because a benchmark that cannot be run is not a
regression test and a benchmark that fits in a test suite is not a result.

``SMOKE`` -- runs in the test suite, on two cores, in seconds
    A reduced budget and a small population on a *local* oracle, so it needs no
    optional package at all. Its job is to prove the harness and the operators
    work end to end and that the score **improves over the starting
    population** -- which is the one property a unit test cannot check, because
    a subtly broken operator still emits valid molecules. It is **not** a
    result, it produces no comparable number, and the oracle it uses is not
    GuacaMol's.

``FULL`` -- the benchmark a user runs on their own hardware
    The PMO convention: 10,000 oracle calls, population 100. This is the
    configuration whose numbers could be put beside a published table, subject
    to the caveats that never go away in this workspace (one seed, and a
    starting pool that is not ChEMBL -- see :mod:`benchmarks.starting_sets`).

``MEASURED`` -- what was actually run here, and reported
    An intermediate budget chosen so that four tasks spanning four families
    complete on two cores in a bounded time. It exists as a named configuration
    rather than as a number in a report so that the run can be repeated
    exactly. Its budget is **below** the convention and its results must be
    labelled as such wherever they appear.

Timings measured in this workspace (2 cores, no GPU, RDKit 2026.09.3) are
recorded in ``benchmarks/README.md`` so a user can budget their own run rather
than discovering the cost halfway through.
"""

from typing import Dict, List, Tuple

from .budget import DEFAULT_BUDGET
from .harness import BenchmarkConfig

__all__ = [
    "REQUIRED_FAMILIES",
    "MEASURED_TASKS",
    "smoke_config",
    "measured_config",
    "full_config",
    "FULL_SUITE",
    "PRESETS",
    "build_preset",
]

#: The four task families a benchmark set must span. An operator set can pass
#: one and fail another -- a rediscovery task rewards walking a fingerprint
#: gradient, an isomer task rewards hitting an exact formula, and an MPO task
#: rewards trading one term against another -- so a single family proves little.
REQUIRED_FAMILIES: Tuple[str, ...] = ("rediscovery", "similarity", "isomer", "mpo")

#: The four GuacaMol v2 tasks measured here, one per family.
MEASURED_TASKS: Tuple[str, ...] = (
    "celecoxib_rediscovery",    # rediscovery
    "aripiprazole_similarity",  # similarity
    "isomers_c11h24",           # isomer
    "osimertinib_mpo",          # mpo
)


def smoke_config(oracle: str = "aspirin_tanimoto_local",
                 seed: int = 20261226) -> BenchmarkConfig:
    """
    Returns the fast configuration the test suite runs.

    Small on every axis that costs time: 240 oracle calls, a population of 24,
    12 crossovers a round, and a starting pool capped at 200 structures. The SA
    filter is off because it is the most expensive filter in the pipeline and
    adds nothing to a correctness check.

    Args:
        oracle (str): Oracle slug. Defaults to the local aspirin similarity
            oracle, which needs no optional package. **Not a GuacaMol oracle.**
        seed (int): The run's seed.

    Returns:
        BenchmarkConfig: The smoke configuration.
    """
    return BenchmarkConfig(
        oracle=oracle,
        budget=240,
        seed=seed,
        population_size=24,
        replenish_to=24,
        initial_population_size=24,
        num_crossovers=12,
        elite_size=2,
        max_rounds=50,
        max_sa_score=None,
        starting_set_limit=200,
        auc_k=10,
        freq_log=20,
        label="smoke",
    )


def measured_config(oracle: str, seed: int = 20261226,
                    budget: int = 2000) -> BenchmarkConfig:
    """
    Returns the configuration whose numbers this project reports.

    Identical to :func:`full_config` except for the budget, which is reduced so
    that four tasks finish on two cores. Keeping every other field the same is
    deliberate: it means the only difference between a reported number and a
    convention-budget number is the budget itself.

    Args:
        oracle (str): Oracle slug.
        seed (int): The run's seed.
        budget (int): Oracle-call budget. Defaults to 2,000, one fifth of the
            convention.

    Returns:
        BenchmarkConfig: The measured configuration.
    """
    return BenchmarkConfig(
        oracle=oracle,
        budget=budget,
        seed=seed,
        population_size=100,
        replenish_to=100,
        initial_population_size=100,
        num_crossovers=50,
        mutation_probability=0.9,
        crossover_probability=0.9,
        elite_size=5,
        max_rounds=1000,
        max_sa_score=None,
        starting_set_limit=None,
        auc_k=10,
        freq_log=None,
        label=f"measured-b{budget}",
    )


def full_config(oracle: str, seed: int = 20261226) -> BenchmarkConfig:
    """
    Returns the convention configuration: 10,000 oracle calls, population 100.

    This is what a user with their own hardware should run, and the only
    configuration here whose budget matches the published comparisons.

    Args:
        oracle (str): Oracle slug.
        seed (int): The run's seed.

    Returns:
        BenchmarkConfig: The full configuration.
    """
    return BenchmarkConfig(
        oracle=oracle,
        budget=DEFAULT_BUDGET,
        seed=seed,
        population_size=100,
        replenish_to=100,
        initial_population_size=100,
        num_crossovers=50,
        mutation_probability=0.9,
        crossover_probability=0.9,
        elite_size=5,
        max_rounds=1000,
        max_sa_score=None,
        starting_set_limit=None,
        auc_k=10,
        freq_log=None,
        label="full",
    )


#: Every GuacaMol v2 goal-directed task at the convention budget. Running this
#: whole list is what "the GuacaMol goal-directed suite" means; it is far beyond
#: what two cores can do, which is why it is a list a user runs, not a default.
def FULL_SUITE(seed: int = 20261226) -> List[BenchmarkConfig]:
    """
    Returns the complete GuacaMol v2 goal-directed suite at the full budget.

    Args:
        seed (int): The seed every task in the suite uses.

    Returns:
        List[BenchmarkConfig]: Twenty configurations, one per published task.
    """
    from .oracles import ORACLES
    return [full_config(key, seed=seed) for key, spec in ORACLES.items()
            if spec.source == "guacamol"]


#: Named presets the CLI accepts.
PRESETS: Dict[str, str] = {
    "smoke": "Fast, local oracle, 240 calls -- what the test suite runs.",
    "measured": "Population 100, reduced budget -- what this project reports.",
    "full": "Population 100, 10,000 calls -- the PMO convention.",
}


def build_preset(preset: str, oracle: str, seed: int = 20261226,
                 budget: int = 2000) -> BenchmarkConfig:
    """
    Builds a configuration from a preset name.

    Args:
        preset (str): One of :data:`PRESETS`.
        oracle (str): Oracle slug.
        seed (int): The run's seed.
        budget (int): Budget, honoured only by the ``measured`` preset.

    Returns:
        BenchmarkConfig: The configuration.

    Raises:
        ValueError: If the preset name is unknown.
    """
    if preset == "smoke":
        return smoke_config(oracle=oracle, seed=seed)
    if preset == "measured":
        return measured_config(oracle=oracle, seed=seed, budget=budget)
    if preset == "full":
        return full_config(oracle=oracle, seed=seed)
    raise ValueError(
        f"unknown preset {preset!r}; expected one of {sorted(PRESETS)}.")
