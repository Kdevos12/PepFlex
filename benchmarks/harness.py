# -*- coding: utf-8 -*-

"""
Running one named benchmark against one configured PepFlex setup.

The harness is deliberately thin. It owns three things that a PepFlex run does
not already own -- the oracle-call budget, the metrics, and the provenance
record -- and delegates everything else to the library: ``RoundProcessor`` drives
the generations, ``Evaluator`` runs the filters and the scoring step,
``ScoreCache`` memoises, ``RankerConfig`` ranks, and the operators are
``pepflex.molecule.graph_ops`` untouched. Nothing about the algorithm is
reimplemented here, which is the point: a benchmark that re-wrote the GA would
be testing the benchmark.

Why this is a dataclass and not a YAML file
-------------------------------------------

``pepflex.config`` can express almost all of this, and expressing a benchmark as
a configuration would be the elegant answer. One thing blocks it, and it is the
defining thing: **a configuration cannot state a call budget.**
:class:`pepflex.config.StoppingConfig` stops on ``max_rounds``,
``target_score`` or ``patience`` -- all round-based -- and the whole meaning of a
goal-directed score is "under 10,000 oracle calls". A benchmark expressed in
today's schema would be a run that happens to stop after some rounds, which is
not the same experiment. The second, smaller blocker is that the oracle is a
live Python object wrapping a budget counter, and a configuration may name only
*registered* scorers, by design, so the budget wrapper could not be handed to it.

So :class:`BenchmarkConfig` is a dataclass, it is fully serialisable, and the
harness writes it beside the results as JSON. If ``stopping.max_oracle_calls``
ever lands in ``pepflex.config``, this module becomes a thin shim over it and
the configuration becomes the source of truth -- that is the right end state and
it is a one-field change to the schema, but the schema is not this package's to
change.

What a run here can and cannot establish
----------------------------------------

**It can** establish that the operators work as a system: that a population of
molecules under PepFlex's Graph-GA mutation, crossover, filtering, ranking and
truncation moves *up* a published objective function, reproducibly, without
degenerating. That is a real test, and it is the one the unit tests cannot
perform -- a subtly broken operator still emits valid molecules.

**It cannot** establish a published result. A single seed at a reduced budget is
a smoke test. The published figures are means over several seeds at 10,000
calls from a ChEMBL starting pool; a one-seed run here differs on all three
counts, and the variance of a GA across seeds on these tasks is not small. Any
number this harness returns carries ``seeds=1`` and its real budget in the same
record for exactly that reason, and the record is the thing to quote.
"""

import json
import logging
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import metrics as _metrics
from .budget import DEFAULT_BUDGET, BudgetedOracle
from .oracles import build_oracle, get_oracle_spec
from .starting_sets import (DEFAULT_STARTING_SET, load_starting_set,
                            starting_set_digest)

logger = logging.getLogger(__name__)

__all__ = [
    "BenchmarkConfig",
    "BenchmarkResult",
    "run_benchmark",
    "write_result",
]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BenchmarkConfig:
    """
    One benchmark run, completely specified.

    Every field that can change a number is here, and :meth:`to_dict` writes all
    of them beside the results. A run is reproducible from ``seed`` alone given
    the rest of this record.

    Attributes:
        oracle (str): Slug from :func:`benchmarks.oracles.oracle_names`.
        budget (int): Hard oracle-call budget. 10,000 is the PMO convention.
        seed (int): The single seed every stochastic choice derives from.
        population_size (int): Pool ceiling, applied at truncation.
        replenish_to (int): Pool floor, applied at replenishment.
        initial_population_size (int): How many molecules are sampled from the
            starting set to begin with.
        mutation_probability (float): Per-individual chance the Graph-GA
            mutation operator is applied.
        num_crossovers (int): Crossover attempts per round.
        crossover_probability (float): Per-pair chance a crossover is attempted.
        elite_size (int): Best individuals retained unconditionally at
            truncation. Non-zero on purpose; see :meth:`describe_choices`.
        diversity_quota (int): Maximum survivors per Bemis-Murcko scaffold at
            truncation. 0 disables the quota.
        max_rounds (int): Hard round cap. The budget normally stops the run
            first; this guarantees termination if the operators stop producing.
        max_sa_score (Optional[float]): SA-score ceiling in the filter pipeline.
            None omits the SA filter.
        filter_unique (bool): Whether the filter pipeline deduplicates by
            InChIKey. False, because ``uniqueness_step`` keeps its seen-key set
            for the life of the step object and an Evaluator reused across
            rounds would reject its own survivors.
        use_cache (bool): Whether a ``ScoreCache`` sits above the budgeted
            oracle. Affects wall clock only, never the budget -- see
            :mod:`benchmarks.budget`.
        starting_set (str): Source name for :func:`load_starting_set`.
        starting_set_path (Optional[str]): Path when ``starting_set == "file"``.
        starting_set_limit (Optional[int]): Cap on the starting pool size.
        top_k (Tuple[int, ...]): The ``k`` values reported.
        auc_k (int): The ``k`` of the AUC.
        freq_log (Optional[int]): AUC block width. None asks
            :func:`benchmarks.metrics.suggested_freq_log` to pick one.
        label (str): Free-text tag written into the record, for telling a tuned
            configuration from an untuned one.
    """

    oracle: str
    budget: int = DEFAULT_BUDGET
    seed: int = 20261226
    population_size: int = 100
    replenish_to: int = 100
    initial_population_size: int = 100
    mutation_probability: float = 0.9
    num_crossovers: int = 50
    crossover_probability: float = 0.9
    elite_size: int = 5
    diversity_quota: int = 0
    max_rounds: int = 1000
    max_sa_score: Optional[float] = None
    filter_unique: bool = False
    use_cache: bool = True
    starting_set: str = DEFAULT_STARTING_SET
    starting_set_path: Optional[str] = None
    starting_set_limit: Optional[int] = None
    top_k: Tuple[int, ...] = _metrics.DEFAULT_TOP_K
    auc_k: int = 10
    freq_log: Optional[int] = None
    label: str = "default"

    def __post_init__(self) -> None:
        """
        Validates the configuration, failing loudly rather than mid-run.

        Raises:
            ValueError: On any field that would make the run meaningless.
            KeyError: If the oracle slug is unknown.
        """
        get_oracle_spec(self.oracle)  # raises KeyError with the valid slugs
        if self.budget < 1:
            raise ValueError(f"budget must be positive, got {self.budget}.")
        if self.population_size < 1:
            raise ValueError(
                f"population_size must be positive, got {self.population_size}.")
        if self.max_rounds < 1:
            raise ValueError(f"max_rounds must be positive, got {self.max_rounds}.")
        if not 0.0 <= self.mutation_probability <= 1.0:
            raise ValueError(
                f"mutation_probability must be in [0, 1], got "
                f"{self.mutation_probability}.")
        if not 0.0 <= self.crossover_probability <= 1.0:
            raise ValueError(
                f"crossover_probability must be in [0, 1], got "
                f"{self.crossover_probability}.")
        if self.elite_size < 0:
            raise ValueError(f"elite_size must not be negative, got {self.elite_size}.")
        if self.elite_size > self.population_size:
            raise ValueError(
                f"elite_size ({self.elite_size}) exceeds population_size "
                f"({self.population_size}): every survivor would be an elite.")

    @property
    def effective_freq_log(self) -> int:
        """
        Returns the AUC block width actually used.

        Returns:
            int: ``freq_log`` when set, else a width chosen for this budget.
        """
        if self.freq_log is not None:
            return self.freq_log
        return _metrics.suggested_freq_log(self.budget)

    def to_dict(self) -> Dict[str, Any]:
        """
        Serializes the configuration for the provenance record.

        Returns:
            Dict[str, Any]: Every field, JSON-ready, plus the resolved
                ``effective_freq_log`` so a reader need not recompute it.
        """
        data = asdict(self)
        data["top_k"] = list(self.top_k)
        data["effective_freq_log"] = self.effective_freq_log
        return data

    def describe_choices(self) -> Dict[str, str]:
        """
        Explains the non-obvious settings, in the record rather than only here.

        A benchmark configuration is a set of claims about how the method was
        run, and a reader who cannot see why a value was chosen cannot judge
        whether it was chosen to flatter the result. These are the four that
        are not forced.

        Returns:
            Dict[str, str]: Field name to the reason it holds its value.
        """
        return {
            "elite_size": (
                "Non-zero because _execute_truncation_step falls back to a "
                "random cull whenever its score list and population disagree; "
                "elite_size is the documented guard against losing the best "
                "molecule to that fallback. It is inert when the scores align."),
            "filter_unique": (
                "False because filters.uniqueness_step keeps its seen-InChIKey "
                "set for the life of the step object, so an Evaluator reused "
                "across rounds would reject its own survivors. Deduplication "
                "that matters for the budget happens in BudgetedOracle."),
            "use_cache": (
                "A ScoreCache above the budgeted oracle changes wall clock "
                "only. Budget accounting happens inside BudgetedOracle, which "
                "has its own dedup memory, so the reported consumption is "
                "identical with the cache off."),
            "max_rounds": (
                "A termination guarantee, not a stopping criterion. The budget "
                "is expected to stop the run; max_rounds only bounds a run "
                "whose operators have stopped producing new structures."),
        }


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkResult:
    """
    Everything one run produced, and everything needed to judge it.

    Attributes:
        config (BenchmarkConfig): The configuration that produced this.
        oracle_spec (Dict[str, Any]): The oracle's registry record, including
            whether it is GuacaMol's own implementation or a local one.
        quality (Dict[str, float]): ``top_1``/``top_10``/``top_100``,
            ``mean_top_k`` and ``n_scored``, from
            :func:`benchmarks.metrics.quality_metrics`.
        auc (float): The PMO-style AUC of the running top-``auc_k`` mean.
        trajectory (List[Tuple[int, float, float]]): The sampled curve.
        accounting (Dict[str, Any]): The budgeted oracle's own counters.
        best (List[Tuple[str, float]]): Best structures found, best first.
        rounds_run (int): Generations completed.
        wall_clock_seconds (float): Total run time.
        oracle_seconds (float): Of which spent inside the oracle.
        cache_stats (Optional[Dict[str, Any]]): The ScoreCache counters.
        final_population (List[Tuple[str, float]]): The surviving pool.
        provenance (Dict[str, Any]): Versions, platform, timestamps, digests.
        stop_reason (str): Why the run ended.
    """

    config: BenchmarkConfig
    oracle_spec: Dict[str, Any]
    quality: Dict[str, float]
    auc: float
    trajectory: List[Tuple[int, float, float]]
    accounting: Dict[str, Any]
    best: List[Tuple[str, float]]
    rounds_run: int
    wall_clock_seconds: float
    oracle_seconds: float
    cache_stats: Optional[Dict[str, Any]]
    final_population: List[Tuple[str, float]]
    provenance: Dict[str, Any]
    stop_reason: str

    @property
    def headline(self) -> float:
        """
        Returns the single number the published table carries per task.

        Returns:
            float: The unweighted mean of the top-1, top-10 and top-100 means.
        """
        return float(self.quality.get("mean_top_k", 0.0))

    def to_dict(self) -> Dict[str, Any]:
        """
        Serializes the whole result.

        Returns:
            Dict[str, Any]: JSON-ready, with the configuration and the
                explanation of its non-obvious choices embedded, so that the
                file is self-contained.
        """
        return {
            "config": self.config.to_dict(),
            "config_rationale": self.config.describe_choices(),
            "oracle": self.oracle_spec,
            "headline_mean_top_k": self.headline,
            "quality": self.quality,
            "auc": self.auc,
            "auc_k": self.config.auc_k,
            "auc_freq_log": self.config.effective_freq_log,
            "accounting": self.accounting,
            "rounds_run": self.rounds_run,
            "wall_clock_seconds": round(self.wall_clock_seconds, 3),
            "oracle_seconds": round(self.oracle_seconds, 3),
            "cache_stats": self.cache_stats,
            "stop_reason": self.stop_reason,
            "best": [{"smiles": s, "score": v} for s, v in self.best],
            "final_population": [{"smiles": s, "score": v}
                                 for s, v in self.final_population],
            "trajectory": [{"calls": c, "best": b, f"top_{self.config.auc_k}": t}
                           for c, b, t in self.trajectory],
            "provenance": self.provenance,
            "interpretation": {
                "seeds": 1,
                "comparable_to_published_table": False,
                "why_not": self._why_not_comparable(),
            },
        }


    def _why_not_comparable(self) -> str:
        """
        States, for this specific run, why it is not a published result.

        Assembled per run rather than written as one fixed sentence: a reader
        of a 10,000-call record should not be told its budget was reduced, and
        a reader of a local-oracle record must be told the stronger thing --
        that the oracle is not GuacaMol's at all.

        Returns:
            str: The caveats that actually apply here.
        """
        reasons = ["a single seed"]
        if self.config.starting_set != "file":
            reasons.append("a starting pool that is not ChEMBL "
                           "(see benchmarks.starting_sets)")
        if self.config.budget < 10_000:
            reasons.append(f"a budget of {self.config.budget} calls, below the "
                           "10,000-call convention")
        joined = "; ".join(reasons)
        if self.oracle_spec.get("source") == "guacamol":
            return (f"The oracle is GuacaMol's own implementation, unmodified, "
                    f"but this run has {joined}.")
        return ("This oracle is NOT a GuacaMol oracle -- it is defined in "
                "benchmarks.oracles -- so this number must not be compared "
                f"with the published table at all. The run also has {joined}.")


def _provenance(config: BenchmarkConfig, starting_smiles: Sequence[str]
                ) -> Dict[str, Any]:
    """
    Collects everything needed to reproduce or date a run.

    Args:
        config (BenchmarkConfig): The run's configuration.
        starting_smiles (Sequence[str]): The resolved starting pool.

    Returns:
        Dict[str, Any]: Versions, platform, the starting-pool digest and the
            UTC timestamp.
    """
    import pandas
    import rdkit

    import pepflex

    record: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "pepflex_version": getattr(pepflex, "__version__", "unknown"),
        "rdkit_version": rdkit.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pandas.__version__,
        "starting_set": config.starting_set,
        "starting_set_size": len(starting_smiles),
        "starting_set_digest": starting_set_digest(starting_smiles),
        "starting_set_caveat": (
            "Not ChEMBL. The published Graph-GA runs are seeded from a ChEMBL "
            "sample; see benchmarks.starting_sets for what the substitution "
            "costs, which on rediscovery and similarity tasks is a handicap of "
            "unknown size in the unfavourable direction."),
    }
    try:
        import guacamol
        record["guacamol_version"] = getattr(guacamol, "__version__", "unknown")
    except ImportError:
        record["guacamol_version"] = None
    return record


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

def _build_processor(config: BenchmarkConfig,
                     starting_smiles: Sequence[str],
                     oracle: BudgetedOracle,
                     rng: "np.random.Generator") -> Tuple[Any, Any, Any]:
    """
    Wires a PepFlex Graph-GA run around a budgeted oracle.

    Step order is mutation, crossover, evaluation, truncation, replenishment.
    Truncation sits immediately after evaluation deliberately: that step keeps
    the *best* individuals only while its score list still lines up with the
    population, and replenishment appending newcomers first would make the two
    disagree and degrade the cull to random.

    The mutation step is the **elitist** one, so a parent is never destroyed by
    being mutated; that is what stops the best score falling between
    generations, and it is what the molecule example in the repository
    recommends.

    Args:
        config (BenchmarkConfig): The run's configuration.
        starting_smiles (Sequence[str]): Pool the generation function samples.
        oracle (BudgetedOracle): The scoring function, budget included.
        rng (numpy.random.Generator): The one generator the run derives from.

    Returns:
        Tuple[Any, Any, Any]: ``(processor, pool_manager, cache)``; ``cache`` is
            None when ``use_cache`` is False.
    """
    from pepflex.config import RankerConfig
    from pepflex.core import Evaluator, RoundProcessor
    from pepflex.core.cache import ScoreCache, attribute_key, oracle_fingerprint
    from pepflex.core.scoring import scoring_step
    from pepflex.molecule import Molecule, filters, graph_ops
    from pepflex.molecule.diversity_keys import scaffold_key

    processor = RoundProcessor(rng=rng)

    pool_array = list(starting_smiles)

    def generate(count: int):
        """Draws replacement molecules from the starting pool, with the run's rng."""
        picks = rng.integers(0, len(pool_array), size=int(count))
        return [Molecule(pool_array[int(index)]) for index in picks]

    processor.set_generation_function(generate)

    cache = None
    if config.use_cache:
        cache = ScoreCache(key_function=attribute_key("inchikey"),
                           oracle_id=oracle_fingerprint(oracle))

    filter_steps = filters.default_filter_steps(
        unique=config.filter_unique,
        max_sa_score=config.max_sa_score,
    )
    score_step = scoring_step(oracle, input_column="smiles",
                              output_column="score",
                              key_column="inchikey", cache=cache)
    ranker = RankerConfig(kind="top_n", column="score",
                          direction="maximize").build()
    evaluator = Evaluator(evaluation_pipeline=list(filter_steps) + [score_step],
                          ranker_function=ranker, cache=cache)

    mutator = graph_ops.GraphMutator(graph_ops.graph_mutate,
                                     name="graph_mutate", rng=rng)

    processor.add_pipeline_step(
        "mutation", processor._execute_elitist_mutation_step, "graph_mutation",
        mutator=mutator,
        probability_of_application=config.mutation_probability)
    processor.add_pipeline_step(
        "crossover", processor._execute_crossover_step, "graph_crossover",
        num_crossovers=config.num_crossovers,
        crossover_probability_per_pair=config.crossover_probability,
        crossover_function=graph_ops.graph_crossover)
    processor.add_pipeline_step(
        "evaluation", processor._execute_evaluation_step, "filter_and_score",
        evaluator_instance=evaluator)
    truncation_params: Dict[str, Any] = {
        "max_size": config.population_size,
        "elite_size": config.elite_size,
    }
    if config.diversity_quota:
        truncation_params["diversity_quota"] = config.diversity_quota
        truncation_params["diversity_key"] = scaffold_key
    processor.add_pipeline_step(
        "truncation", processor._execute_truncation_step, "truncate",
        **truncation_params)
    processor.add_pipeline_step(
        "replenishment", processor._execute_replenishment_step, "replenish",
        target_size=config.replenish_to)

    return processor, evaluator, cache


def run_benchmark(config: BenchmarkConfig,
                  on_round: Optional[Callable[[int, "BudgetedOracle"], None]] = None,
                  progress_every: Optional[int] = None,
                  ) -> BenchmarkResult:
    """
    Runs one benchmark end to end and returns its measured result.

    Reproducible from ``config.seed``: the same configuration and seed produce
    the same trajectory, the same score and the same oracle-call count.

    Args:
        config (BenchmarkConfig): What to run.
        on_round (Optional[Callable[[int, BudgetedOracle], None]]): Called after
            every round with the 1-based round index and the oracle, for
            progress reporting on a long run.
        progress_every (Optional[int]): Log a line every this many oracle calls.
            None disables it.

    Returns:
        BenchmarkResult: The measured result, with its provenance.

    Raises:
        ImportError: If the oracle needs ``guacamol`` and it is unavailable.
        KeyError: If the oracle slug is unknown.
    """
    from pepflex.core import PoolManager
    from pepflex.molecule import Molecule

    spec = get_oracle_spec(config.oracle)
    raw_oracle = build_oracle(config.oracle)

    def _progress(call_index: int, smiles: str, score: float) -> None:
        if progress_every and call_index % progress_every == 0:
            logger.info("benchmarks: %s %d/%d calls, best so far %.4f",
                        config.oracle, call_index, config.budget,
                        max(s for _, s in oracle.history))

    oracle = BudgetedOracle(raw_oracle, budget=config.budget,
                            name=config.oracle,
                            on_call=_progress if progress_every else None)

    starting_smiles = load_starting_set(
        source=config.starting_set, limit=config.starting_set_limit,
        path=config.starting_set_path)

    rng = np.random.default_rng(config.seed)
    processor, evaluator, cache = _build_processor(
        config, starting_smiles, oracle, rng)

    initial_picks = rng.integers(0, len(starting_smiles),
                                 size=config.initial_population_size)
    pool = PoolManager(individual_cls=Molecule)
    for index in initial_picks:
        pool.add_individual(Molecule(starting_smiles[int(index)]))

    started = time.perf_counter()
    rounds_run = 0
    stop_reason = "max_rounds reached"

    for round_index in range(config.max_rounds):
        pool, _logs = processor.run_round(pool, f"{config.oracle}_r{round_index}")
        rounds_run += 1

        if on_round is not None:
            on_round(rounds_run, oracle)

        if oracle.exhausted or oracle.remaining == 0:
            stop_reason = "oracle budget exhausted"
            break
        if pool.get_pool_size() == 0:
            stop_reason = "population collapsed to zero"
            logger.error("benchmarks: the population collapsed in round %d; "
                         "the result below is not a valid benchmark.", rounds_run)
            break

    wall_clock = time.perf_counter() - started

    scores = oracle.scores()
    freq_log = config.effective_freq_log
    quality = _metrics.quality_metrics(scores, top_k=config.top_k)
    auc = _metrics.auc_top_k(scores, budget=config.budget, k=config.auc_k,
                             freq_log=freq_log)
    curve = _metrics.trajectory(scores, k=config.auc_k, freq_log=freq_log)

    final_population: List[Tuple[str, float]] = []
    for individual in pool.get_all_individuals():
        smiles = individual.smiles
        final_population.append((smiles, float(oracle._scores.get(smiles, float("nan")))))
    final_population.sort(key=lambda pair: (-(pair[1] if pair[1] == pair[1] else -1.0),
                                            pair[0]))

    result = BenchmarkResult(
        config=config,
        oracle_spec=spec.as_dict(),
        quality=quality,
        auc=auc,
        trajectory=curve,
        accounting=oracle.as_dict(),
        best=oracle.best(10),
        rounds_run=rounds_run,
        wall_clock_seconds=wall_clock,
        oracle_seconds=oracle.oracle_seconds,
        cache_stats=(cache.stats.as_dict() if cache is not None else None),
        final_population=final_population,
        provenance=_provenance(config, starting_smiles),
        stop_reason=stop_reason,
    )

    logger.info(
        "benchmarks: %s finished -- top_1 %.4f, top_10 %.4f, top_100 %.4f, "
        "AUC %.4f, %d/%d oracle calls, %d rounds, %.1fs.",
        config.oracle, quality.get("top_1", 0.0), quality.get("top_10", 0.0),
        quality.get("top_100", 0.0), auc, oracle.calls, config.budget,
        rounds_run, wall_clock)
    return result


def write_result(result: BenchmarkResult, directory: str,
                 filename: Optional[str] = None) -> str:
    """
    Writes a result, its configuration and its provenance to one JSON file.

    One file rather than three: a configuration separated from the numbers it
    produced is the thing that gets lost, and a result whose configuration is
    unknown is not a result.

    Args:
        result (BenchmarkResult): What to write.
        directory (str): Directory, created if absent.
        filename (Optional[str]): Defaults to
            ``<oracle>_<label>_seed<seed>_budget<budget>.json``.

    Returns:
        str: The path written.
    """
    os.makedirs(directory, exist_ok=True)
    name = filename or (
        f"{result.config.oracle}_{result.config.label}"
        f"_seed{result.config.seed}_budget{result.config.budget}.json")
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result.to_dict(), handle, indent=2, sort_keys=False)
    logger.info("benchmarks: wrote %s", path)
    return path
