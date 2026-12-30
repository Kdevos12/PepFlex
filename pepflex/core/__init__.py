# -*- coding: utf-8 -*-

"""
The chemistry-agnostic core of PepFlex.

Nothing in this subpackage knows what a peptide or a molecule is. It defines the
``Individual`` base class, the pool manager, the evaluation pipeline, the round
orchestrator, and the operator contracts that chemistry modules implement.
"""

from .cache import (CACHE_FORMAT, CACHE_FORMAT_VERSION, DEFAULT_CACHE_SIZE, MISS, CacheFormatError,
                    CacheStats, ScoreCache, StaleCacheError, attribute_key, oracle_fingerprint,
                    state_key)
from .evaluator import Evaluator
from .individual import Individual
from .parallel import (DEFAULT_BACKEND, JOBLIB_AVAILABLE, IrreproducibleParallelError,
                       UnpicklableFunctionError, check_picklable, effective_n_jobs,
                       parallel_map, parallel_mutation_step, require_joblib,
                       spawn_child_seeds)
from .pareto import (MAXIMIZE, MINIMIZE, Objective, ParetoRanker, crowding_distance,
                     dominates, hypervolume, non_dominated_sort, pareto_front,
                     pareto_front_indices)
from .operators import OPERATOR_REGISTRY, Crossover, Mutator, Operator, OperatorRegistry
from .pool import PoolManager
from .round import PoolRoundProcessor, RoundProcessor

# --- Additive export block: diversity-aware selection and checkpointing ------
from .checkpoint import (CHECKPOINT_FORMAT_VERSION, PipelineMismatchError, load_checkpoint,
                         pipeline_fingerprint, read_manifest, restore_rng_state, rng_state,
                         save_checkpoint)
from .diversity import (BACKFILL_MODES, apply_diversity_quota, count_distinct_keys,
                        group_by_key, shared_fitness, state_key)
from .scoring import (BATCH_NATIVE_ATTRIBUTE, batch_native, is_batch_native, resolve_scores,
                      scoring_step)

# --- Additive export block: provenance, lineage and run trajectory -----------
from .provenance import (ATTRIBUTION_COLUMNS, DEFAULT_MAX_DEPTH, ISSUE_CYCLE, ISSUE_ID_REUSE,
                         ISSUE_KINDS, ISSUE_MALFORMED_ENTRY, ISSUE_MISSING_PARENT,
                         ISSUE_SELF_PARENT, MATPLOTLIB_INSTALL_HINT, PROVENANCE_FILENAMES,
                         PROVENANCE_FORMAT_VERSION, RELATION_CROSSOVER, RELATION_MUTATION,
                         RELATION_REPLENISHMENT, RELATION_SELF, RELATIONS, RESERVED_FILENAMES,
                         TRAJECTORY_COLUMNS, GenerationRecord, Lineage, LineageIssue, ParentLink,
                         TrajectoryRecorder, ancestry, descendants, edge_list, format_run_report,
                         history_footprint, idle_operators, index_individuals, operator_attribution,
                         operator_name, operator_trail, parent_links, plot_operator_attribution,
                         plot_trajectory, prune_history, run_report, to_dot, to_graphml,
                         trajectory, write_provenance)

__all__ = [
    "Individual",
    "PoolManager",
    "Evaluator",
    "RoundProcessor",
    "PoolRoundProcessor",
    "Operator",
    "Mutator",
    "Crossover",
    "OperatorRegistry",
    "OPERATOR_REGISTRY",
    # pareto: multi-objective ranking
    "non_dominated_sort",
    "crowding_distance",
    "pareto_front",
    "pareto_front_indices",
    "dominates",
    "hypervolume",
    "Objective",
    "ParetoRanker",
    "MAXIMIZE",
    "MINIMIZE",
    # diversity: diversity-aware selection
    "state_key",
    "group_by_key",
    "count_distinct_keys",
    "apply_diversity_quota",
    "shared_fitness",
    "BACKFILL_MODES",
    # checkpoint: checkpointing and resumption
    "save_checkpoint",
    "load_checkpoint",
    "read_manifest",
    "pipeline_fingerprint",
    "rng_state",
    "restore_rng_state",
    "PipelineMismatchError",
    "CHECKPOINT_FORMAT_VERSION",
    # provenance: lineage, trajectory and operator attribution
    "ParentLink",
    "LineageIssue",
    "Lineage",
    "GenerationRecord",
    "index_individuals",
    "parent_links",
    "operator_name",
    "operator_trail",
    "ancestry",
    "descendants",
    "edge_list",
    "to_graphml",
    "to_dot",
    "trajectory",
    "TrajectoryRecorder",
    "operator_attribution",
    "idle_operators",
    "history_footprint",
    "prune_history",
    "run_report",
    "format_run_report",
    "write_provenance",
    "plot_trajectory",
    "plot_operator_attribution",
    "PROVENANCE_FORMAT_VERSION",
    "PROVENANCE_FILENAMES",
    "RESERVED_FILENAMES",
    "TRAJECTORY_COLUMNS",
    "ATTRIBUTION_COLUMNS",
    "DEFAULT_MAX_DEPTH",
    "ISSUE_KINDS",
    "ISSUE_MISSING_PARENT",
    "ISSUE_SELF_PARENT",
    "ISSUE_CYCLE",
    "ISSUE_MALFORMED_ENTRY",
    "ISSUE_ID_REUSE",
    "RELATIONS",
    "RELATION_MUTATION",
    "RELATION_CROSSOVER",
    "RELATION_SELF",
    "RELATION_REPLENISHMENT",
    "MATPLOTLIB_INSTALL_HINT",
]
