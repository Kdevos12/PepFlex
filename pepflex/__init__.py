# -*- coding: utf-8 -*-

"""
PepFlex: a modular framework for in silico screening and evolution.

The package is split in two layers:

* ``pepflex.core`` — everything that is agnostic to the kind of molecule being
  evolved: the ``Individual`` base class, the ``PoolManager``, the ``Evaluator``
  pipeline, the ``RoundProcessor`` orchestrator and the operator contracts.
* ``pepflex.peptide`` — the peptide chemistry: the amino acid table and its
  converters, the ``Peptide`` individual, the twelve list-based mutation
  operators, the single-point crossover and peptide assembly.
* ``pepflex.molecule`` — the small-molecule chemistry: the ``Molecule``
  individual, whose state is a canonical SMILES graph rather than a residue
  list, the four operator families (Graph-GA, scaffold hopping, SELFIES/STONED
  and CReM) and the filter guard rails. ``selfies`` and ``crem`` are optional
  extras, imported lazily, so this layer imports without them.

Only the most used molecule names are re-exported at the top level; the rest of
the surface, including the filter steps and the scaffold operators, lives in
``pepflex.molecule``, which is importable as a subpackage::

    from pepflex import Molecule, graph_mutate
    from pepflex.molecule import default_filter_steps, decorate_scaffold

Logging follows library convention: a ``NullHandler`` is installed on the
package root logger and ``logging.basicConfig`` is never called at import time.
Configuring handlers is the application's job. To see the traces::

    import logging
    logging.basicConfig(level=logging.INFO)      # round-level milestones
    logging.getLogger("pepflex").setLevel(logging.DEBUG)   # per-mutation traces
"""

import logging

from .core import (OPERATOR_REGISTRY, CacheStats, Crossover, Evaluator, Individual,
                   IrreproducibleParallelError, Mutator, Operator, OperatorRegistry, PoolManager,
                   PoolRoundProcessor, RoundProcessor, ScoreCache, StaleCacheError,
                   UnpicklableFunctionError, attribute_key, batch_native, is_batch_native,
                   oracle_fingerprint, parallel_map, parallel_mutation_step, resolve_scores,
                   scoring_step, spawn_child_seeds, state_key)
from .peptide import (AMINO_ACID_DF, PREDEFINED_MUTATION_TYPES, Peptide, PeptideGenerator,
                      PeptideMutator, PeptidePoolManager, add_amino_acid,
                      add_dummy_score_feature, add_length_feature, assemble_peptide,
                      convert_1L_str_to_3L, convert_1L_to_smiles_list, convert_3L_str_to_1L,
                      convert_smiles_list_to_1L, convert_smiles_list_to_3L,
                      custom_reverse_segment, filter_by_length_in_df, get_1L_from_3L,
                      get_1L_from_smiles, get_3L_from_1L, get_3L_from_smiles,
                      get_smiles_from_1L, get_smiles_from_3L, load_amino_acid_data,
                      peptide_crossover, rank_by_dummy_score_and_reconstruct,
                      save_amino_acid_data)
from .molecule import Molecule, canonical_smiles, graph_crossover, graph_mutate
from . import molecule

__version__ = "0.1.0"

# A library must not configure logging for the application that imports it.
logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    # core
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
    # oracle cache, batch and parallel evaluation
    "ScoreCache",
    "CacheStats",
    "StaleCacheError",
    "state_key",
    "attribute_key",
    "oracle_fingerprint",
    "scoring_step",
    "resolve_scores",
    "batch_native",
    "is_batch_native",
    "parallel_map",
    "parallel_mutation_step",
    "spawn_child_seeds",
    "UnpicklableFunctionError",
    "IrreproducibleParallelError",
    # peptide
    "AMINO_ACID_DF",
    "Peptide",
    "PeptidePoolManager",
    "PeptideMutator",
    "PeptideGenerator",
    "PREDEFINED_MUTATION_TYPES",
    "peptide_crossover",
    "assemble_peptide",
    "add_amino_acid",
    "get_smiles_from_3L",
    "get_1L_from_3L",
    "get_smiles_from_1L",
    "get_3L_from_1L",
    "get_1L_from_smiles",
    "get_3L_from_smiles",
    "save_amino_acid_data",
    "load_amino_acid_data",
    "convert_1L_to_smiles_list",
    "convert_smiles_list_to_3L",
    "convert_1L_str_to_3L",
    "convert_3L_str_to_1L",
    "convert_smiles_list_to_1L",
    "custom_reverse_segment",
    "add_length_feature",
    "add_dummy_score_feature",
    "filter_by_length_in_df",
    "rank_by_dummy_score_and_reconstruct",
    # molecule
    "Molecule",
    "canonical_smiles",
    "graph_crossover",
    "graph_mutate",
    "molecule",
    "__version__",
]

# --- declarative configuration layer (additive export block) ---------------
# Imported last, and at the end of the file, because pepflex.config builds on
# core, molecule *and* __version__; keeping it in one block of its own is also
# what makes this file mergeable while several agents edit it.
from . import config as config  # noqa: E402
from .config import (ConfigError, RunConfig, RunPlan, build_run,  # noqa: E402
                     dump_config, execute_run, load_config, register_scorer,
                     validate_config)

__all__ += [
    "config",
    "RunConfig",
    "RunPlan",
    "ConfigError",
    "load_config",
    "dump_config",
    "validate_config",
    "build_run",
    "execute_run",
    "register_scorer",
]

# --- provenance layer (additive export block) -------------------------------
# Reading back what a run recorded about itself: lineage, trajectory and
# operator attribution. Kept in a block of its own, at the end, for the same
# reason as the configuration block above: several agents edit this file.
from .core.provenance import (Lineage, TrajectoryRecorder, ancestry,  # noqa: E402
                              descendants, edge_list, format_run_report,
                              history_footprint, idle_operators, operator_attribution,
                              operator_name, parent_links, plot_operator_attribution,
                              plot_trajectory, prune_history, run_report, to_dot,
                              to_graphml, trajectory, write_provenance)

__all__ += [
    "ancestry",
    "descendants",
    "parent_links",
    "operator_name",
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
    "Lineage",
]
