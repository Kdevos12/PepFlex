# -*- coding: utf-8 -*-

"""
Deprecated compatibility shim for the legacy ``pepflex_lib`` module.

The framework now lives in the :mod:`pepflex` package, split into
``pepflex.core`` (chemistry-agnostic) and ``pepflex.peptide`` (peptide
chemistry). This module re-exports every name the old single-file module
exported, so that scripts written against ``pip install pepflex==0.0.4`` keep
working unchanged, and emits a ``DeprecationWarning`` pointing at the new
package.

Migration is a one-line change::

    from pepflex_lib import Peptide, PeptideMutator   # old
    from pepflex import Peptide, PeptideMutator       # new
"""

import warnings

from pepflex.core import (OPERATOR_REGISTRY, Crossover, Evaluator, Individual, Mutator,
                          Operator, OperatorRegistry, PoolManager, PoolRoundProcessor,
                          RoundProcessor)
from pepflex.peptide import (PREDEFINED_MUTATION_TYPES, Peptide, PeptideGenerator,
                             PeptideMutator, PeptidePoolManager, add_amino_acid,
                             add_dummy_score_feature, add_length_feature, assemble_peptide,
                             convert_1L_str_to_3L, convert_1L_to_smiles_list,
                             convert_3L_str_to_1L, convert_smiles_list_to_1L,
                             convert_smiles_list_to_3L, custom_reverse_segment,
                             filter_by_length_in_df, get_1L_from_3L, get_1L_from_smiles,
                             get_3L_from_1L, get_3L_from_smiles, get_smiles_from_1L,
                             get_smiles_from_3L, load_amino_acid_data, peptide_crossover,
                             rank_by_dummy_score_and_reconstruct, save_amino_acid_data)
from pepflex.peptide.residues import AllChem, Chem, Descriptors, _canonicalize_smiles, rdmolops

warnings.warn(
    "pepflex_lib is deprecated and will be removed in a future release; "
    "import from the 'pepflex' package instead "
    "(e.g. 'from pepflex import Peptide' or 'from pepflex.peptide import Peptide').",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "AMINO_ACID_DF",
    "Peptide",
    "PeptidePoolManager",
    "PeptideMutator",
    "Evaluator",
    "PoolRoundProcessor",
    "PeptideGenerator",
    "assemble_peptide",
    "peptide_crossover",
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
    # New generic layer, also reachable from here for convenience.
    "Individual",
    "PoolManager",
    "RoundProcessor",
    "Operator",
    "Mutator",
    "Crossover",
    "OperatorRegistry",
    "OPERATOR_REGISTRY",
    "PREDEFINED_MUTATION_TYPES",
]


def __getattr__(name: str):
    """
    Forwards the mutable globals to their new home.

    ``AMINO_ACID_DF`` is rebound by ``load_amino_acid_data``, so it is resolved
    lazily rather than copied at import time; otherwise this shim would hand out
    a stale table after a load.

    Args:
        name (str): The attribute requested on this module.

    Returns:
        Any: The attribute as it currently stands in ``pepflex.peptide.residues``.

    Raises:
        AttributeError: If the name is not exported by this module.
    """
    if name == "AMINO_ACID_DF":
        from pepflex.peptide import residues
        return residues.AMINO_ACID_DF
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
