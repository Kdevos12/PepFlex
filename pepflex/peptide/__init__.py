# -*- coding: utf-8 -*-

"""
The peptide chemistry module.

Holds the amino acid table and its converters, the ``Peptide`` individual, the
twelve list-based mutation operators, the single-point crossover, the peptide
assembly reaction and -- in :mod:`~pepflex.peptide.macrocycle` -- the
macrocyclization modes (head-to-tail lactam, disulfide bridges, side-chain
staples) with the three GA operators that make a ring an evolvable move.

``PeptidePoolManager`` lives here rather than in ``core`` because it is the one
piece of pool management that knows which class to rebuild: it is a thin
subclass of the generic ``PoolManager`` bound to ``Peptide``.
"""

from typing import Optional, Type

from ..core.individual import Individual
from ..core.pool import PoolManager
from .assembly import assemble_peptide
from .demo import (add_dummy_score_feature, add_length_feature, custom_reverse_segment,
                   filter_by_length_in_df, rank_by_dummy_score_and_reconstruct)
from .macrocycle import (CYCLIZATION_MODES, DEFAULT_MIN_RESIDUES, DEFAULT_MIN_RING_SIZE,
                         MACROCYCLE_OPERATOR_NAMES, CyclizePeptide, IntroduceCysteinePair,
                         OpenMacrocycle, backbone_residues, build_peptide_mol, cyclize,
                         cyclize_head_to_sidechain, cyclize_head_to_tail,
                         cyclize_sidechain_lactam, cyclize_sidechain_to_tail, cyclize_state,
                         cysteine_residue_indices, enumerate_disulfide_pairings,
                         form_disulfide, introduce_cysteine_pair_state, is_cyclic_state,
                         join_state, make_topology_token, open_state, parse_topology_token,
                         reduce_disulfides, residue_count, split_state, strip_topology,
                         topologies_of_state)
from .mutators import (PREDEFINED_MUTATION_TYPES, PeptideGenerator, PeptideMutator,
                       peptide_crossover, split_topology_tokens)
from .peptide import TOPOLOGY_PREFIX, Peptide
from .residues import (AMINO_ACID_DF, add_amino_acid, convert_1L_str_to_3L,
                       convert_1L_to_smiles_list, convert_3L_str_to_1L,
                       convert_smiles_list_to_1L, convert_smiles_list_to_3L,
                       get_1L_from_3L, get_1L_from_smiles, get_3L_from_1L,
                       get_3L_from_smiles, get_smiles_from_1L, get_smiles_from_3L,
                       load_amino_acid_data, save_amino_acid_data)


class PeptidePoolManager(PoolManager):
    """
    A ``PoolManager`` bound to ``Peptide``.

    Kept as a subclass alias so that existing user code, which calls
    ``add_peptide`` / ``get_all_peptides`` and expects ``from_dataframe`` to
    rebuild peptides without being told which class to use, keeps working.
    """

    DEFAULT_INDIVIDUAL_CLS: Optional[Type[Individual]] = Peptide


__all__ = [
    "AMINO_ACID_DF",
    "Peptide",
    "PeptidePoolManager",
    "PeptideMutator",
    "PeptideGenerator",
    "PREDEFINED_MUTATION_TYPES",
    "peptide_crossover",
    "split_topology_tokens",
    "assemble_peptide",
    # --- macrocyclization ---
    "TOPOLOGY_PREFIX",
    "CYCLIZATION_MODES",
    "DEFAULT_MIN_RESIDUES",
    "DEFAULT_MIN_RING_SIZE",
    "MACROCYCLE_OPERATOR_NAMES",
    "CyclizePeptide",
    "OpenMacrocycle",
    "IntroduceCysteinePair",
    "backbone_residues",
    "residue_count",
    "cysteine_residue_indices",
    "enumerate_disulfide_pairings",
    "cyclize",
    "cyclize_head_to_tail",
    "form_disulfide",
    "cyclize_sidechain_lactam",
    "cyclize_head_to_sidechain",
    "cyclize_sidechain_to_tail",
    "reduce_disulfides",
    "make_topology_token",
    "parse_topology_token",
    "split_state",
    "join_state",
    "strip_topology",
    "is_cyclic_state",
    "topologies_of_state",
    "build_peptide_mol",
    "cyclize_state",
    "open_state",
    "introduce_cysteine_pair_state",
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
]
