# -*- coding: utf-8 -*-

"""
Peptide mutation and crossover operators.

Every operator here works on the peptide state, a list of amino-acid SMILES
strings. The twelve predefined rules are pure list operations: suppression,
addition and substitution at the N-terminus, the C-terminus or inside the
sequence, plus segment duplication, inversion and translocation.

All stochastic choices are drawn from an explicit ``numpy.random.Generator``, so
a run is reproducible from a single seed.
"""

import logging
from typing import Callable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .peptide import TOPOLOGY_PREFIX
from .residues import AMINO_ACID_DF, _canonicalize_smiles, get_3L_from_smiles

logger = logging.getLogger(__name__)

__all__ = ["PeptideMutator", "PeptideGenerator", "peptide_crossover",
           "PREDEFINED_MUTATION_TYPES", "split_topology_tokens"]

#: The twelve predefined mutation rules accepted by ``add_mutation_rule``.
PREDEFINED_MUTATION_TYPES: List[str] = [
    'intra_sequence_suppression', 'n_terminal_suppression', 'c_terminal_suppression',
    'n_terminal_addition', 'c_terminal_addition', 'intra_sequence_addition',
    'inter_mutation', 'n_terminal_mutation', 'c_terminal_mutation',
    'segment_duplication', 'segment_inversion', 'segment_translocation',
]


def split_topology_tokens(state: List[str]) -> Tuple[List[str], List[str]]:
    """
    Separates residue SMILES from macrocycle topology tokens in a peptide state.

    A cyclized peptide records its ring as a reserved state element starting with
    :data:`~pepflex.peptide.peptide.TOPOLOGY_PREFIX` (see
    :mod:`pepflex.peptide.macrocycle`). Every rule in this module is a pure list
    operation on *residues*, so each one has to know which elements are not
    residues before it can decide whether it may run at all.

    Args:
        state (List[str]): A peptide evolvable state.

    Returns:
        Tuple[List[str], List[str]]: The residue SMILES in order, and the
            topology tokens in order.
    """
    residues = [item for item in state
                if not (isinstance(item, str) and item.startswith(TOPOLOGY_PREFIX))]
    tokens = [item for item in state
              if isinstance(item, str) and item.startswith(TOPOLOGY_PREFIX)]
    return residues, tokens


def _as_rng(rng: Optional[np.random.Generator]) -> np.random.Generator:
    """
    Returns a usable random generator.

    Args:
        rng (Optional[numpy.random.Generator]): A generator, or None.

    Returns:
        numpy.random.Generator: The given generator, or a fresh default one.
    """
    return rng if rng is not None else np.random.default_rng()


def peptide_crossover(parent1_smiles: List[str], parent2_smiles: List[str],
                      rng: Optional[np.random.Generator] = None
                      ) -> Tuple[List[str], List[str]]:
    """
    Performs a single-point crossover between two parent peptides.

    The cut-off point is the middle of each peptide. If a peptide has an odd
    length, a random choice decides whether the cut falls just before or just
    after the central amino acid. The resulting segments are exchanged to form
    two children.

    Args:
        parent1_smiles (List[str]): The SMILES sequence of the first parent.
        parent2_smiles (List[str]): The SMILES sequence of the second parent.
        rng (Optional[numpy.random.Generator]): Generator used for the odd-length
            cut choice. A fresh default generator is used if None.

    Returns:
        Tuple[List[str], List[str]]: The SMILES sequences of the two children.
            Empty and very short parents are handled: if both parents are empty
            both children are empty, and if exactly one is empty the non-empty
            parent is copied into the first child and the second child is empty.
    """
    generator = _as_rng(rng)
    parent1_smiles, tokens1 = split_topology_tokens(list(parent1_smiles))
    parent2_smiles, tokens2 = split_topology_tokens(list(parent2_smiles))
    if tokens1 or tokens2:
        logger.info(
            "Crossover between parents of which at least one is macrocyclic (%s); the "
            "children are linear. A ring is not inherited: its bond would have to join "
            "positions that the splice has renumbered, and which backbone bond of a "
            "head-to-tail macrocycle the cut corresponds to is undefined.",
            "+".join(tokens1 + tokens2))
    len1 = len(parent1_smiles)
    len2 = len(parent2_smiles)

    if len1 == 0 and len2 == 0:
        return ([], [])
    elif len1 == 0:
        return (list(parent2_smiles), [])
    elif len2 == 0:
        return (list(parent1_smiles), [])

    cut_point1 = len1 // 2 + int(generator.integers(0, 2)) if len1 % 2 != 0 else len1 // 2
    cut_point2 = len2 // 2 + int(generator.integers(0, 2)) if len2 % 2 != 0 else len2 // 2

    child1_smiles = list(parent1_smiles[:cut_point1]) + list(parent2_smiles[cut_point2:])
    child2_smiles = list(parent2_smiles[:cut_point2]) + list(parent1_smiles[cut_point1:])

    return (child1_smiles, child2_smiles)


class PeptideMutator:
    """
    Manages and applies mutation rules to peptide SMILES sequences.

    Supports the twelve predefined mutation types and custom, user-defined
    mutation functions. Rules are applied in the order they were added, each
    with its own probability.

    Attributes:
        mutation_rules (list): The configured rules, in order.
        default_aa_df (pd.DataFrame): The amino acid table used when a rule does
            not specify its own.
        rng (numpy.random.Generator): The generator used for every stochastic
            choice.
    """

    def __init__(self, rng: Optional[np.random.Generator] = None):
        """
        Initializes an empty mutator.

        Args:
            rng (Optional[numpy.random.Generator]): The random number generator
                used for every stochastic choice (whether a rule triggers, which
                residue or segment it hits, which replacement is drawn). Defaults
                to ``numpy.random.default_rng()``. Pass a seeded generator to
                make a run reproducible.
        """
        self.mutation_rules: List[dict] = []
        self.default_aa_df = AMINO_ACID_DF
        self.rng: np.random.Generator = _as_rng(rng)

    def add_mutation_rule(self, mutation_type: Union[str, Callable], probability: float,
                          **kwargs) -> None:
        """
        Adds a mutation rule to the mutator.

        Args:
            mutation_type (Union[str, Callable]): The type of mutation. Either a
                string naming a predefined rule (e.g. 'n_terminal_addition') or a
                callable implementing a custom one. Custom functions receive
                ``smiles_list: List[str]`` as their first argument plus
                ``**kwargs``, and return a ``List[str]``.
            probability (float): The probability (0.0 to 1.0) of applying this rule.
            **kwargs: Additional parameters specific to the rule. Predefined rules
                accept 'allowed_amino_acids_df', 'source_amino_acids_df',
                'target_amino_acids_df', 'min_length' and 'max_length'. For custom
                rules these are passed straight to the callable.

        Raises:
            ValueError: If the probability is out of range, the mutation type is
                unknown, or a supplied DataFrame lacks the required columns/index.
            TypeError: If DataFrame parameters are not pandas DataFrames, or if
                ``mutation_type`` is neither a string nor a callable.
        """
        if not (0.0 <= probability <= 1.0):
            raise ValueError("Probability must be between 0.0 and 1.0.")

        if isinstance(mutation_type, str):
            if mutation_type not in PREDEFINED_MUTATION_TYPES:
                raise ValueError(
                    f"Unknown mutation type: {mutation_type}. "
                    f"Supported types: {PREDEFINED_MUTATION_TYPES} or a callable function.")
            for key in ['allowed_amino_acids_df', 'source_amino_acids_df',
                        'target_amino_acids_df']:
                if key in kwargs:
                    if not isinstance(kwargs[key], pd.DataFrame):
                        raise TypeError(f"Parameter '{key}' must be a pandas.DataFrame.")
                    if not all(col in kwargs[key].columns
                               for col in ['SMILES', 'SMILES_Canon']):
                        raise ValueError(
                            f"The DataFrame provided for '{key}' must contain 'SMILES' "
                            "and 'SMILES_Canon' columns.")
                    if '3L' not in kwargs[key].index.names:
                        raise ValueError(
                            f"The DataFrame provided for '{key}' must have '3L' as index.")
        elif not callable(mutation_type):
            raise TypeError("mutation_type must be a string (predefined rule) or a "
                            "callable function (custom rule).")

        self.mutation_rules.append({
            'type': mutation_type,
            'probability': probability,
            'params': kwargs,
        })
        rule_name = mutation_type.__name__ if callable(mutation_type) else mutation_type
        logger.info("Rule '%s' added (probability: %s).", rule_name, probability)

    # --- Helpers -------------------------------------------------------------

    def _choice(self, items: list):
        """
        Draws one element uniformly from a list using this mutator's generator.

        Args:
            items (list): The items to choose from; must not be empty.

        Returns:
            Any: The chosen item.
        """
        return items[int(self.rng.integers(0, len(items)))]

    def _randint(self, low: int, high: int) -> int:
        """
        Draws an integer in the inclusive range [low, high].

        Args:
            low (int): Lower bound, inclusive.
            high (int): Upper bound, inclusive.

        Returns:
            int: The drawn integer.
        """
        return int(self.rng.integers(low, high + 1))

    def _get_eligible_smiles_pool(self, params: dict, param_key: str) -> list:
        """
        Returns the canonical SMILES of the eligible residues for a rule.

        Args:
            params (dict): The rule's parameters.
            param_key (str): Which DataFrame parameter to read.

        Returns:
            list: Canonical SMILES strings of the eligible residues.
        """
        if param_key in params and isinstance(params[param_key], pd.DataFrame):
            eligible_df = params[param_key]
        else:
            eligible_df = self.default_aa_df
        return eligible_df['SMILES_Canon'].tolist()

    def _get_random_target_smiles(self, params: dict, param_key: str) -> str:
        """
        Draws a random replacement residue SMILES for a rule.

        Args:
            params (dict): The rule's parameters.
            param_key (str): Which DataFrame parameter to read.

        Returns:
            str: The SMILES of the drawn residue.

        Raises:
            ValueError: If the selected DataFrame is empty.
        """
        if param_key in params and isinstance(params[param_key], pd.DataFrame):
            target_df = params[param_key]
        else:
            target_df = self.default_aa_df
        if target_df.empty:
            raise ValueError("No target amino acid available in the specified or default DataFrame.")
        return self._choice(target_df['SMILES'].tolist())

    @staticmethod
    def _describe(smiles: str) -> str:
        """
        Returns a readable label for a residue SMILES, for log messages.

        Args:
            smiles (str): The residue SMILES.

        Returns:
            str: Its 3-letter code, or the raw SMILES if unrecognized.
        """
        try:
            return get_3L_from_smiles(smiles)
        except ValueError:
            return f"unrecognized SMILES ({smiles})"

    @classmethod
    def _describe_segment(cls, smiles_list: List[str]) -> str:
        """
        Returns a readable label for a residue segment, for log messages.

        Args:
            smiles_list (List[str]): The residue SMILES of the segment.

        Returns:
            str: The hyphen-joined labels of the residues.
        """
        return '-'.join(cls._describe(s) for s in smiles_list)

    def _segment_bounds(self, smiles_list: list, params: dict, operation: str,
                        default_min: int, default_max: int) -> Optional[Tuple[int, int]]:
        """
        Resolves the start index and length of a random segment for a rule.

        Args:
            smiles_list (list): The current sequence.
            params (dict): The rule's parameters, read for 'min_length'/'max_length'.
            operation (str): Operation name, for log messages.
            default_min (int): Default minimum segment length.
            default_max (int): Default maximum segment length.

        Returns:
            Optional[Tuple[int, int]]: The start index and segment length, or None
                if no valid segment exists for this sequence and these bounds.
        """
        min_len = params.get('min_length', default_min)
        max_len = params.get('max_length', default_max)
        min_len = max(1, min_len)
        max_len = min(max_len, len(smiles_list))

        if min_len > max_len:
            logger.warning("Minimum length (%d) for %s is greater than maximum length (%d).",
                           min_len, operation, max_len)
            return None
        if len(smiles_list) < min_len:
            logger.warning("Sequence too short (%d AAs) to apply %s on a segment of "
                           "minimum length %d.", len(smiles_list), operation, min_len)
            return None

        start_idx_max = len(smiles_list) - min_len
        if start_idx_max < 0:
            logger.warning("No valid starting indices for %s of minimum length %d.",
                           operation, min_len)
            return None

        start_idx = self._randint(0, start_idx_max)
        actual_max_len = min(max_len, len(smiles_list) - start_idx)
        if actual_max_len < min_len:
            logger.warning("Cannot find a segment of valid length for %s from index %d.",
                           operation, start_idx)
            return None

        return start_idx, self._randint(min_len, actual_max_len)

    # --- The twelve predefined operators -------------------------------------

    def _apply_intra_sequence_suppression(self, smiles_list: list, params: dict) -> list:
        """
        Removes one eligible residue from inside the sequence.

        Args:
            smiles_list (list): The current residue SMILES sequence.
            params (dict): Rule parameters; 'allowed_amino_acids_df' restricts
                which residues may be removed.

        Returns:
            list: The sequence with one residue removed, or unchanged if the
                sequence is too short or holds no eligible residue.
        """
        if not smiles_list or len(smiles_list) <= 1:
            logger.warning("Sequence too short for intra-sequence suppression.")
            return smiles_list
        allowed_smiles_canon_pool = self._get_eligible_smiles_pool(params, 'allowed_amino_acids_df')
        eligible_indices = [i for i, smi in enumerate(smiles_list)
                            if _canonicalize_smiles(smi) in allowed_smiles_canon_pool]
        if not eligible_indices:
            logger.warning("No eligible amino acid for intra-sequence suppression "
                           "according to criteria.")
            return smiles_list
        idx_to_remove = self._choice(eligible_indices)
        logger.debug("Intra-sequence suppression of '%s' at index %d.",
                     self._describe(smiles_list[idx_to_remove]), idx_to_remove)
        return smiles_list[:idx_to_remove] + smiles_list[idx_to_remove + 1:]

    def _apply_terminal_suppression(self, smiles_list: list, params: dict, terminal: str) -> list:
        """
        Removes the N-terminal or C-terminal residue, if eligible.

        Args:
            smiles_list (list): The current residue SMILES sequence.
            params (dict): Rule parameters; 'allowed_amino_acids_df' restricts
                which residues may be removed.
            terminal (str): 'N' or 'C'.

        Returns:
            list: The shortened sequence, or unchanged if empty or ineligible.
        """
        if not smiles_list:
            logger.warning("Empty sequence for %s-terminal suppression.", terminal)
            return smiles_list
        target_smiles = smiles_list[0] if terminal == 'N' else smiles_list[-1]
        allowed_smiles_canon_pool = self._get_eligible_smiles_pool(params, 'allowed_amino_acids_df')
        if _canonicalize_smiles(target_smiles) not in allowed_smiles_canon_pool:
            logger.warning("The %s-terminal AA '%s' is not eligible for suppression "
                           "according to criteria.", terminal, self._describe(target_smiles))
            return smiles_list
        logger.debug("%s-terminal suppression of '%s'.", terminal, self._describe(target_smiles))
        return smiles_list[1:] if terminal == 'N' else smiles_list[:-1]

    def _apply_n_terminal_suppression(self, smiles_list: list, params: dict) -> list:
        """
        Removes the N-terminal residue, if eligible.

        Args:
            smiles_list (list): The current residue SMILES sequence.
            params (dict): Rule parameters.

        Returns:
            list: The shortened sequence, or unchanged if ineligible.
        """
        return self._apply_terminal_suppression(smiles_list, params, 'N')

    def _apply_c_terminal_suppression(self, smiles_list: list, params: dict) -> list:
        """
        Removes the C-terminal residue, if eligible.

        Args:
            smiles_list (list): The current residue SMILES sequence.
            params (dict): Rule parameters.

        Returns:
            list: The shortened sequence, or unchanged if ineligible.
        """
        return self._apply_terminal_suppression(smiles_list, params, 'C')

    def _apply_n_terminal_addition(self, smiles_list: list, params: dict) -> list:
        """
        Prepends a randomly drawn residue to the sequence.

        Args:
            smiles_list (list): The current residue SMILES sequence.
            params (dict): Rule parameters; 'target_amino_acids_df' restricts
                which residues may be added.

        Returns:
            list: The extended sequence.
        """
        new_aa_smiles = self._get_random_target_smiles(params, 'target_amino_acids_df')
        logger.debug("N-terminal addition of '%s'.", self._describe(new_aa_smiles))
        return [new_aa_smiles] + list(smiles_list)

    def _apply_c_terminal_addition(self, smiles_list: list, params: dict) -> list:
        """
        Appends a randomly drawn residue to the sequence.

        Args:
            smiles_list (list): The current residue SMILES sequence.
            params (dict): Rule parameters; 'target_amino_acids_df' restricts
                which residues may be added.

        Returns:
            list: The extended sequence.
        """
        new_aa_smiles = self._get_random_target_smiles(params, 'target_amino_acids_df')
        logger.debug("C-terminal addition of '%s'.", self._describe(new_aa_smiles))
        return list(smiles_list) + [new_aa_smiles]

    def _apply_intra_sequence_addition(self, smiles_list: list, params: dict) -> list:
        """
        Inserts a randomly drawn residue at a random position.

        Args:
            smiles_list (list): The current residue SMILES sequence.
            params (dict): Rule parameters; 'target_amino_acids_df' restricts
                which residues may be added.

        Returns:
            list: The extended sequence.
        """
        insertion_idx = self._randint(0, len(smiles_list)) if smiles_list else 0
        new_aa_smiles = self._get_random_target_smiles(params, 'target_amino_acids_df')
        logger.debug("Intra-sequence addition of '%s' at index %d.",
                     self._describe(new_aa_smiles), insertion_idx)
        mutated_list = list(smiles_list)
        mutated_list.insert(insertion_idx, new_aa_smiles)
        return mutated_list

    def _apply_inter_mutation(self, smiles_list: list, params: dict) -> list:
        """
        Substitutes one eligible residue anywhere in the sequence.

        Args:
            smiles_list (list): The current residue SMILES sequence.
            params (dict): Rule parameters; 'source_amino_acids_df' restricts
                which residues may be replaced and 'target_amino_acids_df' which
                may replace them.

        Returns:
            list: The sequence with one residue substituted, or unchanged if
                empty or holding no eligible residue.
        """
        if not smiles_list:
            logger.warning("Empty sequence for inter-sequence mutation.")
            return smiles_list
        source_smiles_canon_pool = self._get_eligible_smiles_pool(params, 'source_amino_acids_df')
        eligible_indices = [i for i, smi in enumerate(smiles_list)
                            if _canonicalize_smiles(smi) in source_smiles_canon_pool]
        if not eligible_indices:
            logger.warning("No eligible amino acid for inter-sequence mutation according "
                           "to source criteria.")
            return smiles_list
        idx_to_mutate = self._choice(eligible_indices)
        original_smiles = smiles_list[idx_to_mutate]
        new_aa_smiles = self._get_random_target_smiles(params, 'target_amino_acids_df')
        logger.debug("Inter-sequence mutation from '%s' to '%s' at index %d.",
                     self._describe(original_smiles), self._describe(new_aa_smiles),
                     idx_to_mutate)
        mutated_list = list(smiles_list)
        mutated_list[idx_to_mutate] = new_aa_smiles
        return mutated_list

    def _apply_terminal_mutation(self, smiles_list: list, params: dict, terminal: str) -> list:
        """
        Substitutes the N-terminal or C-terminal residue, if eligible.

        Args:
            smiles_list (list): The current residue SMILES sequence.
            params (dict): Rule parameters; 'source_amino_acids_df' and
                'target_amino_acids_df' restrict the substitution.
            terminal (str): 'N' or 'C'.

        Returns:
            list: The substituted sequence, or unchanged if empty or ineligible.
        """
        if not smiles_list:
            logger.warning("Empty sequence for %s-terminal mutation.", terminal)
            return smiles_list
        target_index = 0 if terminal == 'N' else len(smiles_list) - 1
        original_smiles = smiles_list[target_index]
        source_smiles_canon_pool = self._get_eligible_smiles_pool(params, 'source_amino_acids_df')
        if _canonicalize_smiles(original_smiles) not in source_smiles_canon_pool:
            logger.warning("The %s-terminal AA '%s' is not eligible as a source for mutation.",
                           terminal, self._describe(original_smiles))
            return smiles_list
        new_aa_smiles = self._get_random_target_smiles(params, 'target_amino_acids_df')
        logger.debug("%s-terminal mutation from '%s' to '%s'.", terminal,
                     self._describe(original_smiles), self._describe(new_aa_smiles))
        mutated_list = list(smiles_list)
        mutated_list[target_index] = new_aa_smiles
        return mutated_list

    def _apply_n_terminal_mutation(self, smiles_list: list, params: dict) -> list:
        """
        Substitutes the N-terminal residue, if eligible.

        Args:
            smiles_list (list): The current residue SMILES sequence.
            params (dict): Rule parameters.

        Returns:
            list: The substituted sequence, or unchanged if ineligible.
        """
        return self._apply_terminal_mutation(smiles_list, params, 'N')

    def _apply_c_terminal_mutation(self, smiles_list: list, params: dict) -> list:
        """
        Substitutes the C-terminal residue, if eligible.

        Args:
            smiles_list (list): The current residue SMILES sequence.
            params (dict): Rule parameters.

        Returns:
            list: The substituted sequence, or unchanged if ineligible.
        """
        return self._apply_terminal_mutation(smiles_list, params, 'C')

    def _apply_segment_duplication(self, smiles_list: list, params: dict) -> list:
        """
        Duplicates a random segment and reinserts it at a random position.

        Args:
            smiles_list (list): The current residue SMILES sequence.
            params (dict): Rule parameters; 'min_length' (default 1) and
                'max_length' (default half the sequence) bound the segment.

        Returns:
            list: The lengthened sequence, or unchanged if too short.
        """
        if len(smiles_list) < 2:
            logger.warning("Sequence too short for segment duplication.")
            return smiles_list
        bounds = self._segment_bounds(smiles_list, params, "segment duplication",
                                      1, len(smiles_list) // 2)
        if bounds is None:
            return smiles_list
        start_idx, segment_len = bounds
        segment_to_duplicate = smiles_list[start_idx: start_idx + segment_len]
        insertion_idx = self._randint(0, len(smiles_list))
        mutated_list = (list(smiles_list[:insertion_idx]) + list(segment_to_duplicate)
                        + list(smiles_list[insertion_idx:]))
        logger.debug("Segment duplication '%s' (index %d-%d) inserted at index %d.",
                     self._describe_segment(segment_to_duplicate), start_idx,
                     start_idx + segment_len - 1, insertion_idx)
        return mutated_list

    def _apply_segment_inversion(self, smiles_list: list, params: dict) -> list:
        """
        Reverses a random segment of the sequence in place.

        Args:
            smiles_list (list): The current residue SMILES sequence.
            params (dict): Rule parameters; 'min_length' (default 2) and
                'max_length' (default the whole sequence) bound the segment.

        Returns:
            list: The sequence with one segment reversed, or unchanged if too short.
        """
        if len(smiles_list) < 2:
            logger.warning("Sequence too short for segment inversion.")
            return smiles_list
        bounds = self._segment_bounds(smiles_list, params, "segment inversion",
                                      2, len(smiles_list))
        if bounds is None:
            return smiles_list
        start_idx, segment_len = bounds
        end_idx = start_idx + segment_len
        segment_to_invert = smiles_list[start_idx:end_idx]
        inverted_segment = segment_to_invert[::-1]
        mutated_list = list(smiles_list)
        mutated_list[start_idx:end_idx] = inverted_segment
        logger.debug("Segment inversion from '%s' to '%s' (indices %d-%d).",
                     self._describe_segment(segment_to_invert),
                     self._describe_segment(inverted_segment), start_idx, end_idx - 1)
        return mutated_list

    def _apply_segment_translocation(self, smiles_list: list, params: dict) -> list:
        """
        Moves a random segment to another position in the sequence.

        Args:
            smiles_list (list): The current residue SMILES sequence.
            params (dict): Rule parameters; 'min_length' (default 1) and
                'max_length' (default half the sequence) bound the segment.

        Returns:
            list: The reordered sequence, or unchanged if too short.
        """
        if len(smiles_list) < 3:
            logger.warning("Sequence too short for segment translocation.")
            return smiles_list
        bounds = self._segment_bounds(smiles_list, params, "segment translocation",
                                      1, len(smiles_list) // 2)
        if bounds is None:
            return smiles_list
        start_idx, segment_len = bounds
        end_idx_segment = start_idx + segment_len
        segment_to_move = smiles_list[start_idx:end_idx_segment]
        temp_list = list(smiles_list[:start_idx]) + list(smiles_list[end_idx_segment:])
        insertion_idx = self._randint(0, len(temp_list)) if temp_list else 0
        mutated_list = temp_list[:insertion_idx] + list(segment_to_move) + temp_list[insertion_idx:]
        logger.debug("Translocation of segment '%s' (from %d-%d) inserted at new position %d.",
                     self._describe_segment(segment_to_move), start_idx,
                     end_idx_segment - 1, insertion_idx)
        return mutated_list

    # --- Application ---------------------------------------------------------

    def apply_mutations(self, initial_smiles_list: list) -> list:
        """
        Applies every configured mutation rule to a peptide SMILES sequence.

        Each rule fires independently with its own probability, in the order the
        rules were added. A rule that raises is logged and skipped, leaving the
        sequence as it was.

        Args:
            initial_smiles_list (List[str]): The initial SMILES sequence.

        Returns:
            List[str]: The mutated SMILES sequence.
        """
        current_smiles_list, topology_tokens = split_topology_tokens(
            list(initial_smiles_list))
        if topology_tokens:
            logger.error(
                "Refusing to apply %d sequence rule(s) to a macrocyclic peptide (%s). "
                "The twelve predefined rules insert, delete, reverse and move residues, "
                "all of which renumber the positions a bridge refers to, and deleting a "
                "bridged residue would remove one half of a bond the state still "
                "declares. Open the macrocycle first -- the 'peptide_open_macrocycle' "
                "operator does it exactly and for free -- then mutate, then re-cyclize. "
                "The sequence is returned unchanged.",
                len(self.mutation_rules), "+".join(topology_tokens))
            return list(initial_smiles_list)
        logger.debug("Starting mutation application on sequence: %s", current_smiles_list)

        for i, rule in enumerate(self.mutation_rules):
            mutation_type = rule['type']
            probability = rule['probability']
            params = rule['params']
            rule_name = mutation_type.__name__ if callable(mutation_type) else mutation_type

            if self.rng.random() < probability:
                logger.debug("Step %d: mutation '%s' triggered.", i + 1, rule_name)
                try:
                    if isinstance(mutation_type, str):
                        method_name = f"_apply_{mutation_type.replace(' ', '_')}"
                        if hasattr(self, method_name):
                            current_smiles_list = getattr(self, method_name)(
                                current_smiles_list, params)
                        else:
                            raise ValueError(
                                f"Predefined mutation type '{mutation_type}' not implemented.")
                    else:
                        current_smiles_list = mutation_type(current_smiles_list, **params)
                        logger.debug("Custom mutation '%s' applied.", rule_name)
                except ValueError as e:
                    logger.error("Error applying '%s': %s", rule_name, e)
                except Exception as e:
                    logger.error("Unexpected error applying '%s': %s", rule_name, e)
            else:
                logger.debug("Step %d: mutation '%s' not triggered (probability %s).",
                             i + 1, rule_name, probability)

            logger.debug("Sequence after '%s': %s", rule_name, current_smiles_list)

        logger.debug("Mutation application finished.")
        return current_smiles_list


class PeptideGenerator:
    """
    Generates random peptide SMILES sequences.

    Attributes:
        default_amino_acids (list): The residue SMILES drawn from.
        rng (numpy.random.Generator): The generator used for every draw.
    """

    def __init__(self, rng: Optional[np.random.Generator] = None):
        """
        Initializes the generator from the global amino acid table.

        Args:
            rng (Optional[numpy.random.Generator]): The random number generator
                used to draw lengths and residues. Defaults to
                ``numpy.random.default_rng()``. Pass a seeded generator to make
                generation reproducible.
        """
        self.default_amino_acids = AMINO_ACID_DF['SMILES'].tolist()
        self.rng: np.random.Generator = _as_rng(rng)

    def generate_random_peptides(self, num_peptides: int, min_length: int,
                                 max_length: int) -> List[List[str]]:
        """
        Generates random peptide SMILES sequences.

        Args:
            num_peptides (int): The number of peptides to generate.
            min_length (int): The minimum length, inclusive.
            max_length (int): The maximum length, inclusive.

        Returns:
            List[List[str]]: One list of residue SMILES strings per peptide.
        """
        generated_smiles_lists = []
        for _ in range(num_peptides):
            length = int(self.rng.integers(min_length, max_length + 1))
            indices = self.rng.integers(0, len(self.default_amino_acids), size=length)
            generated_smiles_lists.append(
                [self.default_amino_acids[int(i)] for i in indices])
        return generated_smiles_lists
