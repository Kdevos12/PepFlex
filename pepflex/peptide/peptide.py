# -*- coding: utf-8 -*-

"""
The ``Peptide`` individual.

A peptide's evolvable state is a list of amino-acid SMILES strings, one per
residue, in N to C order. The 1-letter and 3-letter representations are derived
from it through the global amino acid table.

The state may additionally carry **topology tokens**: reserved elements starting
with :data:`TOPOLOGY_PREFIX` that record a cyclization, such as
``"!topology:head_to_tail"`` or ``"!topology:disulfide:0-3"``. They are split off
on the way in, so ``smiles_sequence``, ``length`` and the 1L/3L representations
always hold pure residues and every linear code path is unaffected: a linear
peptide carries no token and its state is exactly what it always was. The token
grammar, the chemistry that realizes it and the reasoning behind encoding
topology in the state rather than in a subclass all live in
:mod:`pepflex.peptide.macrocycle`.
"""

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

from ..core.individual import Individual
from .residues import get_1L_from_smiles, get_3L_from_smiles

logger = logging.getLogger(__name__)

__all__ = ["Peptide", "TOPOLOGY_PREFIX"]

#: Prefix marking a state element as a topology token rather than a residue.
#:
#: ``!`` cannot begin a SMILES string, so a token can never be confused with a
#: residue. The constant lives here, with the class that owns the evolvable
#: state, and is consumed by :mod:`pepflex.peptide.macrocycle` (which builds and
#: decodes the tokens) and :mod:`pepflex.peptide.mutators` (which refuses to run
#: sequence rules on a state carrying one).
TOPOLOGY_PREFIX: str = "!topology:"


class Peptide(Individual):
    """
    Represents a single peptide with its SMILES sequence, metadata and history.

    Attributes:
        smiles_sequence (list): The amino-acid SMILES strings, N to C.
        length (int): Number of residues, kept in step with the sequence.
        individual_id (str): Unique identifier; also readable as ``peptide_id``.
    """

    ID_FIELD = "peptide_id"

    def __init__(self, smiles_sequence: list, peptide_id: Optional[str] = None,
                 creation_date: Optional[datetime] = None, history: Optional[list] = None,
                 source_generation_params: Optional[dict] = None,
                 individual_id: Optional[str] = None):
        """
        Initializes a Peptide object.

        Args:
            smiles_sequence (list): A list of SMILES strings representing the
                amino acid sequence.
            peptide_id (Optional[str]): Unique identifier for the peptide.
                Generated if None.
            creation_date (Optional[datetime]): Timestamp of creation. Defaults
                to now.
            history (Optional[list]): A list of dictionaries detailing events in
                the peptide's lifecycle.
            source_generation_params (Optional[dict]): Parameters related to how
                the peptide was generated.
            individual_id (Optional[str]): Generic alias of ``peptide_id``, for
                code written against the ``Individual`` base class. Ignored if
                ``peptide_id`` is given.
        """
        super().__init__(
            individual_id=peptide_id if peptide_id else individual_id,
            creation_date=creation_date,
            history=history,
            source_generation_params=source_generation_params,
        )
        # Parquet and JSON hand the sequence back as a numpy array; normalize it
        # so that the state is always a list and comparisons stay element-wise.
        sequence = (smiles_sequence if isinstance(smiles_sequence, list)
                    else list(smiles_sequence))
        self.smiles_sequence, self.topology = self._split_topology(sequence)
        self.length = len(self.smiles_sequence)

        self._one_letter_sequence: Optional[str] = None
        self._three_letter_sequence: Optional[str] = None
        self.set_sequences_from_global_converter()

    # --- Topology -----------------------------------------------------------

    @staticmethod
    def _split_topology(sequence: List[str]):
        """
        Separates residue SMILES from topology tokens in an incoming state.

        Args:
            sequence (List[str]): A state as handed to the constructor or to
                ``set_state``, possibly carrying topology tokens.

        Returns:
            Tuple[List[str], Tuple[str, ...]]: The residues in order, and the
                topology tokens in order, deduplicated.
        """
        residues: List[str] = []
        tokens: List[str] = []
        for item in sequence:
            if isinstance(item, str) and item.startswith(TOPOLOGY_PREFIX):
                if item not in tokens:
                    tokens.append(item)
            else:
                residues.append(item)
        return residues, tuple(tokens)

    @property
    def is_cyclic(self) -> bool:
        """
        Reports whether this peptide declares any cyclic topology.

        Returns:
            bool: True if the peptide carries at least one topology token.
        """
        return bool(self.topology)

    # --- Backwards-compatible identifier ------------------------------------

    @property
    def peptide_id(self) -> str:
        """
        Alias of ``individual_id``, kept so existing user code keeps working.

        Returns:
            str: The unique identifier of this peptide.
        """
        return self.individual_id

    @peptide_id.setter
    def peptide_id(self, value: str) -> None:
        self.individual_id = value

    # --- Derived representations --------------------------------------------

    def set_sequences_from_global_converter(self) -> None:
        """
        Recomputes the 1-letter and 3-letter representations.

        Sequences containing SMILES absent from the global amino acid table are
        marked "N/A" and the failure is recorded in the peptide's history.
        """
        try:
            self._one_letter_sequence = "".join(
                [get_1L_from_smiles(s) for s in self.smiles_sequence])
            self._three_letter_sequence = "-".join(
                [get_3L_from_smiles(s) for s in self.smiles_sequence])
        except ValueError as e:
            error_message = (f"Failed to convert SMILES sequence to 1L/3L: {e}. "
                             f"Sequence: {self.smiles_sequence}")
            self.add_history_entry("conversion_error", {"message": error_message})
            self._one_letter_sequence = "N/A"
            self._three_letter_sequence = "N/A"
            logger.warning("Peptide %s has invalid amino acids. Marked as N/A.",
                           self.individual_id[:8])

    @property
    def one_letter_sequence(self) -> str:
        """
        Returns the 1-letter code sequence.

        Returns:
            str: The 1-letter sequence, or "N/A" if it could not be derived.
        """
        return self._one_letter_sequence

    @property
    def three_letter_sequence(self) -> str:
        """
        Returns the 3-letter code sequence.

        Returns:
            str: The hyphen-separated 3-letter sequence, or "N/A".
        """
        return self._three_letter_sequence

    # --- Evolvable state protocol -------------------------------------------

    def get_state(self) -> List[str]:
        """
        Returns the evolvable state: a copy of the residue SMILES list.

        Returns:
            List[str]: An independent copy of ``smiles_sequence``, with any
                topology token appended after the residues.
        """
        return list(self.smiles_sequence) + list(self.topology)

    def set_state(self, state: List[str]) -> None:
        """
        Replaces the residue sequence and refreshes the derived representations.

        Args:
            state (List[str]): The new list of residue SMILES strings, optionally
                followed by topology tokens.
        """
        self.smiles_sequence, self.topology = self._split_topology(list(state))
        self.length = len(self.smiles_sequence)
        self.set_sequences_from_global_converter()

    @classmethod
    def from_state(cls, state: List[str], **kwargs) -> "Peptide":
        """
        Builds a new peptide from a residue SMILES list.

        Args:
            state (List[str]): The residue SMILES strings, N to C.
            **kwargs: Generic constructor arguments, such as
                ``source_generation_params``.

        Returns:
            Peptide: The new peptide.
        """
        return cls(smiles_sequence=list(state), **kwargs)

    @classmethod
    def default_crossover(cls, state_a: List[str], state_b: List[str],
                          rng: Optional[np.random.Generator] = None) -> List[List[str]]:
        """
        Single-point crossover between two residue sequences.

        Args:
            state_a (List[str]): Residue sequence of the first parent.
            state_b (List[str]): Residue sequence of the second parent.
            rng (Optional[numpy.random.Generator]): Generator used to decide, for
                odd-length parents, whether the cut falls before or after the
                central residue.

        Returns:
            List[List[str]]: The two child sequences.
        """
        from .mutators import peptide_crossover
        child_a, child_b = peptide_crossover(state_a, state_b, rng=rng)
        return [child_a, child_b]

    # --- History and serialization ------------------------------------------

    def _history_state_fields(self) -> Dict[str, Any]:
        """
        Records the residue count before and after the event.

        Returns:
            Dict[str, Any]: The ``original_length`` and ``new_length`` fields.
        """
        return {"original_length": self.length, "new_length": len(self.smiles_sequence)}

    def _on_history_entry_added(self) -> None:
        """Keeps the cached ``length`` in step with the sequence."""
        self.length = len(self.smiles_sequence)

    def _state_dict(self) -> Dict[str, Any]:
        """
        Returns the peptide-specific serialized fields.

        The ``smiles_sequence`` field carries the full evolvable state -- the
        residues followed by any topology token -- rather than the residues
        alone, so that a macrocycle survives a save/load cycle without a new
        column. For a linear peptide the two are identical, which is why the
        serialized key set is unchanged.

        Returns:
            Dict[str, Any]: The state and its derived representations.
        """
        return {
            "smiles_sequence": self.get_state(),
            "one_letter_sequence": self.one_letter_sequence,
            "three_letter_sequence": self.three_letter_sequence,
            "length": self.length,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "Peptide":
        """
        Creates a Peptide object from a dictionary representation.

        The stored 1-letter and 3-letter sequences are restored verbatim when
        present, rather than recomputed, so that peptides holding non-canonical
        residues survive a save/load cycle unchanged.

        Args:
            data (Dict): A dictionary containing peptide data.

        Returns:
            Peptide: A new Peptide instance.
        """
        peptide = cls(
            smiles_sequence=data["smiles_sequence"],
            peptide_id=cls._read_id(data),
            creation_date=cls._read_creation_date(data),
            history=data.get("history", []),
            source_generation_params=data.get("source_generation_params", {}),
        )

        if data.get("one_letter_sequence") is not None:
            peptide._one_letter_sequence = data.get("one_letter_sequence")
        if data.get("three_letter_sequence") is not None:
            peptide._three_letter_sequence = data.get("three_letter_sequence")
        return peptide

    def __repr__(self) -> str:
        topology = f", topology={'+'.join(self.topology)}" if self.topology else ""
        return (f"Peptide(ID={self.individual_id[:8]}, "
                f"1L={self.one_letter_sequence}, len={self.length}{topology})")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Peptide):
            return NotImplemented
        return self.individual_id == other.individual_id

    def __hash__(self) -> int:
        return hash(self.individual_id)
