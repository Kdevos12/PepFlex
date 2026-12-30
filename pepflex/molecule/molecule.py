# -*- coding: utf-8 -*-

"""
The ``Molecule`` individual: a small organic molecule as an evolvable graph.

Where :class:`~pepflex.peptide.peptide.Peptide` carries a *list* of amino-acid
SMILES, a ``Molecule`` carries a *graph*. That difference drives every design
decision in this module:

* **The canonical SMILES string is the truth**, and the RDKit ``Mol`` is a lazy
  cache that is never serialized. The round processor deep-copies the whole
  population once per round, and an RDKit ``Mol`` is both expensive to copy and
  not picklable in a way we want to depend on.
* **Derived descriptors are cached and invalidated on ``set_state``**: the
  Murcko scaffold and the InChIKey are recomputed only when the state changes.
* **The InChIKey is the deduplication key.** A genetic algorithm regenerates
  the same structures constantly; keying an oracle cache on the InChIKey is the
  single largest performance win available to this module.

References:
    Jensen, J. H. A graph-based genetic algorithm and generative model/Monte
    Carlo tree search for the exploration of chemical space. *Chem. Sci.* 2019,
    10, 3567-3572. DOI: 10.1039/C8SC05372C
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from ..core.individual import Individual

try:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
except ImportError:  # pragma: no cover - exercised only without RDKit
    Chem = None
    MurckoScaffold = None

logger = logging.getLogger(__name__)

__all__ = ["Molecule", "canonical_smiles"]


def canonical_smiles(smiles: str) -> str:
    """
    Converts a SMILES string to its canonical RDKit form.

    Args:
        smiles (str): The SMILES string to canonicalize.

    Returns:
        str: The canonical SMILES string, or an empty string if the input is
            not parseable or RDKit is unavailable.
    """
    if Chem is None or not smiles:
        return ""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ""
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return ""


class Molecule(Individual):
    """
    A small organic molecule, stored as a canonical SMILES string.

    The evolvable state of a ``Molecule`` is its canonical SMILES string, so
    every graph operator in this package consumes and produces plain strings and
    the framework never has to move RDKit objects around.

    Attributes:
        smiles (str): The canonical SMILES string. This is the evolvable state.

    Class Attributes:
        ID_FIELD (str): ``"molecule_id"``, so serialized dictionaries carry a
            name that reads naturally for this subclass.
    """

    ID_FIELD: str = "molecule_id"

    def __init__(self, smiles: str, molecule_id: Optional[str] = None,
                 creation_date=None, history: Optional[list] = None,
                 source_generation_params: Optional[dict] = None,
                 canonicalize: bool = True,
                 individual_id: Optional[str] = None):
        """
        Initializes a Molecule.

        Args:
            smiles (str): The SMILES string of the molecule.
            molecule_id (Optional[str]): Unique identifier. Generated if None.
            creation_date (Optional[datetime]): Timestamp of creation.
            history (Optional[list]): Pre-existing lifecycle history entries.
            source_generation_params (Optional[dict]): Generation metadata,
                such as the parents of a crossover.
            canonicalize (bool): Whether to canonicalize the input SMILES.
                Pass False only when the caller has already canonicalized it,
                to skip a redundant parse in a hot loop.
            individual_id (Optional[str]): Generic alias of ``molecule_id``,
                accepted so that ``Individual.from_dict`` can rebuild this
                class generically. ``molecule_id`` wins if both are given.
        """
        super().__init__(individual_id=molecule_id or individual_id,
                         creation_date=creation_date,
                         history=history,
                         source_generation_params=source_generation_params)
        self.smiles = canonical_smiles(smiles) if canonicalize else (smiles or "")
        if not self.smiles:
            logger.warning("Molecule %s built from an unparseable SMILES: %r",
                           self.individual_id[:8], smiles)
        self._reset_caches()

    # --- Identity aliases ----------------------------------------------------

    @property
    def molecule_id(self) -> str:
        """Returns the unique identifier, under this subclass's historical name."""
        return self.individual_id

    @molecule_id.setter
    def molecule_id(self, value: str) -> None:
        self.individual_id = value

    # --- Derived, cached chemistry -------------------------------------------

    def _reset_caches(self) -> None:
        """Drops every cached representation derived from the SMILES state."""
        self._mol = None
        self._scaffold = None
        self._inchikey = None

    @property
    def mol(self):
        """
        Returns the RDKit ``Mol`` for this molecule, parsed lazily and cached.

        Returns:
            Optional[Chem.Mol]: The molecule, or None if the SMILES is invalid
                or RDKit is unavailable.
        """
        if self._mol is None and Chem is not None and self.smiles:
            self._mol = Chem.MolFromSmiles(self.smiles)
        return self._mol

    @property
    def is_valid(self) -> bool:
        """
        Returns whether this molecule has a parseable structure.

        Returns:
            bool: True if RDKit can build a molecule from the stored SMILES.
        """
        return self.mol is not None

    @property
    def scaffold(self) -> str:
        """
        Returns the Bemis-Murcko scaffold as a canonical SMILES string.

        The scaffold is what scaffold-hopping operators mutate and what
        scaffold-decoration operators freeze, so it is cached alongside the
        state rather than recomputed per operator call.

        Returns:
            str: The scaffold SMILES, or an empty string if unavailable.
        """
        if self._scaffold is None:
            if MurckoScaffold is None or self.mol is None:
                self._scaffold = ""
            else:
                try:
                    self._scaffold = Chem.MolToSmiles(
                        MurckoScaffold.GetScaffoldForMol(self.mol))
                except Exception:
                    self._scaffold = ""
        return self._scaffold

    @property
    def inchikey(self) -> str:
        """
        Returns the InChIKey, the deduplication key for a pool of molecules.

        Returns:
            str: The InChIKey, or an empty string if unavailable.
        """
        if self._inchikey is None:
            if Chem is None or self.mol is None:
                self._inchikey = ""
            else:
                try:
                    self._inchikey = Chem.MolToInchiKey(self.mol)
                except Exception:
                    self._inchikey = ""
        return self._inchikey

    @property
    def num_heavy_atoms(self) -> int:
        """
        Returns the heavy-atom count, the usual size guard for a GA.

        Returns:
            int: Number of non-hydrogen atoms, or 0 if the structure is invalid.
        """
        return self.mol.GetNumHeavyAtoms() if self.mol is not None else 0

    # --- Evolvable state protocol --------------------------------------------

    def get_state(self) -> str:
        """
        Returns the evolvable state: the canonical SMILES string.

        Returns:
            str: The canonical SMILES string.
        """
        return self.smiles

    def set_state(self, state: str) -> None:
        """
        Replaces the structure in place and invalidates every derived cache.

        Args:
            state (str): The new canonical SMILES string.
        """
        self.smiles = state or ""
        self._reset_caches()

    @classmethod
    def from_state(cls, state: str, **kwargs) -> "Molecule":
        """
        Builds a new Molecule from a bare SMILES state.

        Args:
            state (str): The SMILES string.
            **kwargs: Generic constructor arguments, such as
                ``source_generation_params``.

        Returns:
            Molecule: A new instance carrying that structure.
        """
        return cls(state, **kwargs)

    @classmethod
    def default_crossover(cls, state_a: str, state_b: str,
                          rng: Optional[np.random.Generator] = None) -> List[str]:
        """
        Recombines two structures with the Graph-GA crossover.

        This delegates to :func:`pepflex.molecule.graph_ops.graph_crossover`,
        imported lazily to keep this module free of a dependency cycle. The
        result may be empty: a graph crossover legitimately fails when no pair
        of cut bonds yields a sanitizable product.

        Args:
            state_a (str): SMILES of the first parent.
            state_b (str): SMILES of the second parent.
            rng (Optional[numpy.random.Generator]): Random number generator.

        Returns:
            List[str]: Child SMILES strings, possibly empty.
        """
        from .graph_ops import graph_crossover

        if rng is None:
            rng = np.random.default_rng()
        return graph_crossover(state_a, state_b, rng)

    # --- Serialization --------------------------------------------------------

    def _state_dict(self) -> Dict[str, Any]:
        """
        Returns the Molecule-specific fields to serialize.

        Returns:
            Dict[str, Any]: The SMILES string plus the cheap derived
                descriptors, which are useful in an exported DataFrame.
        """
        return {
            "smiles": self.smiles,
            "scaffold": self.scaffold,
            "inchikey": self.inchikey,
            "num_heavy_atoms": self.num_heavy_atoms,
        }

    @classmethod
    def _state_kwargs_from_dict(cls, data: Dict) -> Dict[str, Any]:
        """
        Extracts the Molecule constructor arguments from a serialized dictionary.

        Args:
            data (Dict): A dictionary produced by ``to_dict``.

        Returns:
            Dict[str, Any]: Keyword arguments for the constructor. The stored
                SMILES is already canonical, so re-canonicalization is skipped.
        """
        return {"smiles": data.get("smiles", ""), "canonicalize": False}

    def __repr__(self) -> str:
        return (f"Molecule(ID={self.individual_id[:8]}, "
                f"smiles={self.smiles!r}, heavy_atoms={self.num_heavy_atoms})")
