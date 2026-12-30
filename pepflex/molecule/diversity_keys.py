# -*- coding: utf-8 -*-

"""
Chemistry-aware diversity keys for the molecule module.

:mod:`pepflex.core.diversity` defines selection that is driven by a *diversity
key* -- a callable ``individual -> hashable`` -- and ships only a chemistry-free
default. This module supplies the chemically meaningful keys, which is where
they belong: ``core`` must not know what a Bemis-Murcko scaffold is, exactly as
it does not know what a ``Molecule`` is and gets told through
``Mutator.individual_cls``.

The keys here are deliberately cheap. :func:`scaffold_key` reads
:attr:`pepflex.molecule.molecule.Molecule.scaffold`, which is computed once per
state and cached until ``set_state`` invalidates it, so enforcing a scaffold
quota over a pool of a few hundred molecules costs one dictionary pass and no
RDKit work at all after the first generation.

Choosing a key
--------------

==============================  =========================================
Key                             Groups together
==============================  =========================================
:func:`scaffold_key`            Molecules sharing a Bemis-Murcko framework
                                (ring systems plus the linkers between
                                them, side chains stripped). The default
                                answer to "the pool collapsed onto one
                                core".
:func:`generic_scaffold_key`    Molecules sharing a framework *topology*:
                                the Murcko scaffold with every atom made
                                carbon and every bond single, so a pyridine
                                and a benzene ring group together. Coarser;
                                use it to force genuinely different shapes
                                rather than different heteroatom patterns.
:func:`inchikey_key`            Exact duplicates, stereochemistry included.
                                A quota of 1 is a deduplication pass.
:func:`inchikey_skeleton_key`   Stereoisomers and tautomer-equivalent
                                forms of one connectivity (the first block
                                of the InChIKey).
:func:`ring_count_key`          Molecules with the same number of rings.
                                Very coarse; useful as a secondary quota
                                when the scaffold key is already saturated.
==============================  =========================================

Every key degrades safely. An individual that is not a ``Molecule``, or whose
SMILES does not parse, has no scaffold; rather than raising inside a selection
step these keys fall back to :func:`pepflex.core.diversity.state_key`, so a
mixed or partly broken pool is grouped by state instead of aborting the round.

References:
    Bemis, G. W.; Murcko, M. A. The properties of known drugs. 1. Molecular
    frameworks. *J. Med. Chem.* 1996, 39, 2887-2893. DOI: 10.1021/jm9602928

    Jensen, J. H. A graph-based genetic algorithm and generative model/Monte
    Carlo tree search for the exploration of chemical space. *Chem. Sci.* 2019,
    10, 3567-3572. DOI: 10.1039/C8SC05372C
"""

import logging
from typing import Any, Callable, Dict, Hashable

from ..core.diversity import state_key

try:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
except ImportError:  # pragma: no cover - exercised only without RDKit
    Chem = None
    MurckoScaffold = None

logger = logging.getLogger(__name__)

__all__ = [
    "scaffold_key",
    "generic_scaffold_key",
    "inchikey_key",
    "inchikey_skeleton_key",
    "ring_count_key",
    "MOLECULE_DIVERSITY_KEYS",
]


def _attribute_key(individual: Any, attribute: str) -> Hashable:
    """
    Reads a cached ``Molecule`` property, falling back to the generic state key.

    Args:
        individual (Individual): The individual to key.
        attribute (str): The property name to read ('scaffold', 'inchikey').

    Returns:
        Hashable: The property's value when it is a non-empty string, and
            :func:`pepflex.core.diversity.state_key` otherwise, so an
            unparseable or non-molecular individual still gets a group of its
            own instead of raising.
    """
    value = getattr(individual, attribute, None)
    if isinstance(value, str) and value:
        return value
    return state_key(individual)


def scaffold_key(individual: Any) -> Hashable:
    """
    Groups molecules by their Bemis-Murcko scaffold.

    This is the key a molecular run almost always wants: it answers "how many
    distinct cores are alive", which is the quantity that collapses to 1 under
    score-only truncation.

    Args:
        individual (Individual): Normally a
            :class:`~pepflex.molecule.molecule.Molecule`.

    Returns:
        Hashable: The scaffold SMILES, read from the individual's cached
            ``scaffold`` property; the generic state key if there is none. Note
            that an acyclic molecule has an empty Murcko scaffold, so every
            acyclic molecule would otherwise share one group -- the fallback
            keeps them separated by state instead.
    """
    return _attribute_key(individual, "scaffold")


def generic_scaffold_key(individual: Any) -> Hashable:
    """
    Groups molecules by the *topology* of their Bemis-Murcko scaffold.

    Every atom of the scaffold is made carbon and every bond single, so
    benzene, pyridine and cyclohexane collapse into one group. Coarser than
    :func:`scaffold_key` and the right choice when a run keeps "hopping" between
    heteroatom patterns of the same shape.

    Args:
        individual (Individual): Normally a
            :class:`~pepflex.molecule.molecule.Molecule`.

    Returns:
        Hashable: The generic scaffold SMILES, or the result of
            :func:`scaffold_key` if RDKit is unavailable or the scaffold cannot
            be made generic.
    """
    scaffold = getattr(individual, "scaffold", None)
    if not isinstance(scaffold, str) or not scaffold or Chem is None:
        return scaffold_key(individual)
    try:
        mol = Chem.MolFromSmiles(scaffold)
        if mol is None:
            return scaffold_key(individual)
        return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(mol))
    except Exception:
        return scaffold_key(individual)


def inchikey_key(individual: Any) -> Hashable:
    """
    Groups molecules by full InChIKey, i.e. by exact structural identity.

    A quota of 1 over this key is a deduplication pass, which is what the
    molecule module already uses the InChIKey for as an oracle-cache key.

    Args:
        individual (Individual): Normally a
            :class:`~pepflex.molecule.molecule.Molecule`.

    Returns:
        Hashable: The InChIKey, read from the individual's cached ``inchikey``
            property; the generic state key if there is none.
    """
    return _attribute_key(individual, "inchikey")


def inchikey_skeleton_key(individual: Any) -> Hashable:
    """
    Groups molecules by the connectivity block of their InChIKey.

    The first 14 characters of an InChIKey hash the skeletal connectivity only,
    so stereoisomers and protonation variants of one structure share a group.

    Args:
        individual (Individual): Normally a
            :class:`~pepflex.molecule.molecule.Molecule`.

    Returns:
        Hashable: The first block of the InChIKey, or the generic state key.
    """
    key = _attribute_key(individual, "inchikey")
    if isinstance(key, str) and "-" in key:
        return key.split("-", 1)[0]
    return key


def ring_count_key(individual: Any) -> Hashable:
    """
    Groups molecules by their number of rings (SSSR count).

    Very coarse, and offered mainly as a cheap second axis: a quota over the
    ring count stops a pool from becoming uniformly macrocyclic or uniformly
    acyclic even while scaffolds still differ.

    Args:
        individual (Individual): Normally a
            :class:`~pepflex.molecule.molecule.Molecule`.

    Returns:
        Hashable: The ring count as an int, or the generic state key when the
            molecule does not parse.
    """
    mol = getattr(individual, "mol", None)
    if mol is None:
        return state_key(individual)
    try:
        return int(mol.GetRingInfo().NumRings())
    except Exception:
        return state_key(individual)


#: The keys this module publishes, by short name, so a quota can be configured
#: from a string in a configuration file the same way an operator is.
MOLECULE_DIVERSITY_KEYS: Dict[str, Callable[[Any], Hashable]] = {
    "scaffold": scaffold_key,
    "generic_scaffold": generic_scaffold_key,
    "inchikey": inchikey_key,
    "inchikey_skeleton": inchikey_skeleton_key,
    "ring_count": ring_count_key,
}
