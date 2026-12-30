# -*- coding: utf-8 -*-

"""
CReM operators: chemically reasonable mutations from contextual fragments.

CReM is the *synthesizability* route of the molecule module. Instead of cutting
and rewiring a graph and hoping the product sanitizes, it looks the molecule's
own chemical context up in a database of fragment/context pairs mined from
ChEMBL and swaps in a fragment that has been *observed* in that same context.
This is the matched-molecular-pair idea turned into a generator: products are
valid by construction, and far more plausibly synthesizable than anything a
SMARTS-surgery or SELFIES operator produces, because every substitution has a
literature precedent behind it.

Four generation modes are wrapped here, as thin, documented pass-throughs:

===============  ===========================================================
``crem_mutate``  replace a fragment of the molecule with an interchangeable one
``crem_grow``    attach a new fragment at a hydrogen position
``crem_link``    join two molecules through a linker fragment
``crem_make_cycle``  close a new ring between two positions
===============  ===========================================================

All four are registered in :data:`~pepflex.core.operators.OPERATOR_REGISTRY`
under those keys. Three are ``Mutator`` wrappers; ``crem_link`` is a
:class:`~pepflex.core.operators.Crossover`, because it takes two parents --
fragment linking is recombination, and :class:`CremLinkCrossover` records the
reasoning for anyone who wonders why it is not grouped with the other three.

**Scaffold protection is first class here.** Freezing a core and decorating
only its periphery is the single most-requested operation in real hit
optimization, so every operator in this module takes ``protect_scaffold``:
pass ``True`` and the Bemis-Murcko scaffold of the parent (computed through
:attr:`pepflex.molecule.molecule.Molecule.scaffold`) is matched back onto the
parent's atoms and handed to CReM as ``protected_ids``. CReM then leaves those
atoms alone and mutates only the decoration.

Two practical constraints, both deliberate design decisions rather than
oversights:

1. **``crem`` is an optional extra** (``pip install pepflex[crem]``), imported
   lazily inside each operator. Importing this module without ``crem``
   installed succeeds; calling an operator raises a clear ``ImportError``.
2. **``db_name`` is a required, explicit argument with no default.** CReM
   needs a multi-gigabyte SQLite fragment database, which this package neither
   ships nor downloads. A silent default would be a silent wrong answer.
   Precompiled ChEMBL fragment databases are published alongside CReM --
   see https://github.com/DrrDom/crem and the download links in its README
   (hosted on Zenodo, e.g. ``replacements02_sc2.5.db``) -- or build your own
   from a structure file with the ``crem`` command line tools
   (``fragmentation.py``, ``frag_to_env.py``, ``import_env_to_db.py``).

References:
    Polishchuk, P. CReM: chemically reasonable mutations framework for
    structure generation. *J. Cheminform.* 2020, 12, 28.
    DOI: 10.1186/s13321-020-00431-w

    Hussain, J.; Rea, C. Computationally efficient algorithm to identify
    matched molecular pairs (MMPs) in large data sets. *J. Chem. Inf. Model.*
    2010, 50, 339 -- the matched-molecular-pair idea CReM generalizes.

    ``crem`` is distributed under the BSD-3-Clause license, which is compatible
    with PepFlex's MIT license. No CReM code is vendored into PepFlex.
"""

import logging
import os
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from ..core.operators import OPERATOR_REGISTRY, Crossover, Mutator
from .molecule import Molecule, canonical_smiles

try:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
except ImportError:  # pragma: no cover - exercised only without RDKit
    Chem = None
    MurckoScaffold = None

logger = logging.getLogger(__name__)

__all__ = [
    "CREM_INSTALL_HINT",
    "require_crem",
    "crem_available",
    "scaffold_atom_indices",
    "decoration_atom_indices",
    "crem_mutate",
    "crem_grow",
    "crem_link",
    "CremLinkCrossover",
    "crem_make_cycle",
    "CremMutator",
    "CremGrowMutator",
    "CremMakeCycleMutator",
]

#: Message shown when the optional dependency is missing.
CREM_INSTALL_HINT = (
    "The 'crem' package is required for the fragment-based operators in "
    "pepflex.molecule.crem_ops but is not installed. Install it with:\n"
    "    pip install pepflex[crem]\n"
    "or directly:\n"
    "    pip install crem\n"
    "You will also need a CReM fragment database (several GB): download a "
    "precompiled ChEMBL database from the CReM project "
    "(https://github.com/DrrDom/crem) and pass its path as db_name. "
    "(crem is BSD-3 licensed; see Polishchuk, J. Cheminform. 2020, 12, 28.)"
)

_CREM: Any = None


def require_crem() -> Any:
    """
    Imports and returns the ``crem.crem`` module, raising an actionable error.

    The import happens here rather than at module import time, so the package
    stays importable without the optional dependency.

    Returns:
        Any: The imported ``crem.crem`` module, exposing ``mutate_mol``,
            ``grow_mol``, ``link_mols`` and ``make_cycle``.

    Raises:
        ImportError: If ``crem`` is not installed, with installation
            instructions naming the ``pepflex[crem]`` extra and the database.
    """
    global _CREM
    if _CREM is None:
        try:
            import crem.crem as crem_module  # type: ignore
        except ImportError as exc:
            raise ImportError(CREM_INSTALL_HINT) from exc
        _CREM = crem_module
    return _CREM


def crem_available() -> bool:
    """
    Reports whether the optional ``crem`` dependency is installed.

    Intended for ``pytest.mark.skipif`` and user-facing capability checks; it
    never raises.

    Returns:
        bool: True if ``crem`` can be imported.
    """
    try:
        require_crem()
    except ImportError:
        return False
    return True


# --------------------------------------------------------------------------
# Scaffold protection: Murcko scaffold -> protected_ids
# --------------------------------------------------------------------------

def scaffold_atom_indices(molecule: Any, strict: bool = False) -> Tuple[int, ...]:
    """
    Returns the atom indices of a molecule's Bemis-Murcko scaffold.

    This is the bridge between ``Molecule.scaffold``, which is a SMILES string,
    and CReM's ``protected_ids``, which is a list of atom indices *into the
    parent molecule*. The scaffold is obtained from the parent graph itself and
    matched back onto it as a substructure, so the returned indices always
    address the parent's atoms in the parent's own numbering.

    A purely acyclic molecule has an empty Murcko scaffold, so this returns an
    empty tuple -- which, passed to CReM as ``protected_ids``, protects nothing
    and lets the whole molecule mutate. That is the sane behaviour, but it is
    silent, hence ``strict``.

    Args:
        molecule (Any): A SMILES string, a
            :class:`~pepflex.molecule.molecule.Molecule`, or an RDKit ``Mol``.
        strict (bool): If True, raise instead of returning an empty tuple when
            the molecule has no ring system or the scaffold cannot be matched
            back onto the parent. Defaults to False.

    Returns:
        Tuple[int, ...]: The scaffold atom indices, sorted ascending.

    Raises:
        ValueError: If the structure is invalid, or if ``strict`` is True and
            the molecule has no matchable scaffold.
    """
    mol = _as_mol(molecule)
    if mol is None:
        raise ValueError(f"Cannot compute a scaffold for an invalid structure: {molecule!r}")
    if MurckoScaffold is None:  # pragma: no cover - exercised only without RDKit
        raise ValueError("RDKit is required to compute a Murcko scaffold.")

    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None or scaffold.GetNumAtoms() == 0:
        message = (
            f"Molecule {Chem.MolToSmiles(mol)!r} has no ring system, so its "
            "Bemis-Murcko scaffold is empty and nothing can be protected."
        )
        if strict:
            raise ValueError(message)
        logger.warning("%s Scaffold protection is a no-op here.", message)
        return ()

    match = mol.GetSubstructMatch(scaffold)
    if not match:
        message = (
            f"The Murcko scaffold of {Chem.MolToSmiles(mol)!r} could not be "
            "matched back onto the parent; scaffold protection is unavailable "
            "for this structure."
        )
        if strict:
            raise ValueError(message)
        logger.warning(message)
        return ()
    return tuple(sorted(match))


def decoration_atom_indices(molecule: Any) -> Tuple[int, ...]:
    """
    Returns the atom indices *outside* the Murcko scaffold.

    The complement of :func:`scaffold_atom_indices`, useful as CReM's
    ``replace_ids`` when the intent is stated the other way round: "change only
    the substituents" rather than "protect the core".

    Args:
        molecule (Any): A SMILES string, ``Molecule`` or RDKit ``Mol``.

    Returns:
        Tuple[int, ...]: The non-scaffold atom indices, sorted ascending.

    Raises:
        ValueError: If the structure is invalid.
    """
    mol = _as_mol(molecule)
    if mol is None:
        raise ValueError(f"Cannot compute decoration atoms for: {molecule!r}")
    scaffold_ids = set(scaffold_atom_indices(mol))
    return tuple(i for i in range(mol.GetNumAtoms()) if i not in scaffold_ids)


def _as_mol(obj: Any) -> Optional["Chem.Mol"]:
    """
    Coerces a SMILES string, ``Molecule`` or ``Mol`` into an RDKit ``Mol``.

    Args:
        obj (Any): The object to coerce.

    Returns:
        Optional[Chem.Mol]: The molecule, or None if it cannot be parsed.
    """
    if Chem is None or obj is None:
        return None
    if isinstance(obj, Chem.Mol):
        return obj
    smiles = obj if isinstance(obj, str) else getattr(obj, "smiles", None)
    if not isinstance(smiles, str) or not smiles:
        return None
    return Chem.MolFromSmiles(smiles)


def _check_db(db_name: str) -> str:
    """
    Validates the fragment-database path.

    Args:
        db_name (str): Path to the CReM SQLite fragment database.

    Returns:
        str: The validated path.

    Raises:
        TypeError: If ``db_name`` is not a string.
        ValueError: If ``db_name`` is empty.
        FileNotFoundError: If no file exists at that path, with a pointer to
            where the precompiled databases are published.
    """
    if not isinstance(db_name, str):
        raise TypeError(
            f"db_name must be a path to a CReM SQLite fragment database, got "
            f"{type(db_name).__name__}."
        )
    if not db_name:
        raise ValueError(
            "db_name is required and must name a CReM SQLite fragment database. "
            "PepFlex ships no database and chooses no default: download a "
            "precompiled ChEMBL database from the CReM project "
            "(https://github.com/DrrDom/crem) or build one with its "
            "fragmentation tools."
        )
    if not os.path.isfile(db_name):
        raise FileNotFoundError(
            f"CReM fragment database not found at {db_name!r}. Download a "
            "precompiled ChEMBL fragment database from the CReM project "
            "(https://github.com/DrrDom/crem, e.g. replacements02_sc2.5.db) or "
            "build one with its fragmentation tools."
        )
    return db_name


def _resolve_protected(mol: "Chem.Mol",
                       protect_scaffold: bool,
                       protected_ids: Optional[Sequence[int]]
                       ) -> Optional[List[int]]:
    """
    Merges explicit protected ids with the scaffold's, if requested.

    Args:
        mol (Chem.Mol): The parent molecule.
        protect_scaffold (bool): Whether to add the Murcko scaffold atoms.
        protected_ids (Optional[Sequence[int]]): Explicit atom indices to
            protect, or None.

    Returns:
        Optional[List[int]]: The sorted union, or None when nothing is
            protected (which is what CReM expects for "no protection").
    """
    ids = set(protected_ids or ())
    if protect_scaffold:
        ids.update(scaffold_atom_indices(mol))
    return sorted(ids) if ids else None


def _run(generator: Any, max_products: Optional[int]) -> List[str]:
    """
    Materializes a CReM generator into a list of canonical SMILES.

    CReM yields SMILES lazily and a permissive query over a full ChEMBL
    database can yield hundreds of thousands of products, so the cap is
    applied while consuming rather than afterwards.

    Args:
        generator (Any): The generator returned by a CReM function.
        max_products (Optional[int]): Maximum number of products to keep, or
            None for all of them.

    Returns:
        List[str]: Canonical, deduplicated product SMILES.
    """
    products: List[str] = []
    seen = set()
    for item in generator:
        smiles = item[0] if isinstance(item, (tuple, list)) else item
        canonical = canonical_smiles(smiles)
        if not canonical or canonical in seen:
            continue
        seen.add(canonical)
        products.append(canonical)
        if max_products is not None and len(products) >= max_products:
            break
    return products


# --------------------------------------------------------------------------
# Operators
# --------------------------------------------------------------------------

def crem_mutate(smiles: str,
                db_name: str,
                rng: Optional[np.random.Generator] = None,
                protect_scaffold: bool = False,
                protected_ids: Optional[Sequence[int]] = None,
                max_products: Optional[int] = None,
                radius: int = 3,
                min_size: int = 0,
                max_size: int = 10,
                min_inc: int = -2,
                max_inc: int = 2,
                max_replacements: Optional[int] = None,
                **crem_kwargs) -> List[str]:
    """
    Replaces a fragment of the molecule with a contextually interchangeable one.

    A pass-through over ``crem.crem.mutate_mol``. CReM enumerates the
    molecule's fragments, looks each one's chemical context up in the database,
    and substitutes fragments observed in the same context -- the MUTATE mode
    of the paper.

    Args:
        smiles (str): SMILES of the parent molecule.
        db_name (str): Path to the CReM SQLite fragment database. **Required,
            no default**: see the module docstring for where to obtain one.
        rng (Optional[numpy.random.Generator]): Used only to derive a seed for
            CReM's own sampling, so that a PepFlex run stays reproducible from
            a single seed. CReM does its own enumeration; the generator is not
            otherwise consumed.
        protect_scaffold (bool): If True, the parent's Bemis-Murcko scaffold is
            protected and only the decoration is mutated -- scaffold-constant
            hit optimization. Defaults to False.
        protected_ids (Optional[Sequence[int]]): Extra atom indices to protect,
            unioned with the scaffold's when ``protect_scaffold`` is True.
        max_products (Optional[int]): Cap on the number of products returned.
            Strongly recommended: a permissive query over a full ChEMBL
            database can enumerate hundreds of thousands of molecules.
        radius (int): Context radius in bonds, which must match the radius the
            database was built with (precompiled databases carry radii 1-5).
            Defaults to 3.
        min_size (int): Minimum number of heavy atoms in the fragment replaced.
        max_size (int): Maximum number of heavy atoms in the fragment replaced.
        min_inc (int): Minimum heavy-atom change between replaced and
            replacing fragment. Defaults to -2.
        max_inc (int): Maximum heavy-atom change. Defaults to +2.
        max_replacements (Optional[int]): CReM's own cap on sampled
            replacements, applied inside CReM before products are yielded.
        **crem_kwargs: Forwarded verbatim to ``crem.crem.mutate_mol``
            (``min_freq``, ``replace_cycles``, ``ncores``, ``filter_func``...).

    Returns:
        List[str]: Canonical SMILES of the products, deduplicated and possibly
            empty -- an empty result means the database held no replacement for
            this molecule's contexts, which is an ordinary outcome.

    Raises:
        ImportError: If ``crem`` is not installed.
        ValueError: If the SMILES is invalid or ``db_name`` is empty.
        FileNotFoundError: If ``db_name`` does not exist.
    """
    crem = require_crem()
    _check_db(db_name)
    mol = _as_mol(smiles)
    if mol is None:
        raise ValueError(f"crem_mutate received an unparseable SMILES: {smiles!r}")

    protected = _resolve_protected(mol, protect_scaffold, protected_ids)
    crem_kwargs.setdefault("seed", _seed_from(rng))
    generator = crem.mutate_mol(
        mol, db_name=db_name, radius=radius, min_size=min_size, max_size=max_size,
        min_inc=min_inc, max_inc=max_inc, max_replacements=max_replacements,
        protected_ids=protected, **crem_kwargs,
    )
    products = _run(generator, max_products)
    logger.debug("crem_mutate on %r produced %d products (protected=%s).",
                 smiles, len(products), protected)
    return products


def crem_grow(smiles: str,
              db_name: str,
              rng: Optional[np.random.Generator] = None,
              protect_scaffold: bool = False,
              protected_ids: Optional[Sequence[int]] = None,
              max_products: Optional[int] = None,
              radius: int = 3,
              min_atoms: int = 1,
              max_atoms: int = 2,
              max_replacements: Optional[int] = None,
              **crem_kwargs) -> List[str]:
    """
    Attaches a new fragment at a hydrogen position.

    A pass-through over ``crem.crem.grow_mol``: the GROW mode, which only ever
    adds atoms. It is the natural operator for fragment growing, and the one
    most in need of the property filters, since repeated growth is exactly how
    a GA drifts into molecular obesity.

    Args:
        smiles (str): SMILES of the parent molecule.
        db_name (str): Path to the CReM SQLite fragment database. Required.
        rng (Optional[numpy.random.Generator]): Source of CReM's sampling seed.
        protect_scaffold (bool): If True, no new fragment is attached to a
            scaffold atom; growth happens only on the decoration.
        protected_ids (Optional[Sequence[int]]): Extra atom indices to protect.
        max_products (Optional[int]): Cap on the number of products returned.
        radius (int): Context radius, matching the database. Defaults to 3.
        min_atoms (int): Minimum size of the attached fragment. Defaults to 1.
        max_atoms (int): Maximum size of the attached fragment. Defaults to 2.
        max_replacements (Optional[int]): CReM's own sampling cap.
        **crem_kwargs: Forwarded verbatim to ``crem.crem.grow_mol``.

    Returns:
        List[str]: Canonical SMILES of the products, deduplicated, possibly
            empty.

    Raises:
        ImportError: If ``crem`` is not installed.
        ValueError: If the SMILES is invalid or ``db_name`` is empty.
        FileNotFoundError: If ``db_name`` does not exist.
    """
    crem = require_crem()
    _check_db(db_name)
    mol = _as_mol(smiles)
    if mol is None:
        raise ValueError(f"crem_grow received an unparseable SMILES: {smiles!r}")

    protected = _resolve_protected(mol, protect_scaffold, protected_ids)
    crem_kwargs.setdefault("seed", _seed_from(rng))
    generator = crem.grow_mol(
        mol, db_name=db_name, radius=radius, min_atoms=min_atoms,
        max_atoms=max_atoms, max_replacements=max_replacements,
        protected_ids=protected, **crem_kwargs,
    )
    products = _run(generator, max_products)
    logger.debug("crem_grow on %r produced %d products (protected=%s).",
                 smiles, len(products), protected)
    return products


def crem_link(smiles_a: str,
              smiles_b: str,
              db_name: str,
              rng: Optional[np.random.Generator] = None,
              protect_scaffold: bool = False,
              protected_ids_1: Optional[Sequence[int]] = None,
              protected_ids_2: Optional[Sequence[int]] = None,
              max_products: Optional[int] = None,
              radius: int = 3,
              dist: Optional[int] = None,
              min_atoms: int = 1,
              max_atoms: int = 2,
              max_replacements: Optional[int] = None,
              **crem_kwargs) -> List[str]:
    """
    Joins two molecules through a linker fragment.

    A pass-through over ``crem.crem.link_mols``: the LINK mode, the fragment-
    linking step of fragment-based drug design, and a chemically meaningful
    crossover between two parents.

    Args:
        smiles_a (str): SMILES of the first molecule.
        smiles_b (str): SMILES of the second molecule.
        db_name (str): Path to the CReM SQLite fragment database. Required.
        rng (Optional[numpy.random.Generator]): Source of CReM's sampling seed.
        protect_scaffold (bool): If True, both parents' Murcko scaffolds are
            protected, so the linker is attached to decoration atoms only.
        protected_ids_1 (Optional[Sequence[int]]): Extra protected atoms of the
            first molecule.
        protected_ids_2 (Optional[Sequence[int]]): Extra protected atoms of the
            second molecule.
        max_products (Optional[int]): Cap on the number of products returned.
        radius (int): Context radius, matching the database. Defaults to 3.
        dist (Optional[int]): Required topological distance between the two
            attachment points, passed through to CReM.
        min_atoms (int): Minimum linker size. Defaults to 1.
        max_atoms (int): Maximum linker size. Defaults to 2.
        max_replacements (Optional[int]): CReM's own sampling cap.
        **crem_kwargs: Forwarded verbatim to ``crem.crem.link_mols``.

    Returns:
        List[str]: Canonical SMILES of the products, deduplicated, possibly
            empty.

    Raises:
        ImportError: If ``crem`` is not installed.
        ValueError: If either SMILES is invalid or ``db_name`` is empty.
        FileNotFoundError: If ``db_name`` does not exist.
    """
    crem = require_crem()
    _check_db(db_name)
    mol_a = _as_mol(smiles_a)
    mol_b = _as_mol(smiles_b)
    if mol_a is None or mol_b is None:
        raise ValueError(
            f"crem_link received an unparseable SMILES: {smiles_a!r} / {smiles_b!r}"
        )

    protected_a = _resolve_protected(mol_a, protect_scaffold, protected_ids_1)
    protected_b = _resolve_protected(mol_b, protect_scaffold, protected_ids_2)
    crem_kwargs.setdefault("seed", _seed_from(rng))
    generator = crem.link_mols(
        mol_a, mol_b, db_name=db_name, radius=radius, dist=dist,
        min_atoms=min_atoms, max_atoms=max_atoms,
        max_replacements=max_replacements,
        protected_ids_1=protected_a, protected_ids_2=protected_b,
        **crem_kwargs,
    )
    products = _run(generator, max_products)
    logger.debug("crem_link on %r + %r produced %d products.",
                 smiles_a, smiles_b, len(products))
    return products


def crem_make_cycle(smiles: str,
                    db_name: str,
                    rng: Optional[np.random.Generator] = None,
                    protect_scaffold: bool = False,
                    protected_ids: Optional[Sequence[int]] = None,
                    max_products: Optional[int] = None,
                    radius: int = 3,
                    ring_size: Optional[int] = None,
                    min_atoms: int = 1,
                    max_atoms: int = 10,
                    max_replacements: Optional[int] = None,
                    **crem_kwargs) -> List[str]:
    """
    Closes a new ring between two positions of the molecule.

    A pass-through over ``crem.crem.make_cycle``: the MAKE_CYCLE mode. This is
    conformational rigidification -- degree-2 scaffold hopping in the Sun et al.
    classification -- done with precedented linkers rather than by brute-force
    bond formation.

    Args:
        smiles (str): SMILES of the parent molecule.
        db_name (str): Path to the CReM SQLite fragment database. Required.
        rng (Optional[numpy.random.Generator]): Source of CReM's sampling seed.
        protect_scaffold (bool): If True, the ring is closed between
            decoration atoms only, leaving the Murcko core untouched.
        protected_ids (Optional[Sequence[int]]): Extra atom indices to protect.
        max_products (Optional[int]): Cap on the number of products returned.
        radius (int): Context radius, matching the database. Defaults to 3.
        ring_size (Optional[int]): Required size of the new ring, or None for
            any size CReM can close.
        min_atoms (int): Minimum size of the closing fragment. Defaults to 1.
        max_atoms (int): Maximum size of the closing fragment. Defaults to 10.
        max_replacements (Optional[int]): CReM's own sampling cap.
        **crem_kwargs: Forwarded verbatim to ``crem.crem.make_cycle``.

    Returns:
        List[str]: Canonical SMILES of the products, deduplicated, possibly
            empty.

    Raises:
        ImportError: If ``crem`` is not installed.
        ValueError: If the SMILES is invalid or ``db_name`` is empty.
        FileNotFoundError: If ``db_name`` does not exist.
    """
    crem = require_crem()
    _check_db(db_name)
    mol = _as_mol(smiles)
    if mol is None:
        raise ValueError(f"crem_make_cycle received an unparseable SMILES: {smiles!r}")

    protected = _resolve_protected(mol, protect_scaffold, protected_ids)
    crem_kwargs.setdefault("seed", _seed_from(rng))
    generator = crem.make_cycle(
        mol, db_name=db_name, radius=radius, ring_size=ring_size,
        min_atoms=min_atoms, max_atoms=max_atoms,
        max_replacements=max_replacements, protected_ids=protected,
        **crem_kwargs,
    )
    products = _run(generator, max_products)
    logger.debug("crem_make_cycle on %r produced %d products.", smiles, len(products))
    return products


def _seed_from(rng: Optional[np.random.Generator]) -> Optional[int]:
    """
    Derives an integer seed for CReM from a numpy generator.

    CReM samples internally with Python's ``random``; deriving its seed from
    the run's generator keeps a whole PepFlex run reproducible from one seed
    instead of two.

    Args:
        rng (Optional[numpy.random.Generator]): The run's generator, or None.

    Returns:
        Optional[int]: A seed in [0, 2**31), or None if no generator was given,
            in which case CReM uses its own default behaviour.
    """
    if rng is None:
        return None
    return int(rng.integers(0, 2 ** 31 - 1))


# --------------------------------------------------------------------------
# Framework operator wrappers
# --------------------------------------------------------------------------

class _CremMutatorBase(Mutator):
    """
    Shared plumbing for the CReM ``Mutator`` wrappers.

    Subclasses set ``name`` and ``function``. ``db_name`` is accepted as an
    operator parameter rather than constructor state, so a single registered
    instance can serve several databases in one process.

    The ``apply_mutations`` adapter is inherited from
    :class:`pepflex.core.operators.Mutator`; ``individual_cls`` is what lets
    that chemistry-agnostic base rebuild a ``Molecule`` from a bare SMILES.
    Because ``db_name`` is a call parameter, ``apply_mutations`` on a bare
    instance raises the same actionable ``ValueError`` as ``__call__``: the
    pipeline must supply the database through the operator's default parameters
    or a subclass.
    """

    function: Any = None
    individual_cls = Molecule

    def __call__(self, individual: Molecule, rng: np.random.Generator,
                 **params) -> List[Molecule]:
        """
        Applies the wrapped CReM operator to a molecule.

        Args:
            individual (Molecule): The parent, treated as read-only.
            rng (numpy.random.Generator): The run's generator; its only use is
                to seed CReM's internal sampling.
            **params: Forwarded to the wrapped function. ``db_name`` is
                required.

        Returns:
            List[Molecule]: The children, possibly empty.

        Raises:
            ImportError: If ``crem`` is not installed.
            ValueError: If ``db_name`` is missing or the parent is invalid.
            FileNotFoundError: If ``db_name`` does not exist.
        """
        params = dict(params)
        db_name = params.pop("db_name", None)
        if db_name is None:
            raise ValueError(
                f"Operator '{self.name}' requires a 'db_name' parameter naming a "
                "CReM SQLite fragment database; PepFlex provides no default. "
                "See pepflex.molecule.crem_ops for where to obtain one."
            )
        smiles_list = type(self).function(individual.get_state(), db_name,
                                          rng=rng, **params)
        children = []
        for smiles in smiles_list:
            child = Molecule(
                smiles, canonicalize=False,
                source_generation_params={"operator": self.name,
                                          "parents": [individual.individual_id],
                                          "params": dict(params, db_name=db_name)},
            )
            child.add_history_entry(
                "mutation",
                {"operator": self.name,
                 "parents": [individual.individual_id],
                 "parent_smiles": [individual.smiles]},
            )
            children.append(child)
        return children


class CremMutator(_CremMutatorBase):
    """``Mutator`` wrapper around :func:`crem_mutate`, registered as ``"crem_mutate"``."""

    name = "crem_mutate"
    function = staticmethod(crem_mutate)


class CremGrowMutator(_CremMutatorBase):
    """``Mutator`` wrapper around :func:`crem_grow`, registered as ``"crem_grow"``."""

    name = "crem_grow"
    function = staticmethod(crem_grow)


class CremMakeCycleMutator(_CremMutatorBase):
    """``Mutator`` wrapper around :func:`crem_make_cycle`, registered as ``"crem_make_cycle"``."""

    name = "crem_make_cycle"
    function = staticmethod(crem_make_cycle)


class CremLinkCrossover(Crossover):
    """
    ``Crossover`` wrapper around :func:`crem_link`, registered as ``"crem_link"``.

    **Why this is registered, and why it was not.** The README's CReM paragraph
    names ``crem_link`` alongside the three mutation modes, but only those three
    were in :data:`~pepflex.core.operators.OPERATOR_REGISTRY`. The omission
    looked principled -- ``crem_link`` takes *two* parents and a required
    ``db_name``, so it is not a ``Mutator`` and cannot be wrapped by
    :class:`_CremMutatorBase` -- but on inspection the
    :class:`~pepflex.core.operators.Crossover` contract fits it exactly: two
    read-only parents plus a generator in, zero or more children out, with an
    empty list an ordinary outcome. Fragment linking *is* a crossover, and the
    module docstring says so in as many words.

    ``db_name`` is a call parameter here, as it is for the mutation wrappers, so
    one registered instance serves several databases in one process. A caller
    that omits it gets the same actionable ``ValueError`` those raise, and a
    configuration supplies it through the crossover step's ``operator_params``.
    """

    name = "crem_link"
    function = staticmethod(crem_link)

    def __call__(self, parent_a: Molecule, parent_b: Molecule,
                 rng: np.random.Generator, **params) -> List[Molecule]:
        """
        Links two molecules through a database-derived linker fragment.

        Args:
            parent_a (Molecule): The first parent, treated as read-only.
            parent_b (Molecule): The second parent, treated as read-only.
            rng (numpy.random.Generator): The run's generator; its only use is
                to seed CReM's internal sampling.
            **params: Forwarded to :func:`crem_link`. ``db_name`` is required.

        Returns:
            List[Molecule]: The children, possibly empty.

        Raises:
            ImportError: If ``crem`` is not installed.
            ValueError: If ``db_name`` is missing or either parent is invalid.
            FileNotFoundError: If ``db_name`` does not exist.
        """
        params = dict(params)
        db_name = params.pop("db_name", None)
        if db_name is None:
            raise ValueError(
                f"Operator '{self.name}' requires a 'db_name' parameter naming a "
                "CReM SQLite fragment database; PepFlex provides no default. "
                "See pepflex.molecule.crem_ops for where to obtain one."
            )
        smiles_list = type(self).function(
            parent_a.get_state(), parent_b.get_state(), db_name, rng=rng, **params)
        children = []
        for smiles in smiles_list:
            child = Molecule(
                smiles, canonicalize=False,
                source_generation_params={"type": "crossover",
                                          "operator": self.name,
                                          "parent1_id": parent_a.individual_id,
                                          "parent2_id": parent_b.individual_id,
                                          "params": dict(params, db_name=db_name)},
            )
            child.add_history_entry(
                "crossover",
                {"operator": self.name,
                 "parents": [parent_a.individual_id, parent_b.individual_id],
                 "parent_smiles": [parent_a.smiles, parent_b.smiles]},
            )
            children.append(child)
        return children

def _register(operator) -> None:
    """
    Registers an operator instance, tolerating a repeated module import.

    A repeated import re-registers an equivalent operator and is a no-op; a
    genuine clash with a *different* operator under the same key raises, so a
    duplicate registry key cannot be resolved silently.

    Args:
        operator (Operator): The operator instance to register under its name.

    Raises:
        KeyError: If the name is already taken by a different operator.
    """
    OPERATOR_REGISTRY.register_idempotent(operator.name, operator)


_register(CremMutator())
_register(CremGrowMutator())
_register(CremMakeCycleMutator())
_register(CremLinkCrossover())
