# -*- coding: utf-8 -*-

"""
Graph-GA operators: crossover and mutation on the molecular graph.

This module is a clean-room reimplementation of the graph-based genetic
algorithm (GB-GA / "Graph-GA") described in:

    Jensen, J. H. A graph-based genetic algorithm and generative model/Monte
    Carlo tree search for the exploration of chemical space. *Chem. Sci.* 2019,
    10, 3567. DOI: 10.1039/C8SC05372C

Graph-GA remains the de facto standard operator set for small-molecule
optimization and a very strong baseline, so this module aims at correctness and
inspectability rather than cleverness. It is written **from the published
method**, not from any existing source tree: the historical GB-GA repositories
carry no clear license, and PepFlex is MIT. The general package layout of
``mol_ga`` (Tripp, A. & Hernandez-Lobato, J. M. *Genetic algorithms are strong
baselines for molecule generation*, arXiv:2310.09267, MIT licensed) was consulted
as a reference for *structure* only; no code from it is reproduced here.

The method, restated
--------------------
Every transformation is a RDKit reaction SMARTS applied to the molecular graph:

* **Crossover** cuts bonds in both parents and recombines the pieces. Ring and
  non-ring cuts are handled *separately*, because cutting a ring bond does not
  disconnect the graph and therefore needs a different recombination scheme
  (:func:`crossover_nonring` versus :func:`crossover_ring`). That distinction is
  what lets the algorithm recombine and invent ring systems.
* **Mutation** applies one local graph edit: atom insertion or deletion, atom
  substitution, bond-order change, ring opening or closing, fragment grafting or
  pruning.

Every rule used is exposed in a module-level dictionary
(:data:`CUT_REACTIONS`, :data:`JOIN_REACTIONS`, :data:`MUTATION_REACTIONS`,
:data:`BUILDING_BLOCKS`) so that a user can inspect, extend or override the rule
set, which is the whole point of an open-source implementation.

Conventions
-----------
Two conventions from :mod:`pepflex.core.operators` are respected throughout:

1. **Failure is an ordinary outcome.** Every operator attempts a reaction,
   sanitizes the product, and silently drops it on failure, logging at debug
   level. The return value is a possibly-empty list of canonical SMILES; an
   RDKit exception never escapes an operator. Failure rates of 30-60% are
   normal and are not warned about.
2. **Randomness is explicit.** Every stochastic choice is drawn from the
   ``numpy.random.Generator`` passed in, never from the global ``random`` or
   ``numpy.random`` state, so a seeded run is exactly reproducible.

Layer 1 of this module operates on canonical SMILES strings, which is what the
framework moves between individuals; layer 2 wraps those functions as
:class:`~pepflex.core.operators.Mutator` and
:class:`~pepflex.core.operators.Crossover` subclasses registered in
``OPERATOR_REGISTRY``, so they can be named from a configuration file.
"""

import contextlib
import functools
import itertools
import logging
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from ..core.operators import OPERATOR_REGISTRY, Crossover, Mutator
from .molecule import Molecule

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    from rdkit.Chem import rdMolDescriptors
except ImportError:  # pragma: no cover - exercised only without RDKit
    Chem = None
    RDLogger = None
    AllChem = None
    rdMolDescriptors = None

logger = logging.getLogger(__name__)

__all__ = [
    # Layer 1 - crossover
    "graph_crossover", "crossover_nonring", "crossover_ring",
    # Layer 1 - mutation
    "graph_mutate", "atom_insertion", "atom_deletion", "atom_substitution",
    "bond_order_change", "ring_bond_change", "append_fragment", "delete_fragment",
    # Rule tables
    "CUT_REACTIONS", "JOIN_REACTIONS", "MUTATION_REACTIONS", "BUILDING_BLOCKS",
    "MUTATION_OPERATORS", "DEFAULT_MAX_HEAVY_ATOMS", "DEFAULT_MIN_HEAVY_ATOMS",
    # Layer 2
    "GraphMutator", "GraphCrossover", "register_graph_operators",
]

# ---------------------------------------------------------------------------
# Rule tables - inspectable, extendable, overridable
# ---------------------------------------------------------------------------

#: Bond-cutting reactions, the first half of a crossover.
#:
#: ``acyclic`` cuts one acyclic bond, which splits the graph into two pieces each
#: carrying a single ``[1*]`` attachment point.
#:
#: The ring variants must keep their products in a *single* reaction component
#: (the parentheses in the product template): a ring bond cut does not
#: disconnect the graph, and writing two product components would make RDKit
#: duplicate the atoms that remain connected through the rest of the ring.
#: ``ring_open`` cuts one ring bond, yielding one opened piece with two ``[1*]``
#: attachment points. ``ring_excise_1`` and ``ring_excise_2`` cut two ring bonds
#: separated by one or two atoms, which splits the ring system into two pieces,
#: each carrying one ``[1*]`` and one ``[2*]`` attachment point; those labels are
#: what :data:`JOIN_REACTIONS` then reconnects, in order, to close a new ring.
CUT_REACTIONS: Dict[str, str] = {
    "acyclic": "[*:1]-;!@[*:2]>>[*:1]-[1*].[1*]-[*:2]",
    "ring_open": "[*:1]@[*:2]>>([*:1]-[1*].[1*]-[*:2])",
    "ring_excise_1": "[*:1]@[*:2]@[*:3]>>([*:1]-[1*].[1*]-[*:2]-[2*].[2*]-[*:3])",
    "ring_excise_2": ("[*:1]@[*:2]@[*:3]@[*:4]>>"
                      "([*:1]-[1*].[1*]-[*:2]-[*:3]-[2*].[2*]-[*:4])"),
}

#: Bond-forming reactions, the second half of a crossover.
#:
#: ``join_1`` forms a bond between the ``[1*]`` attachment points of two
#: separate pieces. ``close_2`` then forms the second bond between the two
#: remaining ``[2*]`` attachment points of the *same* molecule (an intramolecular
#: reaction, hence the parentheses in the reactant template), which is the step
#: that closes the recombined ring. ``close_1`` does the same for a pair of
#: ``[1*]`` points, used when both pieces come from a ``ring_open`` cut.
JOIN_REACTIONS: Dict[str, str] = {
    "join_1": "[1*]-[*:1].[1*]-[*:2]>>[*:1]-[*:2]",
    "close_1": "([1*]-[*:1].[1*]-[*:2])>>[*:1]-[*:2]",
    "close_2": "([2*]-[*:1].[2*]-[*:2])>>[*:1]-[*:2]",
}

#: The mutation rule set, keyed by operator name.
#:
#: Each entry is the list of reaction SMARTS that operator may draw from; the
#: operator picks one rule and one match with the caller's generator. Aromatic
#: atoms and bonds are excluded wherever a rule would otherwise destroy an
#: aromatic system: single/double/triple bond symbols in SMARTS never match an
#: aromatic bond, and ``!a`` excludes aromatic atoms explicitly.
MUTATION_REACTIONS: Dict[str, List[str]] = {
    # Insert one atom into an existing single bond.
    "atom_insertion": [
        "[*:1]-[*:2]>>[*:1]-[CH2]-[*:2]",
        "[*:1]-[*:2]>>[*:1]-[NH]-[*:2]",
        "[*:1]-[*:2]>>[*:1]-[O]-[*:2]",
        "[*:1]-[*:2]>>[*:1]-[S]-[*:2]",
        "[*:1]-[*:2]>>[*:1]-[CH2]-[CH2]-[*:2]",
    ],
    # Remove a two-connected atom (bridging) or a terminal atom.
    "atom_deletion": [
        "[*:1]-[*;D2;!a:2]-[*:3]>>[*:1]-[*:3]",
        "[*:1]=[*;D2;!a:2]-[*:3]>>[*:1]=[*:3]",
        "[*:1]-[*;D1;!#1:2]>>[*:1]",
        # Dealkylation of a trisubstituted aromatic nitrogen: the product is
        # written as [nH] explicitly, because an aromatic nitrogen left with a
        # free valence gets no implicit hydrogen and could not be kekulized.
        "[n;X3:1]-[*;D1;!#1:2]>>[nH:1]",
    ],
    # Swap one element for another of compatible valence. The degree
    # constraints are the valence guard; sanitization catches the rest.
    "atom_substitution": [
        "[#6;!a;D1,D2,D3:1]>>[#7:1]",
        "[#6;!a;D1,D2:1]>>[#8:1]",
        "[#6;!a;D1,D2:1]>>[#16:1]",
        "[#7;!a;D1,D2,D3:1]>>[#6:1]",
        "[#8;!a;D1,D2:1]>>[#6:1]",
        "[#8;!a;D1,D2:1]>>[#7:1]",
        "[#8;!a;D1,D2:1]>>[#16:1]",
        "[#16;!a;D1,D2:1]>>[#8:1]",
        "[c;D2:1]>>[n:1]",
        "[n;D2:1]>>[c:1]",
        "[#6;D1:1]>>[#9:1]",
        "[#6;D1:1]>>[#17:1]",
    ],
    # Change the order of a non-aromatic bond. These SMARTS can never match an
    # aromatic bond, so an aromatic ring is structurally safe from this operator.
    "bond_order_change": [
        "[*;!a:1]-[*;!a:2]>>[*:1]=[*:2]",
        "[*;!a:1]=[*;!a:2]>>[*:1]-[*:2]",
        "[#6;!a;!R:1]=[#6;!a;!R:2]>>[*:1]#[*:2]",
        "[#6;!a:1]#[#6;!a:2]>>[*:1]=[*:2]",
    ],
    # Open a ring by deleting one ring bond. The product template is a single
    # component because the two atoms stay connected through the rest of the ring.
    "ring_open": [
        "[*:1]@[*:2]>>([*:1].[*:2])",
    ],
    # Close a ring by forming a bond between the two ends of a mapped path of
    # 3 to 6 atoms, giving a new 3- to 6-membered ring. Every atom of the path
    # is mapped, because unmapped reactant atoms would be deleted from the
    # product. ``!H0`` on the end atoms leaves a hydrogen to give up.
    "ring_close": [
        "([*;!H0:1]~[*:2]~[*;!H0:3])>>[*:1]1~[*:2]~[*:3]1",
        "([*;!H0:1]~[*:2]~[*:3]~[*;!H0:4])>>[*:1]1~[*:2]~[*:3]~[*:4]1",
        "([*;!H0:1]~[*:2]~[*:3]~[*:4]~[*;!H0:5])>>[*:1]1~[*:2]~[*:3]~[*:4]~[*:5]1",
        ("([*;!H0:1]~[*:2]~[*:3]~[*:4]~[*:5]~[*;!H0:6])>>"
         "[*:1]1~[*:2]~[*:3]~[*:4]~[*:5]~[*:6]1"),
    ],
}

#: Generic building blocks grafted by :func:`append_fragment`.
#:
#: Deliberately small and generic: common medicinal-chemistry substituents and a
#: few rings. Replace or extend this list to bias the search towards a chemistry
#: of your own.
BUILDING_BLOCKS: List[str] = [
    "C", "CC", "CCC", "C(C)C", "C1CC1", "F", "Cl", "Br", "O", "N", "S",
    "OC", "N(C)C", "C#N", "C(=O)O", "C(=O)N", "C(=O)C", "S(=O)(=O)N",
    "[N+](=O)[O-]", "C(F)(F)F", "c1ccccc1", "c1ccncc1", "C1CCNCC1",
    "C1CCOCC1", "c1cc[nH]c1", "c1ccsc1",
]

#: Names of the individual mutation operators, in registration order.
MUTATION_OPERATORS: List[str] = [
    "atom_insertion", "atom_deletion", "atom_substitution",
    "bond_order_change", "ring_bond_change", "append_fragment",
    "delete_fragment",
]

#: Default upper bound on heavy atoms, matching the design note's target of
#: "a few aromatic rings at most".
DEFAULT_MAX_HEAVY_ATOMS: int = 40

#: Default lower bound on heavy atoms: below this a product is a fragment, not
#: a drug-like molecule.
DEFAULT_MIN_HEAVY_ATOMS: int = 8

#: Default number of products an operator returns. A graph operator can
#: legitimately enumerate dozens of matches; returning them all would flood the
#: pool, so one product is drawn at random by default.
DEFAULT_MAX_PRODUCTS: int = 1


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _rdkit_quiet() -> Iterator[None]:
    """
    Silences RDKit's own logging for the duration of a block.

    Sanitization failures are an ordinary outcome here and RDKit reports each
    one on stderr, which would drown a GA run. The exact previous state of every
    ``rdApp`` stream is captured and restored on exit, so an operator call is
    neutral: importing this module never silences RDKit globally, and restoring
    never switches on a stream (such as ``rdApp.debug``) that the caller had
    deliberately left off.

    Yields:
        None: Control to the wrapped block.
    """
    if RDLogger is None:
        yield
        return
    enabled = []
    try:
        from rdkit import rdBase
        for entry in rdBase.LogStatus().split("\n"):
            name, _, state = entry.partition(":")
            if state.strip() == "enabled":
                enabled.append(name.strip())
    except Exception:  # pragma: no cover - older RDKit without LogStatus
        enabled = ["rdApp.warning", "rdApp.error"]
    RDLogger.DisableLog('rdApp.*')
    try:
        yield
    finally:
        for name in enabled:
            RDLogger.EnableLog(name)


@functools.lru_cache(maxsize=512)
def _reaction(smarts: str):
    """
    Builds and caches an RDKit reaction from its SMARTS.

    Args:
        smarts (str): The reaction SMARTS.

    Returns:
        Optional[AllChem.ChemicalReaction]: The compiled reaction, or None if it
            does not compile or RDKit is unavailable.
    """
    if AllChem is None:
        return None
    try:
        with _rdkit_quiet():
            return AllChem.ReactionFromSmarts(smarts)
    except Exception as exc:  # pragma: no cover - only for a malformed rule
        logger.debug("Reaction SMARTS %r did not compile: %s", smarts, exc)
        return None


def _parse(smiles: str, kekulize: bool = False):
    """
    Parses a SMILES string into an RDKit molecule.

    Args:
        smiles (str): The SMILES string to parse.
        kekulize (bool): If True, aromatic bonds are replaced by an alternating
            single/double pattern and aromatic flags are cleared. Ring-cutting
            rules need this, because a fragment of an aromatic ring that keeps
            its aromatic flags can never be sanitized.

    Returns:
        Optional[Chem.Mol]: The molecule, or None if the input is empty, not
            parseable, or RDKit is unavailable.
    """
    if Chem is None or not smiles or not isinstance(smiles, str):
        return None
    try:
        with _rdkit_quiet():
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            if kekulize:
                mol = Chem.Mol(mol)
                Chem.Kekulize(mol, clearAromaticFlags=True)
            return mol
    except Exception as exc:
        logger.debug("SMILES %r could not be parsed: %s", smiles, exc)
        return None


def _relax_implicit_hydrogens(mol) -> None:
    """
    Lets atoms that lost a neighbour take a hydrogen back.

    An atom written in SMILES as ``n(C)`` or ``N(C)(C)C`` carries the "no
    implicit hydrogens" flag. When a reaction or a cut removes one of its
    neighbours, that flag survives into the product and leaves the atom with an
    unfillable free valence, so the product cannot be kekulized and the whole
    edit is lost. Clearing the flag on atoms that carry no explicit hydrogen
    restores RDKit's normal behaviour of computing the hydrogen count from the
    valence; atoms with an explicit count, such as ``[nH]``, are left alone.

    Args:
        mol (Chem.Mol): The product molecule, modified in place.

    Returns:
        None
    """
    try:
        for atom in mol.GetAtoms():
            if atom.GetNoImplicit() and atom.GetNumExplicitHs() == 0:
                atom.SetNoImplicit(False)
        mol.UpdatePropertyCache(strict=False)
    except Exception as exc:
        logger.debug("Could not relax implicit hydrogen counts: %s", exc)


def _product_smiles(mol) -> Optional[str]:
    """
    Sanitizes a reaction product and returns its canonical SMILES.

    This is the single gate every product passes through. A product is rejected
    when it does not sanitize, still carries an attachment point, or is not a
    single connected fragment: a genetic algorithm must never put a salt, a
    mixture or a dangling dummy atom into the pool.

    Args:
        mol (Chem.Mol): The raw reaction product.

    Returns:
        Optional[str]: The canonical SMILES, or None if the product is rejected.
    """
    if Chem is None or mol is None:
        return None
    try:
        with _rdkit_quiet():
            _relax_implicit_hydrogens(mol)
            raw = Chem.MolToSmiles(mol)
            if not raw or "." in raw or "*" in raw:
                return None
            clean = Chem.MolFromSmiles(raw)
            if clean is None:
                return None
            Chem.SanitizeMol(clean)
            return Chem.MolToSmiles(clean, canonical=True)
    except Exception as exc:
        logger.debug("Product rejected during sanitization: %s", exc)
        return None


def _num_aromatic_rings(mol) -> int:
    """
    Counts the aromatic rings of a molecule.

    Args:
        mol (Chem.Mol): The molecule to inspect.

    Returns:
        int: The number of aromatic rings, or 0 if unavailable.
    """
    if mol is None or rdMolDescriptors is None:
        return 0
    try:
        with _rdkit_quiet():
            return rdMolDescriptors.CalcNumAromaticRings(mol)
    except Exception:
        return 0


def _size_ok(smiles: str, min_heavy_atoms: int, max_heavy_atoms: int) -> bool:
    """
    Checks a product against the heavy-atom size guards.

    Args:
        smiles (str): Canonical SMILES of the product.
        min_heavy_atoms (int): Minimum number of heavy atoms, inclusive.
        max_heavy_atoms (int): Maximum number of heavy atoms, inclusive.

    Returns:
        bool: True if the product is within bounds.
    """
    mol = _parse(smiles)
    if mol is None:
        return False
    n_heavy = mol.GetNumHeavyAtoms()
    return min_heavy_atoms <= n_heavy <= max_heavy_atoms


def _finalize(products: Iterable, rng: np.random.Generator,
              exclude: Sequence[str] = (), **params) -> List[str]:
    """
    Turns raw reaction products into the operator's return value.

    Products are visited in an order drawn from ``rng``, so that a seeded run
    returns the same subset every time; each one is sanitized, canonicalized,
    size-checked, deduplicated and checked against the excluded states (normally
    the parents, since a "mutation" giving the parent back is a no-op). At most
    ``max_products`` SMILES are returned.

    Args:
        products (Iterable[Chem.Mol]): The raw products to filter.
        rng (numpy.random.Generator): Generator used to order the candidates.
        exclude (Sequence[str]): Canonical SMILES that must not be returned,
            typically the parent states.
        **params: Size and count guards. Recognized keys are
            ``min_heavy_atoms`` (default 8), ``max_heavy_atoms`` (default 40)
            and ``max_products`` (default 1).

    Returns:
        List[str]: Canonical, deduplicated, single-fragment SMILES, possibly
            empty.
    """
    min_heavy = int(params.get("min_heavy_atoms", DEFAULT_MIN_HEAVY_ATOMS))
    max_heavy = int(params.get("max_heavy_atoms", DEFAULT_MAX_HEAVY_ATOMS))
    max_products = int(params.get("max_products", DEFAULT_MAX_PRODUCTS))

    candidates = list(products)
    if not candidates or max_products <= 0:
        return []

    order = rng.permutation(len(candidates))
    excluded = set(exclude)
    seen: set = set()
    kept: List[str] = []
    n_rejected = 0

    for index in order:
        smiles = _product_smiles(candidates[int(index)])
        if smiles is None or smiles in excluded or smiles in seen:
            n_rejected += 1
            continue
        if not _size_ok(smiles, min_heavy, max_heavy):
            n_rejected += 1
            continue
        seen.add(smiles)
        kept.append(smiles)
        if len(kept) >= max_products:
            break

    logger.debug("Finalized %d product(s), %d candidate(s) rejected.",
                 len(kept), n_rejected)
    return kept


def _run_reaction(smarts: str, reactants: Tuple) -> List:
    """
    Runs a reaction and returns every product molecule it yields.

    Args:
        smarts (str): The reaction SMARTS to apply.
        reactants (Tuple[Chem.Mol, ...]): The reactant molecules, in template
            order.

    Returns:
        List[Chem.Mol]: The products of every matching product set, flattened.
            Empty when the reaction does not compile, does not match, or raises.
    """
    rxn = _reaction(smarts)
    if rxn is None or any(r is None for r in reactants):
        return []
    try:
        with _rdkit_quiet():
            product_sets = rxn.RunReactants(reactants)
    except Exception as exc:
        logger.debug("Reaction %r failed to run: %s", smarts, exc)
        return []
    return [product for product_set in product_sets for product in product_set]


def _attachment_count(mol, label: int) -> int:
    """
    Counts the attachment points of a given isotope label in a molecule.

    Args:
        mol (Chem.Mol): The molecule, typically an unsanitized cut fragment.
        label (int): The isotope label of the dummy atoms to count.

    Returns:
        int: The number of matching dummy atoms.
    """
    if mol is None:
        return 0
    try:
        return sum(1 for atom in mol.GetAtoms()
                   if atom.GetAtomicNum() == 0 and atom.GetIsotope() == label)
    except Exception:
        return 0


def _split_fragments(mol) -> List:
    """
    Splits a reaction product into its disconnected fragments.

    Cut products are deliberately left unsanitized: an aromatic ring opened at
    one bond cannot be sanitized until it has been recombined.

    Args:
        mol (Chem.Mol): The product molecule to split.

    Returns:
        List[Chem.Mol]: The fragments, or an empty list on failure.
    """
    if Chem is None or mol is None:
        return []
    try:
        with _rdkit_quiet():
            return list(Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False))
    except Exception as exc:
        logger.debug("Could not split a cut product into fragments: %s", exc)
        return []


def _cut_acyclic(smiles: str) -> List:
    """
    Cuts every acyclic single bond of a molecule, one at a time.

    Args:
        smiles (str): SMILES of the molecule to cut.

    Returns:
        List[Chem.Mol]: The resulting fragments, each carrying exactly one
            ``[1*]`` attachment point. Empty if the molecule has no acyclic
            single bond.
    """
    # Kekulized, like the ring cuts: a fragment that keeps its aromatic flags
    # and loses a substituent on an aromatic nitrogen can no longer be
    # kekulized, and every product built from it would be thrown away.
    mol = _parse(smiles, kekulize=True)
    if mol is None:
        return []
    fragments = []
    for product in _run_reaction(CUT_REACTIONS["acyclic"], (mol,)):
        for fragment in _split_fragments(product):
            if _attachment_count(fragment, 1) == 1:
                fragments.append(fragment)
    return fragments


def _cut_ring(smiles: str, rng: np.random.Generator) -> List:
    """
    Cuts two ring bonds of a molecule, splitting its ring system in two.

    The molecule is kekulized first, so that the rules also apply to aromatic
    rings: a fragment that kept its aromatic flags could never be sanitized,
    whereas a kekulized fragment can be recombined and will regain aromaticity
    on sanitization if the new ring system allows it.

    Args:
        smiles (str): SMILES of the molecule to cut.
        rng (numpy.random.Generator): Generator used to choose the excision
            rule.

    Returns:
        List[Chem.Mol]: The resulting pieces, each carrying exactly one ``[1*]``
            and one ``[2*]`` attachment point so that
            :data:`JOIN_REACTIONS` can reconnect them in a defined order. Empty
            if the molecule has no ring.
    """
    mol = _parse(smiles, kekulize=True)
    if mol is None:
        return []
    rule_names = ["ring_excise_1", "ring_excise_2"]
    order = rng.permutation(len(rule_names))
    pieces = []
    for index in order:
        rule = rule_names[int(index)]
        for product in _run_reaction(CUT_REACTIONS[rule], (mol,)):
            for fragment in _split_fragments(product):
                if (_attachment_count(fragment, 1) == 1
                        and _attachment_count(fragment, 2) == 1):
                    pieces.append(fragment)
        if pieces:
            break
    return pieces


# ---------------------------------------------------------------------------
# Layer 1 - crossover on canonical SMILES
# ---------------------------------------------------------------------------

def crossover_nonring(smiles_a: str, smiles_b: str, rng: np.random.Generator,
                      **params) -> List[str]:
    """
    Recombines two molecules by cutting one acyclic bond in each.

    This is the non-ring half of the Graph-GA crossover: one acyclic single bond
    is cut in each parent, which splits each graph into two pieces, and one piece
    of the first parent is joined to one piece of the second. Ring systems are
    carried along whole, so this operator shuffles substituents and scaffold
    halves without inventing new rings.

    Args:
        smiles_a (str): SMILES of the first parent.
        smiles_b (str): SMILES of the second parent.
        rng (numpy.random.Generator): Generator used for every stochastic
            choice, namely which cut products are examined and in which order.
        **params: Optional guards. ``min_heavy_atoms`` (default 8),
            ``max_heavy_atoms`` (default 40), ``max_products`` (default 1) and
            ``drop_parents`` (default True, which rejects a child identical to
            either parent).

    Returns:
        List[str]: Canonical SMILES of the children, possibly empty. A parent
            with no acyclic single bond, such as benzene, yields nothing, which
            is an ordinary outcome and not an error.
    """
    pieces_a = _cut_acyclic(smiles_a)
    pieces_b = _cut_acyclic(smiles_b)
    if not pieces_a or not pieces_b:
        logger.debug("Non-ring crossover: no acyclic cut available.")
        return []

    products = []
    pair_order = rng.permutation(len(pieces_a) * len(pieces_b))
    pairs = list(itertools.product(range(len(pieces_a)), range(len(pieces_b))))
    for flat_index in pair_order:
        index_a, index_b = pairs[int(flat_index)]
        products.extend(_run_reaction(JOIN_REACTIONS["join_1"],
                                      (pieces_a[index_a], pieces_b[index_b])))
        if len(products) >= 32:
            break

    exclude = _parent_exclusions(smiles_a, smiles_b, params)
    return _finalize(products, rng, exclude=exclude, **params)


def crossover_ring(smiles_a: str, smiles_b: str, rng: np.random.Generator,
                   **params) -> List[str]:
    """
    Recombines the ring systems of two molecules.

    This is the ring half of the Graph-GA crossover, and the delicate one. Two
    ring bonds are cut in each parent, which splits each ring system into two
    pieces carrying two attachment points apiece; a piece of the first parent is
    then joined to a piece of the second at both points, closing a *new* ring
    built from atoms of both parents. Ring count, ring size and ring fusion can
    all change, which is what allows the algorithm to invent ring systems rather
    than only shuffle existing ones.

    Cutting ring bonds blindly as if they were acyclic bonds would be wrong:
    breaking a single ring bond does not disconnect the graph, so a two-component
    product template would duplicate every atom that is still connected through
    the rest of the ring. Hence the separate rules in :data:`CUT_REACTIONS`.

    Args:
        smiles_a (str): SMILES of the first parent.
        smiles_b (str): SMILES of the second parent.
        rng (numpy.random.Generator): Generator used for every stochastic
            choice: which excision rule is used, and which piece pairs are
            examined and in which order.
        **params: Optional guards. ``min_heavy_atoms`` (default 8),
            ``max_heavy_atoms`` (default 40), ``max_products`` (default 1),
            ``max_ring_size`` (default 9, rejecting products that contain a
            larger ring, which keeps the operator from drifting into
            macrocycles) and ``drop_parents`` (default True).

    Returns:
        List[str]: Canonical SMILES of the children, possibly empty. An acyclic
            parent yields nothing.
    """
    pieces_a = _cut_ring(smiles_a, rng)
    pieces_b = _cut_ring(smiles_b, rng)
    if not pieces_a or not pieces_b:
        logger.debug("Ring crossover: at least one parent has no cuttable ring.")
        return []

    joined = []
    pairs = list(itertools.product(range(len(pieces_a)), range(len(pieces_b))))
    pair_order = rng.permutation(len(pairs))
    for flat_index in pair_order:
        index_a, index_b = pairs[int(flat_index)]
        joined.extend(_run_reaction(JOIN_REACTIONS["join_1"],
                                    (pieces_a[index_a], pieces_b[index_b])))
        if len(joined) >= 32:
            break

    # Second bond: the two remaining [2*] points of the same molecule, so the
    # new ring is closed.
    closed = []
    for intermediate in joined:
        closed.extend(_run_reaction(JOIN_REACTIONS["close_2"], (intermediate,)))

    exclude = _parent_exclusions(smiles_a, smiles_b, params)
    children = _finalize(closed, rng, exclude=exclude, **params)
    max_ring_size = int(params.get("max_ring_size", 9))
    return [child for child in children if _max_ring_size(child) <= max_ring_size]


def graph_crossover(smiles_a: str, smiles_b: str, rng: np.random.Generator,
                    **params) -> List[str]:
    """
    Recombines two molecules with the Graph-GA crossover.

    One of the two published crossover modes is drawn at random, the ring mode
    with probability ``ring_probability``; if it yields nothing, the other mode
    is tried, since an acyclic parent cannot be cut on a ring and a parent with
    no acyclic bond cannot be cut off a ring.

    This signature is pinned: :meth:`pepflex.molecule.molecule.Molecule.default_crossover`
    calls it as ``graph_crossover(state_a, state_b, rng)`` and expects a list of
    SMILES strings.

    Args:
        smiles_a (str): SMILES of the first parent.
        smiles_b (str): SMILES of the second parent.
        rng (numpy.random.Generator): Generator used for every stochastic
            choice, including the choice of crossover mode.
        **params: Optional guards, forwarded to :func:`crossover_ring` and
            :func:`crossover_nonring`, plus ``ring_probability`` (default 0.5).

    Returns:
        List[str]: Canonical SMILES of the children, possibly empty. An empty
            list is an ordinary outcome: no pair of cut bonds yielded a
            sanitizable product.
    """
    if not smiles_a or not smiles_b:
        return []

    ring_probability = float(params.pop("ring_probability", 0.5))
    modes = ([crossover_ring, crossover_nonring]
             if rng.random() < ring_probability
             else [crossover_nonring, crossover_ring])

    for mode in modes:
        children = mode(smiles_a, smiles_b, rng, **params)
        if children:
            return children
    return []


def _parent_exclusions(smiles_a: str, smiles_b: Optional[str],
                       params: Dict) -> Tuple[str, ...]:
    """
    Builds the list of states a product must not be identical to.

    Args:
        smiles_a (str): SMILES of the first parent.
        smiles_b (Optional[str]): SMILES of the second parent, if any.
        params (Dict): The operator parameters; ``drop_parents`` (default True)
            decides whether the parents are excluded at all.

    Returns:
        Tuple[str, ...]: Canonical SMILES to exclude, possibly empty.
    """
    if not params.get("drop_parents", True):
        return ()
    parents = [smiles_a, smiles_b]
    canonical = []
    for parent in parents:
        if not parent:
            continue
        mol = _parse(parent)
        if mol is not None:
            canonical.append(Chem.MolToSmiles(mol, canonical=True))
    return tuple(canonical)


def _max_ring_size(smiles: str) -> int:
    """
    Returns the size of the largest ring of a molecule.

    Args:
        smiles (str): Canonical SMILES of the molecule.

    Returns:
        int: The number of atoms in the largest ring, 0 if acyclic or invalid.
    """
    mol = _parse(smiles)
    if mol is None:
        return 0
    try:
        rings = mol.GetRingInfo().AtomRings()
        return max((len(ring) for ring in rings), default=0)
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# Layer 1 - mutation on canonical SMILES
# ---------------------------------------------------------------------------

def _apply_mutation_rules(smiles: str, rules: Sequence[str],
                          rng: np.random.Generator, kekulize: bool = False,
                          **params) -> List[str]:
    """
    Applies one randomly chosen rule from a rule set to a molecule.

    The rules are tried in an order drawn from ``rng`` and the first one that
    yields an accepted product wins, so that an operator whose first rule does
    not match the input is still productive.

    Args:
        smiles (str): SMILES of the parent molecule.
        rules (Sequence[str]): The reaction SMARTS to draw from.
        rng (numpy.random.Generator): Generator used to order the rules and the
            products.
        kekulize (bool): Whether the parent must be kekulized before matching.
        **params: Size and count guards, forwarded to :func:`_finalize`.

    Returns:
        List[str]: Canonical SMILES of the products, possibly empty.
    """
    mol = _parse(smiles, kekulize=kekulize)
    if mol is None or not rules:
        return []
    exclude = _parent_exclusions(smiles, None, params)
    order = rng.permutation(len(rules))
    for index in order:
        products = _run_reaction(rules[int(index)], (mol,))
        children = _finalize(products, rng, exclude=exclude, **params)
        if children:
            return children
    return []


def atom_insertion(smiles: str, rng: np.random.Generator, **params) -> List[str]:
    """
    Inserts one atom into an existing single bond.

    A carbon, nitrogen, oxygen or sulfur is spliced into a non-aromatic single
    bond, lengthening a chain or expanding a saturated ring by one atom.

    Args:
        smiles (str): SMILES of the parent molecule.
        rng (numpy.random.Generator): Generator used for every stochastic
            choice.
        **params: Optional guards: ``min_heavy_atoms`` (default 8),
            ``max_heavy_atoms`` (default 40), ``max_products`` (default 1),
            ``drop_parents`` (default True).

    Returns:
        List[str]: Canonical SMILES of the products, possibly empty.
    """
    return _apply_mutation_rules(smiles, MUTATION_REACTIONS["atom_insertion"],
                                 rng, **params)


def atom_deletion(smiles: str, rng: np.random.Generator, **params) -> List[str]:
    """
    Deletes one atom, reconnecting its neighbours when it was bridging.

    A two-connected non-aromatic atom is removed and its two neighbours are
    bonded together; alternatively a terminal atom is simply removed.

    Args:
        smiles (str): SMILES of the parent molecule.
        rng (numpy.random.Generator): Generator used for every stochastic
            choice.
        **params: Optional guards, as in :func:`atom_insertion`.

    Returns:
        List[str]: Canonical SMILES of the products, possibly empty.
    """
    return _apply_mutation_rules(smiles, MUTATION_REACTIONS["atom_deletion"],
                                 rng, **params)


def atom_substitution(smiles: str, rng: np.random.Generator, **params) -> List[str]:
    """
    Swaps one atom for another element of compatible valence.

    The rule set covers the usual bioisosteric single-atom swaps (C to N, C to
    O, C to S, N to C, O to N, aromatic c to n, and halogenation of a terminal
    carbon). Each rule constrains the degree of the atom it matches, so a swap
    that could not possibly satisfy the valence of the replacement element is
    never attempted; anything that slips through is caught by sanitization.

    Args:
        smiles (str): SMILES of the parent molecule.
        rng (numpy.random.Generator): Generator used for every stochastic
            choice.
        **params: Optional guards, as in :func:`atom_insertion`.

    Returns:
        List[str]: Canonical SMILES of the products, possibly empty.
    """
    return _apply_mutation_rules(smiles, MUTATION_REACTIONS["atom_substitution"],
                                 rng, **params)


def bond_order_change(smiles: str, rng: np.random.Generator, **params) -> List[str]:
    """
    Changes the order of one non-aromatic bond.

    Single, double and triple bonds are interconverted. Aromatic bonds are never
    touched: every rule in the set is written with an explicit single, double or
    triple bond symbol, which in SMARTS cannot match an aromatic bond, and the
    matched atoms are required to be non-aromatic. As an extra guard, a product
    with fewer aromatic rings than its parent is rejected, so this operator can
    never be the one that breaks an aromatic ring.

    Args:
        smiles (str): SMILES of the parent molecule.
        rng (numpy.random.Generator): Generator used for every stochastic
            choice.
        **params: Optional guards, as in :func:`atom_insertion`.

    Returns:
        List[str]: Canonical SMILES of the products, possibly empty.
    """
    parent = _parse(smiles)
    if parent is None:
        return []
    parent_aromatic_rings = _num_aromatic_rings(parent)
    children = _apply_mutation_rules(
        smiles, MUTATION_REACTIONS["bond_order_change"], rng, **params)
    kept = []
    for child in children:
        if _num_aromatic_rings(_parse(child)) < parent_aromatic_rings:
            logger.debug("bond_order_change rejected %r: aromatic ring lost.", child)
            continue
        kept.append(child)
    return kept


def ring_bond_change(smiles: str, rng: np.random.Generator, **params) -> List[str]:
    """
    Opens or closes a ring.

    This is the operator that lets the algorithm change the ring topology of a
    molecule on its own, independently of crossover, and so deserves care.

    * **Opening** deletes one ring bond. The product template has to be a single
      component, because the two atoms of a ring bond stay connected through the
      rest of the ring; the molecule is kekulized first so that an aromatic ring
      can be opened into a polyene rather than into an unsanitizable fragment.
    * **Closing** forms a bond between the two ends of a path of three to six
      atoms, creating a new ring of that size. Every atom of the path is mapped
      in the rule, because an unmapped reactant atom would be deleted from the
      product, and both end atoms are required to carry a hydrogen to give up.

    Args:
        smiles (str): SMILES of the parent molecule.
        rng (numpy.random.Generator): Generator used for every stochastic
            choice, including whether the ring is opened or closed.
        **params: Optional guards, as in :func:`atom_insertion`, plus
            ``open_probability`` (default 0.5, the chance of attempting an
            opening first) and ``max_ring_size`` (default 9, rejecting products
            containing a larger ring).

    Returns:
        List[str]: Canonical SMILES of the products, possibly empty. An acyclic
            molecule can only be closed, and a molecule with no suitable path
            can only be opened.
    """
    open_probability = float(params.pop("open_probability", 0.5))
    max_ring_size = int(params.pop("max_ring_size", 9))

    attempts = [("ring_open", True), ("ring_close", False)]
    if rng.random() >= open_probability:
        attempts.reverse()

    for rule_key, kekulize in attempts:
        children = _apply_mutation_rules(smiles, MUTATION_REACTIONS[rule_key],
                                         rng, kekulize=kekulize, **params)
        children = [child for child in children
                    if _max_ring_size(child) <= max_ring_size]
        if children:
            return children
    return []


def append_fragment(smiles: str, rng: np.random.Generator, **params) -> List[str]:
    """
    Grafts a generic building block onto the molecule.

    A building block is drawn from :data:`BUILDING_BLOCKS` and attached to an
    atom that still has a hydrogen to give up, which is the usual way a graph GA
    decorates a scaffold.

    Args:
        smiles (str): SMILES of the parent molecule.
        rng (numpy.random.Generator): Generator used to draw the building block
            and the attachment point.
        **params: Optional guards, as in :func:`atom_insertion`, plus
            ``building_blocks`` (a sequence of SMILES overriding
            :data:`BUILDING_BLOCKS`).

    Returns:
        List[str]: Canonical SMILES of the products, possibly empty.
    """
    blocks = list(params.pop("building_blocks", None) or BUILDING_BLOCKS)
    if not blocks:
        return []
    rules = [f"[*;!H0:1]>>[*:1]-{block}" for block in blocks]
    return _apply_mutation_rules(smiles, rules, rng, **params)


def delete_fragment(smiles: str, rng: np.random.Generator, **params) -> List[str]:
    """
    Prunes a fragment off the molecule.

    One acyclic single bond is cut and one of the two pieces is kept, its
    attachment point being capped with hydrogen. This is the inverse of
    :func:`append_fragment`: it removes a substituent, or a whole branch, in a
    single step.

    Args:
        smiles (str): SMILES of the parent molecule.
        rng (numpy.random.Generator): Generator used to choose the cut bond and
            the piece that is kept.
        **params: Optional guards, as in :func:`atom_insertion`.

    Returns:
        List[str]: Canonical SMILES of the products, possibly empty. A molecule
            with no acyclic single bond yields nothing.
    """
    fragments = _cut_acyclic(smiles)
    if not fragments:
        return []
    capped = []
    for fragment in fragments:
        stripped = _strip_attachment_points(fragment)
        if stripped is not None:
            capped.append(stripped)
    exclude = _parent_exclusions(smiles, None, params)
    return _finalize(capped, rng, exclude=exclude, **params)


def _strip_attachment_points(mol):
    """
    Removes the dummy attachment atoms of a cut fragment.

    Args:
        mol (Chem.Mol): A fragment carrying ``[1*]`` or ``[2*]`` dummy atoms.

    Returns:
        Optional[Chem.Mol]: The fragment with its dummy atoms deleted, the freed
            valence being filled with implicit hydrogen, or None on failure.
    """
    if Chem is None or mol is None:
        return None
    try:
        with _rdkit_quiet():
            editable = Chem.Mol(mol)
            # The atom that loses its attachment point must be allowed to take
            # a hydrogen back. An aromatic nitrogen written as ``n(C)`` carries
            # the "no implicit hydrogens" flag, and leaving it set makes every
            # pruned product unsanitizable.
            for atom in editable.GetAtoms():
                if atom.GetAtomicNum() != 0:
                    continue
                for neighbor in atom.GetNeighbors():
                    neighbor.SetNoImplicit(False)
                    neighbor.SetNumExplicitHs(0)
            return Chem.DeleteSubstructs(editable, Chem.MolFromSmarts("[#0]"))
    except Exception as exc:
        logger.debug("Could not strip attachment points: %s", exc)
        return None


#: The individual mutation functions, keyed by operator name. Used by
#: :func:`graph_mutate` and by the registry.
_MUTATION_FUNCTIONS = {
    "atom_insertion": atom_insertion,
    "atom_deletion": atom_deletion,
    "atom_substitution": atom_substitution,
    "bond_order_change": bond_order_change,
    "ring_bond_change": ring_bond_change,
    "append_fragment": append_fragment,
    "delete_fragment": delete_fragment,
}


def graph_mutate(smiles: str, rng: np.random.Generator, **params) -> List[str]:
    """
    Applies one Graph-GA mutation drawn at random.

    An operator is drawn from the seven individual mutations, optionally with
    user-supplied weights, and applied; if it yields nothing, up to
    ``n_tries`` operators are tried in total before giving up. Returning an
    empty list is an ordinary outcome.

    Args:
        smiles (str): SMILES of the parent molecule.
        rng (numpy.random.Generator): Generator used for every stochastic
            choice, including which mutation operator is drawn.
        **params: Optional guards, as in :func:`atom_insertion`, plus
            ``operators`` (a sequence of operator names to draw from, defaulting
            to :data:`MUTATION_OPERATORS`), ``weights`` (a sequence of
            non-negative weights aligned with ``operators``) and ``n_tries``
            (default 3).

    Returns:
        List[str]: Canonical SMILES of the products, possibly empty.

    Raises:
        KeyError: If ``operators`` names an operator that does not exist. That
            is a configuration error, not a chemistry failure, so it raises.
    """
    if not smiles:
        return []

    names = list(params.pop("operators", None) or MUTATION_OPERATORS)
    unknown = [name for name in names if name not in _MUTATION_FUNCTIONS]
    if unknown:
        raise KeyError(f"Unknown graph mutation operator(s): {unknown}. "
                       f"Available: {sorted(_MUTATION_FUNCTIONS)}")

    weights = params.pop("weights", None)
    probabilities = None
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (len(names),) or weights.sum() <= 0:
            raise ValueError("'weights' must be one non-negative weight per "
                             "operator, with a positive sum.")
        probabilities = weights / weights.sum()

    n_tries = max(1, int(params.pop("n_tries", 3)))
    for _ in range(n_tries):
        name = str(rng.choice(names, p=probabilities))
        children = _MUTATION_FUNCTIONS[name](smiles, rng, **params)
        if children:
            logger.debug("graph_mutate applied '%s' to %r.", name, smiles)
            return children
    logger.debug("graph_mutate produced nothing for %r after %d tries.",
                 smiles, n_tries)
    return []


# ---------------------------------------------------------------------------
# Layer 2 - Operator classes and registration
# ---------------------------------------------------------------------------

class GraphMutator(Mutator):
    """
    Wraps a state-level graph mutation as a framework ``Mutator``.

    The wrapped function works on SMILES strings; this class lifts it to
    ``Molecule`` objects, which is the signature the round pipeline and the
    operator registry expect.

    Attributes:
        name (str): The registry key of this operator.
        function (Callable): The wrapped state-level function.
        default_params (dict): Parameters merged into every call, overridden by
            the parameters passed at call time.
        rng (Optional[numpy.random.Generator]): Generator used by the
            ``apply_mutations`` adapter, which the round processor calls without
            one.

    Class Attributes:
        individual_cls (type): ``Molecule``, the class
            :meth:`pepflex.core.operators.Mutator.apply_mutations` builds its
            throwaway parent from.
    """

    individual_cls = Molecule

    def __init__(self, function, name: Optional[str] = None,
                 rng: Optional[np.random.Generator] = None, **default_params):
        """
        Initializes the wrapper.

        Args:
            function (Callable): A state-level function with the signature
                ``(smiles, rng, **params) -> List[str]``.
            name (Optional[str]): Registry key. Defaults to the function name.
            rng (Optional[numpy.random.Generator]): Generator used only by
                ``apply_mutations``. Pass a seeded generator to make a round
                reproducible.
            **default_params: Parameters applied to every call.
        """
        super().__init__(name=name or getattr(function, "__name__", None),
                         rng=rng)
        self.function = function
        self.default_params = dict(default_params)

    def __call__(self, individual: Molecule, rng: np.random.Generator,
                 **params) -> List[Molecule]:
        """
        Mutates one molecule.

        Args:
            individual (Molecule): The parent, treated as read-only.
            rng (numpy.random.Generator): Generator for every stochastic choice.
            **params: Parameters forwarded to the wrapped function, overriding
                this instance's defaults.

        Returns:
            List[Molecule]: The children, possibly empty. Each carries its
                parent's identifier in ``source_generation_params`` and a
                history entry naming this operator.
        """
        merged = {**self.default_params, **params}
        children = []
        for state in self.function(individual.get_state(), rng, **merged):
            child = Molecule.from_state(state, source_generation_params={
                "type": "mutation",
                "operator": self.name,
                "parent_id": individual.individual_id,
            })
            child.add_history_entry("graph_mutation", {
                "operator": self.name,
                "parent_id": individual.individual_id,
            })
            children.append(child)
        return children

    # No apply_mutations override: the adapter inherited from
    # pepflex.core.operators.Mutator does exactly what this class used to do
    # itself -- it draws from self.rng, goes through __call__ so default_params
    # are merged, and returns the input state unchanged when nothing was
    # produced -- and every other operator family now shares it.


class GraphCrossover(Crossover):
    """
    Wraps a state-level graph crossover as a framework ``Crossover``.

    Attributes:
        name (str): The registry key of this operator.
        function (Callable): The wrapped state-level function.
        default_params (dict): Parameters merged into every call.
    """

    def __init__(self, function, name: Optional[str] = None, **default_params):
        """
        Initializes the wrapper.

        Args:
            function (Callable): A state-level function with the signature
                ``(smiles_a, smiles_b, rng, **params) -> List[str]``.
            name (Optional[str]): Registry key. Defaults to the function name.
            **default_params: Parameters applied to every call.
        """
        super().__init__(name=name or getattr(function, "__name__", None))
        self.function = function
        self.default_params = dict(default_params)

    def __call__(self, parent_a: Molecule, parent_b: Molecule,
                 rng: np.random.Generator, **params) -> List[Molecule]:
        """
        Recombines two molecules.

        Args:
            parent_a (Molecule): The first parent, read-only.
            parent_b (Molecule): The second parent, read-only.
            rng (numpy.random.Generator): Generator for every stochastic choice.
            **params: Parameters forwarded to the wrapped function, overriding
                this instance's defaults.

        Returns:
            List[Molecule]: The children, possibly empty.
        """
        merged = {**self.default_params, **params}
        children = []
        states = self.function(parent_a.get_state(), parent_b.get_state(),
                               rng, **merged)
        for state in states:
            child = Molecule.from_state(state, source_generation_params={
                "type": "crossover",
                "operator": self.name,
                "parent1_id": parent_a.individual_id,
                "parent2_id": parent_b.individual_id,
            })
            child.add_history_entry("graph_crossover", {
                "operator": self.name,
                "parents": [parent_a.individual_id, parent_b.individual_id],
            })
            children.append(child)
        return children


def register_graph_operators(registry=OPERATOR_REGISTRY,
                             overwrite: bool = False) -> List[str]:
    """
    Registers every Graph-GA operator under its stable string key.

    The keys are the function names (``"graph_mutate"``, ``"graph_crossover"``,
    ``"atom_insertion"``, and so on), so a configuration file can name an
    operator exactly the way ``PeptideMutator.add_mutation_rule`` already accepts
    a string.

    Args:
        registry (OperatorRegistry): The registry to populate. Defaults to the
            process-wide ``OPERATOR_REGISTRY``.
        overwrite (bool): Whether an existing entry may be replaced. Defaults to
            False, which matches ``scaffold_ops``, ``selfies_ops`` and
            ``crem_ops``: re-registering the same operator (a module reload) is
            a no-op, while a genuine clash with a different operator raises
            instead of letting this module silently win. Pass True only to
            replace entries deliberately.

    Returns:
        List[str]: The keys that were registered.

    Raises:
        KeyError: If a key is already taken by a different operator and
            ``overwrite`` is False.
    """
    entries = {name: GraphMutator(function, name=name)
               for name, function in _MUTATION_FUNCTIONS.items()}
    entries["graph_mutate"] = GraphMutator(graph_mutate, name="graph_mutate")
    entries["graph_crossover"] = GraphCrossover(graph_crossover,
                                                name="graph_crossover")
    entries["crossover_nonring"] = GraphCrossover(crossover_nonring,
                                                  name="crossover_nonring")
    entries["crossover_ring"] = GraphCrossover(crossover_ring,
                                               name="crossover_ring")
    for key, operator in entries.items():
        if overwrite:
            registry.register(key, operator, overwrite=True)
        else:
            registry.register_idempotent(key, operator)
    return sorted(entries)


#: Keys registered at import time, so that naming an operator from a
#: configuration file works as soon as this module is imported.
REGISTERED_OPERATORS: List[str] = register_graph_operators()
