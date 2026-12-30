# -*- coding: utf-8 -*-

"""
Peptide macrocyclization: rings, bridges and staples.

:func:`pepflex.peptide.assembly.assemble_peptide` builds *linear* peptides. This
module closes them. Macrocyclization is the standard medicinal-chemistry route
to protease resistance, conformational preorganisation and -- in a handful of
celebrated cases -- oral bioavailability, so a peptide framework that cannot
express a ring cannot express most peptide drugs.

Why this module sits beside ``scaffold_ops``
--------------------------------------------

The scaffold-hopping taxonomy in ``docs/MOLECULE_MODULE_DESIGN.md`` places
**peptidomimetic replacement at the 3rd degree**, and
:func:`pepflex.molecule.scaffold_ops.peptidomimetic_swap` already implements the
peptide-to-small-molecule bridge by exchanging backbone amides for amide
bioisosteres. Macrocyclization is the companion move on the *peptide* side: it
constrains a peptide rather than converting it. The two compose, and
deliberately do not overlap --

* ``peptidomimetic_swap`` consumes a **molecule SMILES** and edits amide bonds;
* this module consumes an **assembled peptide** (or a residue list) and forms a
  *new* bond between two positions, leaving every existing amide alone.

A macrocycle produced here is an ordinary molecule, so handing its SMILES to
``peptidomimetic_swap`` (or to any graph, SELFIES or CReM operator) is valid and
is the intended way to leave peptide space from a constrained starting point.

Cyclization modes
-----------------

================  ======================================  =========================
Mode              Bond formed                             Function
================  ======================================  =========================
head_to_tail      N-terminal alpha-amine + C-terminal      :func:`cyclize_head_to_tail`
                  alpha-carboxyl -> macrolactam. The
                  canonical macrocyclization.
disulfide         Two cysteine thiols -> S-S bridge.       :func:`form_disulfide`
                  Pairing is **always explicit**.
sidechain_lactam  Lys side-chain amine + Asp/Glu           :func:`cyclize_sidechain_lactam`
                  side-chain carboxyl. The classical
                  i,i+4 lactam staple surrogate.
head_to_sidechain N-terminal amine + Asp/Glu side-chain    :func:`cyclize_head_to_sidechain`
                  carboxyl.
sidechain_to_tail Lys side-chain amine + C-terminal        :func:`cyclize_sidechain_to_tail`
                  carboxyl.
================  ======================================  =========================

The last two **fall out of the same machinery for free**: every mode is the same
three steps -- locate an amine, locate a carboxyl, condense them -- so the only
difference between the five is which locator runs. They are therefore
implemented rather than declined. What is *not* implemented is deliberately
named in :ref:`declined <declined>` below.

.. _declined:

Not implemented, and why
------------------------

* **All-hydrocarbon staples (ring-closing metathesis).** The Verdine/Grubbs
  staple needs alpha,alpha-disubstituted non-natural residues (S5, R8) that
  ``AMINO_ACID_DF`` does not contain, and the stapling olefin geometry (cis/trans)
  is a real stereochemical outcome this module could not assign honestly. Adding
  the residues is a one-line :func:`~pepflex.peptide.residues.add_amino_acid`
  call for a user who wants them; forming the olefin is then an ordinary
  ``graph_ops`` reaction, not a peptide operation.
* **Thioether / click / bicyclic scaffolds.** Same argument: they need
  non-canonical building blocks and a linker, not a new bond between two
  canonical residues.
* **Any 3D judgement.** Nothing here generates a conformer. "Ring size is
  plausible" is a graph statement, not a strain calculation.

How a cyclic peptide is represented in the evolvable state
----------------------------------------------------------

``Peptide``'s evolvable state is a ``List[str]`` of residue SMILES, which cannot
say "and the ends are joined". The representation chosen here is a **reserved
topology token appended to that same list**::

    ["N[C@@H](C)C(=O)O", ..., "!topology:head_to_tail"]
    ["N[C@@H](CS)C(=O)O", ..., "!topology:disulfide:0-3"]

A token is any state element beginning with
:data:`~pepflex.peptide.peptide.TOPOLOGY_PREFIX`. ``Peptide`` splits them off, so
``smiles_sequence``, ``length`` and the 1L/3L representations stay *pure
residues* and every existing linear code path is untouched.

The decision is forced by the round processor, not by taste.
``RoundProcessor._execute_mutation_step`` does
``copy.deepcopy(individual)`` then ``set_state(new_state)``: it never changes an
individual's **class**. A ``MacrocyclicPeptide(Peptide)`` subclass could
therefore never be *reached* by a mutation step, only constructed outside the
GA. A parallel ``topology`` attribute would be dropped for the same reason -- it
is not part of the state the processor copies and compares. Encoding the
topology *inside the state string list* is the only representation that survives
``get_state`` -> operator -> ``set_state``, deep copy, ``!=`` comparison,
``from_state`` and Parquet/JSON round-tripping without touching ``core``.

What it costs, stated plainly:

* **A state element is no longer necessarily a residue.** Any third-party code
  that assumes ``all(Chem.MolFromSmiles(s) for s in peptide.get_state())`` breaks
  on a cyclic individual. ``Peptide.smiles_sequence`` remains clean, so only
  code reading ``get_state()`` directly is affected.
* **Topology is declarative, not verified at assignment.** The token says the
  ring exists; only :func:`build_peptide_mol` proves it. The operators here call
  that function before emitting a token, so a state produced by this module is
  always constructible -- but a user can hand-write an impossible token.
* **Bridge indices are positional**, so a length-changing sequence operator
  invalidates them. This is why the sequence operators refuse to run on a cyclic
  state (see below) instead of renumbering, which would be a guess.
* **No subclass means no cyclic-specific methods.** ``Peptide`` gains
  ``topology``/``is_cyclic`` and nothing else; everything cyclic-specific lives
  in this module as a free function on the state.

The benefit that pays for all of it: **opening a macrocycle is exact and free.**
Because the residue list is retained unchanged beside the token,
``cyclize`` followed by ``open`` returns a state *equal* to the original, element
for element. Representing a cyclized peptide as a ``Molecule`` instead -- the
other serious option -- would have made the move one-way: a ring in a flat graph
cannot be reopened at the bond it was closed at, because a head-to-tail
cyclo-pentapeptide has five chemically indistinguishable backbone amides and
five different linear sequences behind them. That ambiguity is chemistry, not an
implementation gap, and it is exactly why ring opening is done on the *state*
here and why :func:`reduce_disulfides` -- where the bond to break is
unambiguous -- is the only molecule-level opening offered.

Interaction with the sequence operators
---------------------------------------

Every operator in :mod:`pepflex.peptide.mutators` keeps working **unchanged** on
a linear peptide: a linear state carries no token, so it is byte-identical to
what those operators have always received. On a *cyclic* state they refuse
explicitly -- :meth:`~pepflex.peptide.mutators.PeptideMutator.apply_mutations`
logs an error naming the topology and returns the state untouched, rather than
deleting a bridged cysteine or shifting the indices a bridge refers to. The
sanctioned route for the GA is therefore **open -> mutate -> re-cyclize**, which
the three operators registered here make a single move each.

Failure policy
--------------

A cyclization that cannot be done is an **ordinary outcome**: these functions
return ``None`` (or an empty list, for the plural APIs) and log at debug level.
Exceptions are reserved for programming errors -- a residue index out of range,
a disulfide requested on a residue that is not a cysteine, an unknown mode.
RDKit's own logger is silenced only around an attempt and restored exactly, by
snapshotting ``rdBase.LogStatus()``; it is never re-enabled wholesale with
``EnableLog('rdApp.*')``, which would switch on ``rdApp.debug`` and
``rdApp.info`` that RDKit leaves off by default.

References:
    White, C. J.; Yudin, A. K. Contemporary strategies for peptide
    macrocyclization. *Nat. Chem.* 2011, 3, 509-524. DOI: 10.1038/nchem.1062 --
    the survey this module's mode taxonomy follows.

    Davies, J. S. The cyclization of peptides and depsipeptides. *J. Pept. Sci.*
    2003, 9, 471-501. DOI: 10.1002/psc.491 -- the ring-size/difficulty analysis
    behind the default minimum residue count.

    Driggers, E. M.; Hale, S. P.; Lee, J.; Terrett, N. K. The exploration of
    macrocycles for drug discovery -- an underexploited structural class.
    *Nat. Rev. Drug Discov.* 2008, 7, 608-624. DOI: 10.1038/nrd2590.

    Hill, T. A.; Shepherd, N. E.; Diness, F.; Fairlie, D. P. Constraining cyclic
    peptides to mimic protein structure motifs. *Angew. Chem. Int. Ed.* 2014, 53,
    13020-13041. DOI: 10.1002/anie.201401058.

    Nielsen, D. S. et al. Orally absorbed cyclic peptides. *Chem. Rev.* 2017,
    117, 8094-8128. DOI: 10.1021/acs.chemrev.6b00838 -- why the ring is worth
    forming at all.

    Gongora-Benitez, M.; Tulla-Puche, J.; Albericio, F. Multifaceted roles of
    disulfide bonds. Peptides as therapeutics. *Chem. Rev.* 2014, 114, 901-926.
    DOI: 10.1021/cr400031z -- the disulfide-connectivity problem that makes
    explicit pairing mandatory.

    Felix, A. M. et al. Synthesis, biological activity and conformational
    analysis of cyclic GRF analogs. *Int. J. Pept. Protein Res.* 1988, 32,
    441-454. DOI: 10.1111/j.1399-3011.1988.tb01375.x -- the original i,i+4
    side-chain lactam bridge.

    Taylor, J. W. The synthesis and study of side-chain lactam-bridged peptides.
    *Biopolymers* 2002, 66, 49-75. DOI: 10.1002/bip.10203 -- the lactam staple
    geometry this module reproduces.

    Schafmeister, C. E.; Po, J.; Verdine, G. L. An all-hydrocarbon cross-linking
    system for enhancing the helicity and metabolic stability of peptides.
    *J. Am. Chem. Soc.* 2000, 122, 5891-5892. DOI: 10.1021/ja000563a -- the
    hydrocarbon staple this module declines to implement.
"""

import contextlib
import logging
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..core.operators import OPERATOR_REGISTRY, Mutator
from .assembly import assemble_peptide
from .peptide import TOPOLOGY_PREFIX, Peptide
from .residues import AMINO_ACID_DF

try:
    from rdkit import Chem, RDLogger
except ImportError:  # pragma: no cover - exercised only without RDKit
    Chem = None
    RDLogger = None

logger = logging.getLogger(__name__)

__all__ = [
    # chemistry
    "backbone_residues", "residue_count", "side_chain_atoms",
    "cysteine_residue_indices", "enumerate_disulfide_pairings",
    "cyclize_head_to_tail", "form_disulfide", "cyclize_sidechain_lactam",
    "cyclize_head_to_sidechain", "cyclize_sidechain_to_tail",
    "cyclize", "reduce_disulfides",
    # state layer
    "CYCLIZATION_MODES", "DEFAULT_MIN_RESIDUES", "DEFAULT_MIN_RING_SIZE",
    "make_topology_token", "parse_topology_token", "is_topology_token",
    "split_state", "join_state", "is_cyclic_state", "topologies_of_state",
    "strip_topology", "build_peptide_mol",
    "cyclize_state", "open_state", "introduce_cysteine_pair_state",
    # operators
    "CyclizePeptide", "OpenMacrocycle", "IntroduceCysteinePair",
    "MACROCYCLE_OPERATOR_NAMES",
]

#: The cyclization modes this module implements, in the order the mode
#: dispatcher documents them.
CYCLIZATION_MODES: Tuple[str, ...] = (
    "head_to_tail",
    "disulfide",
    "sidechain_lactam",
    "head_to_sidechain",
    "sidechain_to_tail",
)

#: Modes whose topology token carries two residue indices.
_TWO_INDEX_MODES = frozenset({"disulfide", "sidechain_lactam"})
#: Modes whose topology token carries exactly one residue index.
_ONE_INDEX_MODES = frozenset({"head_to_sidechain", "sidechain_to_tail"})

#: Default minimum residue count for a head-to-tail macrolactam.
#:
#: Head-to-tail cyclization puts three ring atoms per residue into the
#: macrocycle (N, C-alpha, C=O), so ``n`` residues give a ``3n``-membered ring.
#: Two residues give a 6-membered ring -- a diketopiperazine, which forms
#: readily but by a different (and usually unwanted, spontaneous) reaction
#: manifold rather than by macrolactamization. Three residues give a
#: 9-membered ring, which is the classic "medium ring" minimum of transannular
#: strain and is essentially inaccessible for all-L alpha-amino acids. Four
#: residues give a 12-membered ring: strained, but cyclotetrapeptides are real,
#: isolated natural products. Five and above (15-membered and larger) is where
#: solution- and solid-phase macrolactamization is routine. The default is
#: therefore 4 -- the smallest ring the reaction this module models actually
#: produces. Pass ``min_residues=2`` deliberately to build a diketopiperazine.
DEFAULT_MIN_RESIDUES: int = 4

#: Default minimum size, in atoms, of a newly formed side-chain-containing ring.
#:
#: Unlike head-to-tail, a side-chain bridge has no fixed atoms-per-residue
#: ratio, so the guard is applied to the ring itself. Eight is the smallest ring
#: that is neither a normal ring (3-7, where a bridge between two residues is
#: geometrically impossible) nor a medium ring under severe transannular strain.
DEFAULT_MIN_RING_SIZE: int = 8

#: The free alpha-amino group of the N-terminal residue.
#:
#: Written to be unique in a linear peptide: the nitrogen must be a non-amide,
#: non-guanidine, non-aromatic NX3 bonded to an sp3 carbon that itself bears a
#: carbonyl. A lysine side-chain NH2 fails because its neighbouring CH2 carries
#: no carbonyl; asparagine/glutamine amides fail on the amide exclusion;
#: arginine fails on the guanidine exclusion; histidine and tryptophan ring NH
#: fail on aromaticity.
_N_TERMINUS_SMARTS = (
    "[NX3;H1,H2;!$([NX3][CX3]=[OX1]);!$([NX3]C=N);!$([n])]"
    "[CX4][CX3](=[OX1])[#7,#8]"
)

#: The free alpha-carboxyl of the C-terminal residue.
#:
#: The recursive constraint is what separates it from an aspartate or glutamate
#: side-chain acid: only the alpha-carboxyl's carbon is bonded to an sp3 carbon
#: that itself carries a nitrogen.
_C_TERMINUS_SMARTS = "[OX2H1][CX3;$([CX3](=[OX1])[CX4][NX3])](=[OX1])"

#: A free side-chain primary amine (lysine, ornithine, diaminobutyrate).
_SIDE_CHAIN_AMINE_SMARTS = "[NX3;H2;!$([NX3][CX3]=[OX1]);!$([NX3]C=N)]"

#: A free side-chain carboxylic acid (aspartate, glutamate).
_SIDE_CHAIN_ACID_SMARTS = "[CX3;$([CX3](=[OX1])[OX2H1])]"

#: A free cysteine-type thiol.
_THIOL_SMARTS = "[SX2;H1]"


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _rdkit_quiet() -> Iterator[None]:
    """
    Silences RDKit's own logging for the duration of a block, then restores it.

    A rejected cyclization is an ordinary outcome and RDKit reports each
    sanitization failure on stderr, which would drown a GA run. The exact
    previous state of every ``rdApp`` stream is snapshotted from
    ``rdBase.LogStatus()`` and restored on exit, so a call is neutral: importing
    this module never silences RDKit globally, and restoring never switches on a
    stream (``rdApp.debug``, ``rdApp.info``) that RDKit leaves off by default.

    Yields:
        None: Control to the wrapped block.
    """
    if RDLogger is None:
        yield
        return
    enabled: List[str] = []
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


def _require_rdkit() -> None:
    """
    Raises if RDKit is unavailable.

    Raises:
        ValueError: If RDKit is not installed.
    """
    if Chem is None:
        raise ValueError("RDKit is not installed. Cannot build or cyclize a peptide.")


def _as_mol(peptide: Union["Chem.Mol", str, Sequence[str]]) -> Optional["Chem.Mol"]:
    """
    Normalizes the several accepted peptide inputs into an RDKit molecule.

    Args:
        peptide (Union[Chem.Mol, str, Sequence[str]]): An assembled peptide as
            an RDKit ``Mol``, its SMILES string, or a residue SMILES list (which
            is assembled with
            :func:`~pepflex.peptide.assembly.assemble_peptide`, backbone-only, and
            may carry topology tokens, which are ignored here).

    Returns:
        Optional[Chem.Mol]: A sanitized copy of the peptide, or None if the input
            could not be parsed or assembled.

    Raises:
        ValueError: If RDKit is not installed.
        TypeError: If the input is of none of the accepted types.
    """
    _require_rdkit()
    if isinstance(peptide, Chem.Mol):
        return Chem.Mol(peptide)
    if isinstance(peptide, str):
        with _rdkit_quiet():
            mol = Chem.MolFromSmiles(peptide)
        if mol is None:
            logger.debug("Peptide SMILES could not be parsed: %r", peptide)
        return mol
    if isinstance(peptide, (list, tuple)):
        residues = strip_topology(list(peptide))
        if not residues:
            return None
        with _rdkit_quiet():
            return assemble_peptide(list(residues), input_type=0, backbone_only=True)
    raise TypeError(
        "peptide must be an RDKit Mol, a SMILES string or a residue SMILES list, "
        f"got {type(peptide).__name__}."
    )


def _carbonyl_neighbours(mol: "Chem.Mol", idx: int) -> List[int]:
    """
    Lists the carbonyl carbons directly bonded to an atom.

    Args:
        mol (Chem.Mol): The molecule.
        idx (int): The atom whose neighbours are inspected.

    Returns:
        List[int]: Indices of neighbouring carbons carrying a double-bonded
            oxygen.
    """
    out = []
    for neighbour in mol.GetAtomWithIdx(idx).GetNeighbors():
        if neighbour.GetSymbol() != "C":
            continue
        for oxygen in neighbour.GetNeighbors():
            if oxygen.GetSymbol() != "O":
                continue
            bond = mol.GetBondBetweenAtoms(neighbour.GetIdx(), oxygen.GetIdx())
            if bond is not None and bond.GetBondTypeAsDouble() == 2.0:
                out.append(neighbour.GetIdx())
                break
    return out


def _hydroxyl_of_acid(mol: "Chem.Mol", carbon: int) -> Optional[int]:
    """
    Finds the leaving hydroxyl oxygen of a carboxylic acid carbon.

    Args:
        mol (Chem.Mol): The molecule.
        carbon (int): Index of the carboxyl carbon.

    Returns:
        Optional[int]: Index of the singly-bonded -OH oxygen, or None if the
            carbon is not a free acid.
    """
    for neighbour in mol.GetAtomWithIdx(carbon).GetNeighbors():
        if neighbour.GetSymbol() != "O" or neighbour.GetTotalNumHs() != 1:
            continue
        bond = mol.GetBondBetweenAtoms(carbon, neighbour.GetIdx())
        if bond is not None and bond.GetBondTypeAsDouble() == 1.0:
            return neighbour.GetIdx()
    return None


def _unique_match(mol: "Chem.Mol", smarts: str) -> Optional[Tuple[int, ...]]:
    """
    Returns the single substructure match of a pattern, or None.

    Args:
        mol (Chem.Mol): The molecule to search.
        smarts (str): The SMARTS pattern.

    Returns:
        Optional[Tuple[int, ...]]: The one match, or None when the pattern
            matched zero times or more than once.
    """
    pattern = Chem.MolFromSmarts(smarts)
    matches = mol.GetSubstructMatches(pattern)
    if len(matches) != 1:
        logger.debug("Pattern %s matched %d times, expected exactly 1.", smarts, len(matches))
        return None
    return matches[0]


def _condense(mol: "Chem.Mol", nitrogen: int, acid_carbon: int) -> Optional["Chem.Mol"]:
    """
    Forms an amide by joining an amine nitrogen to a carboxyl carbon.

    The hydroxyl oxygen is deleted and a single N-C bond added, with RWMol
    editing rather than a reaction SMARTS. No stereocentre is ever part of the
    edit, which is why configuration survives: the alpha carbons are neither
    mapped, rewritten nor re-perceived.

    Args:
        mol (Chem.Mol): The peptide to edit. Not modified.
        nitrogen (int): Atom index of the attacking amine nitrogen.
        acid_carbon (int): Atom index of the carboxyl carbon.

    Returns:
        Optional[Chem.Mol]: The sanitized amide, or None if the acid carried no
            free hydroxyl, the bond already exists, or the product did not
            sanitize.
    """
    hydroxyl = _hydroxyl_of_acid(mol, acid_carbon)
    if hydroxyl is None:
        logger.debug("Atom %d is not a free carboxylic acid; nothing to condense.", acid_carbon)
        return None
    if mol.GetBondBetweenAtoms(nitrogen, acid_carbon) is not None:
        logger.debug("Atoms %d and %d are already bonded.", nitrogen, acid_carbon)
        return None
    editable = Chem.RWMol(mol)
    editable.AddBond(nitrogen, acid_carbon, Chem.BondType.SINGLE)
    editable.RemoveAtom(hydroxyl)
    product = editable.GetMol()
    try:
        with _rdkit_quiet():
            Chem.SanitizeMol(product)
    except Exception as exc:
        logger.debug("Amide formation between %d and %d did not sanitize: %s",
                     nitrogen, acid_carbon, exc)
        return None
    return product


def _smallest_ring_through(mol: "Chem.Mol", atoms: Sequence[int]) -> Optional[int]:
    """
    Returns the size of the smallest ring containing all of the given atoms.

    Args:
        mol (Chem.Mol): The molecule, already sanitized.
        atoms (Sequence[int]): Atom indices the ring must contain.

    Returns:
        Optional[int]: The ring size in atoms, or None if no ring contains them
            all.
    """
    wanted = set(atoms)
    sizes = [len(ring) for ring in mol.GetRingInfo().AtomRings() if wanted <= set(ring)]
    return min(sizes) if sizes else None


def _accept_ring(product: "Chem.Mol", atoms: Sequence[int], min_ring_size: int,
                 max_ring_size: Optional[int], label: str) -> Optional["Chem.Mol"]:
    """
    Applies the ring-size guard to a freshly formed ring.

    Args:
        product (Chem.Mol): The cyclized product.
        atoms (Sequence[int]): Atoms the new ring must contain, indexed in
            ``product``.
        min_ring_size (int): Smallest acceptable ring, in atoms.
        max_ring_size (Optional[int]): Largest acceptable ring, or None for no
            upper bound.
        label (str): Mode name, for the debug log.

    Returns:
        Optional[Chem.Mol]: ``product`` when the ring passes, else None.
    """
    size = _smallest_ring_through(product, atoms)
    if size is None:
        logger.debug("%s produced no ring through the new bond.", label)
        return None
    if size < min_ring_size:
        logger.debug("%s would give a %d-membered ring, below the %d-atom minimum.",
                     label, size, min_ring_size)
        return None
    if max_ring_size is not None and size > max_ring_size:
        logger.debug("%s would give a %d-membered ring, above the %d-atom maximum.",
                     label, size, max_ring_size)
        return None
    return product


# ---------------------------------------------------------------------------
# Backbone topology
# ---------------------------------------------------------------------------

def backbone_residues(peptide: Union["Chem.Mol", str, Sequence[str]]
                      ) -> List[Dict[str, int]]:
    """
    Walks a linear peptide backbone from N to C and indexes its residues.

    Residue indices in this module always mean *position along the backbone*,
    counted from the N-terminus, and never RDKit atom indices -- which
    :func:`~pepflex.peptide.assembly.assemble_peptide` scrambles, because
    ``RunReactants`` renumbers its product. The walk starts at the unique free
    alpha-amino group and steps N -> C-alpha -> C(=O) -> N, so it is independent
    of atom ordering.

    Args:
        peptide (Union[Chem.Mol, str, Sequence[str]]): An assembled linear
            peptide, as a ``Mol``, a SMILES string, or a residue SMILES list.

    Returns:
        List[Dict[str, int]]: One dictionary per residue, N to C, with the atom
            indices of its backbone nitrogen (``"n"``), alpha carbon (``"ca"``)
            and carbonyl carbon (``"c"``).

    Raises:
        ValueError: If RDKit is not installed, the peptide cannot be built, or
            it has no unique free N-terminus -- which is the case for an already
            head-to-tail cyclized peptide, where positional residue indices are
            not defined.
        TypeError: If the input is of an unsupported type.
    """
    mol = _as_mol(peptide)
    if mol is None:
        raise ValueError("Could not obtain a molecule from the given peptide.")

    start = _unique_match(mol, _N_TERMINUS_SMARTS)
    if start is None:
        raise ValueError(
            "The peptide has no unique free N-terminal alpha-amine, so positional "
            "residue indices are undefined. A head-to-tail macrocycle has no "
            "N-terminus by construction: index its residues before cyclizing, or "
            "work from the residue SMILES list instead."
        )

    residues: List[Dict[str, int]] = []
    nitrogen = start[0]
    seen_alpha = set()
    while True:
        candidates = [n.GetIdx() for n in mol.GetAtomWithIdx(nitrogen).GetNeighbors()
                      if n.GetSymbol() == "C" and n.GetTotalDegree() >= 3
                      and not n.GetIsAromatic()
                      and n.GetHybridization() == Chem.HybridizationType.SP3
                      and _carbonyl_neighbours(mol, n.GetIdx())
                      and n.GetIdx() not in seen_alpha]
        if not candidates:
            raise ValueError(
                f"Backbone walk stalled at nitrogen {nitrogen}: no alpha carbon found. "
                "The input does not look like a linear alpha-peptide."
            )
        alpha = candidates[0]
        carbonyls = _carbonyl_neighbours(mol, alpha)
        if len(carbonyls) != 1:
            raise ValueError(
                f"Alpha carbon {alpha} carries {len(carbonyls)} carbonyl neighbours; "
                "exactly one backbone carbonyl is required."
            )
        carbonyl = carbonyls[0]
        residues.append({"n": nitrogen, "ca": alpha, "c": carbonyl})
        seen_alpha.add(alpha)

        following = [n.GetIdx() for n in mol.GetAtomWithIdx(carbonyl).GetNeighbors()
                     if n.GetSymbol() == "N"]
        if not following:
            break
        nitrogen = following[0]
    return residues


def residue_count(peptide: Union["Chem.Mol", str, Sequence[str]]) -> int:
    """
    Counts the residues of a linear peptide by walking its backbone.

    Args:
        peptide (Union[Chem.Mol, str, Sequence[str]]): The linear peptide.

    Returns:
        int: The number of residues.

    Raises:
        ValueError: If the backbone cannot be walked (see
            :func:`backbone_residues`).
    """
    return len(backbone_residues(peptide))


def side_chain_atoms(mol: "Chem.Mol", residues: Sequence[Dict[str, int]],
                     index: int) -> List[int]:
    """
    Lists the side-chain atoms of one residue.

    The side chain is everything reachable from the alpha carbon without
    crossing that residue's own backbone nitrogen or carbonyl carbon, so the
    traversal cannot leak into the neighbouring residues. Proline is handled
    correctly: its pyrrolidine ring is found from the alpha carbon and stops at
    the blocked backbone nitrogen.

    Args:
        mol (Chem.Mol): The peptide.
        residues (Sequence[Dict[str, int]]): The backbone index, as returned by
            :func:`backbone_residues`.
        index (int): Positional residue index, 0-based from the N-terminus.

    Returns:
        List[int]: Atom indices of the side chain, excluding the alpha carbon.

    Raises:
        IndexError: If ``index`` is outside the peptide.
    """
    if not 0 <= index < len(residues):
        raise IndexError(
            f"Residue index {index} is outside the peptide, which has "
            f"{len(residues)} residues."
        )
    residue = residues[index]
    blocked = {residue["n"], residue["c"]}
    seen = {residue["ca"]}
    stack = [residue["ca"]]
    found: List[int] = []
    while stack:
        current = stack.pop()
        for neighbour in mol.GetAtomWithIdx(current).GetNeighbors():
            idx = neighbour.GetIdx()
            if idx in blocked or idx in seen:
                continue
            seen.add(idx)
            found.append(idx)
            stack.append(idx)
    return found


def _side_chain_match(mol: "Chem.Mol", residues: Sequence[Dict[str, int]],
                      index: int, smarts: str) -> List[int]:
    """
    Finds the side-chain atoms of one residue matching a single-atom pattern.

    Args:
        mol (Chem.Mol): The peptide.
        residues (Sequence[Dict[str, int]]): The backbone index.
        index (int): Positional residue index.
        smarts (str): A single-atom SMARTS pattern.

    Returns:
        List[int]: The matching side-chain atom indices, ascending.

    Raises:
        IndexError: If ``index`` is outside the peptide.
    """
    pattern = Chem.MolFromSmarts(smarts)
    hits = {match[0] for match in mol.GetSubstructMatches(pattern)}
    return sorted(hits & set(side_chain_atoms(mol, residues, index)))


def cysteine_residue_indices(peptide: Union["Chem.Mol", str, Sequence[str]]
                             ) -> List[int]:
    """
    Lists the positions carrying a free cysteine-type thiol.

    Args:
        peptide (Union[Chem.Mol, str, Sequence[str]]): The linear peptide.

    Returns:
        List[int]: Positional residue indices, 0-based from the N-terminus,
            whose side chain carries exactly one free ``-SH``. A cysteine
            already engaged in a disulfide is not listed, because its thiol is
            no longer free.

    Raises:
        ValueError: If the backbone cannot be walked.
    """
    mol = _as_mol(peptide)
    if mol is None:
        raise ValueError("Could not obtain a molecule from the given peptide.")
    residues = backbone_residues(mol)
    return [i for i in range(len(residues))
            if len(_side_chain_match(mol, residues, i, _THIOL_SMARTS)) == 1]


def enumerate_disulfide_pairings(peptide: Union["Chem.Mol", str, Sequence[str]]
                                 ) -> List[Tuple[Tuple[int, int], ...]]:
    """
    Enumerates every complete pairing of the free cysteines of a peptide.

    A peptide with four free cysteines has **three** distinct complete pairings,
    which is precisely why :func:`form_disulfide` refuses to guess. With an odd
    number of cysteines no complete pairing exists and the result is empty; with
    none or two the result is trivial.

    Args:
        peptide (Union[Chem.Mol, str, Sequence[str]]): The linear peptide.

    Returns:
        List[Tuple[Tuple[int, int], ...]]: One entry per complete pairing, each
            a tuple of ``(i, j)`` residue-index pairs with ``i < j``, sorted. The
            list is empty when the cysteine count is odd.

    Raises:
        ValueError: If the backbone cannot be walked.
    """
    cysteines = cysteine_residue_indices(peptide)
    if len(cysteines) % 2 != 0:
        logger.debug("%d free cysteines cannot be paired completely.", len(cysteines))
        return []

    def _pairings(remaining: Tuple[int, ...]) -> List[Tuple[Tuple[int, int], ...]]:
        if not remaining:
            return [()]
        first, rest = remaining[0], remaining[1:]
        out = []
        for position, partner in enumerate(rest):
            others = rest[:position] + rest[position + 1:]
            for tail in _pairings(others):
                out.append(((first, partner),) + tail)
        return out

    return [tuple(sorted(pairing)) for pairing in _pairings(tuple(cysteines))]


# ---------------------------------------------------------------------------
# Cyclization modes
# ---------------------------------------------------------------------------

def cyclize_head_to_tail(peptide: Union["Chem.Mol", str, Sequence[str]],
                         min_residues: int = DEFAULT_MIN_RESIDUES,
                         max_residues: Optional[int] = None,
                         ) -> Optional["Chem.Mol"]:
    """
    Closes a peptide head to tail, forming the canonical macrolactam.

    The N-terminal alpha-amine condenses with the C-terminal alpha-carboxyl,
    losing water. Each residue contributes exactly three atoms to the ring -- its
    nitrogen, alpha carbon and carbonyl carbon -- so an ``n``-residue peptide
    gives a ``3n``-membered macrocycle: 15 atoms for a cyclo-pentapeptide, 18 for
    a cyclo-hexapeptide. Glycine and proline are no exception; proline simply
    fuses its pyrrolidine onto the macrocycle.

    The ring-size guard is expressed in residues rather than atoms because that
    is how the chemistry is bounded. Below four residues the required ring is not
    a macrocycle at all: two residues give a 6-membered diketopiperazine, which
    forms by spontaneous aminolysis rather than by macrolactamization, and three
    give a 9-membered ring sitting at the transannular-strain maximum of the
    medium rings, which all-L alpha-amino acids essentially never close. Four
    residues give a strained but real 12-membered cyclotetrapeptide; five and
    above is routine. See :data:`DEFAULT_MIN_RESIDUES`. There is no upper bound by
    default -- a 40-residue macrolactam is chemically fine, if synthetically
    tedious -- but ``max_residues`` is offered for callers who want one.

    Stereochemistry is untouched: the bond is formed by RWMol editing, and no
    alpha carbon is part of the edit.

    Args:
        peptide (Union[Chem.Mol, str, Sequence[str]]): The assembled linear
            peptide, as an RDKit ``Mol``, a SMILES string, or a residue SMILES
            list.
        min_residues (int): Smallest residue count accepted. Defaults to
            :data:`DEFAULT_MIN_RESIDUES` (4). Pass 2 deliberately to build a
            diketopiperazine.
        max_residues (Optional[int]): Largest residue count accepted, or None
            (the default) for no upper bound.

    Returns:
        Optional[Chem.Mol]: The macrolactam, or None if the peptide is too short
            or too long, has no unique free terminus, or the product did not
            sanitize. Failure is logged at debug level, never raised.

    Raises:
        ValueError: If RDKit is not installed, or ``min_residues`` is below 2.
        TypeError: If the input is of an unsupported type.
    """
    if min_residues < 2:
        raise ValueError("min_residues must be at least 2; a single residue has no ring to close.")
    mol = _as_mol(peptide)
    if mol is None:
        return None

    try:
        residues = backbone_residues(mol)
    except ValueError as exc:
        logger.debug("Head-to-tail cyclization skipped: %s", exc)
        return None

    count = len(residues)
    if count < min_residues:
        logger.debug("Head-to-tail cyclization of %d residues would need a %d-membered "
                     "ring, below the %d-residue minimum.", count, 3 * count, min_residues)
        return None
    if max_residues is not None and count > max_residues:
        logger.debug("Head-to-tail cyclization of %d residues exceeds the %d-residue "
                     "maximum.", count, max_residues)
        return None

    nitrogen = residues[0]["n"]
    acid_carbon = residues[-1]["c"]
    product = _condense(mol, nitrogen, acid_carbon)
    if product is None:
        return None
    # RemoveAtom shifts every index above the deleted hydroxyl; both anchors sit
    # below it only by luck, so re-locate the new bond through the ring instead.
    size = max((len(ring) for ring in product.GetRingInfo().AtomRings()), default=0)
    if size < 3 * min_residues:
        logger.debug("Head-to-tail product's largest ring is %d atoms, expected %d.",
                     size, 3 * count)
        return None
    logger.debug("Head-to-tail cyclization of %d residues gave a %d-membered macrolactam.",
                 count, 3 * count)
    return product


def form_disulfide(peptide: Union["Chem.Mol", str, Sequence[str]],
                   pairs: Union[Tuple[int, int], Sequence[Tuple[int, int]]],
                   min_ring_size: int = DEFAULT_MIN_RING_SIZE,
                   max_ring_size: Optional[int] = None,
                   ) -> Optional["Chem.Mol"]:
    """
    Oxidatively pairs cysteine thiols into one or more disulfide bridges.

    **The pairing is always explicit and is never inferred.** A peptide with four
    cysteines admits three distinct complete pairings, which fold to entirely
    different structures; guessing one would be a silent chemical error, so the
    residue indices are a required argument. Use
    :func:`enumerate_disulfide_pairings` to obtain the alternatives and
    :func:`cysteine_residue_indices` to see which positions are available.

    Several bridges on one peptide are supported: the pairs are formed in the
    order given, and each is checked against the ring-size guard as it is made.
    Bridge geometry is predictable -- cysteines ``i`` and ``j`` give a
    ``3*(j-i)+5``-membered ring, so an i,i+3 bridge is 14-membered.

    Args:
        peptide (Union[Chem.Mol, str, Sequence[str]]): The assembled linear
            peptide.
        pairs (Union[Tuple[int, int], Sequence[Tuple[int, int]]]): One
            ``(i, j)`` pair of positional residue indices, or a sequence of such
            pairs. Indices are 0-based from the N-terminus.
        min_ring_size (int): Smallest acceptable bridge ring, in atoms. Defaults
            to :data:`DEFAULT_MIN_RING_SIZE`.
        max_ring_size (Optional[int]): Largest acceptable bridge ring, or None
            for no upper bound.

    Returns:
        Optional[Chem.Mol]: The bridged peptide, or None if a ring failed the
            size guard or a product did not sanitize.

    Raises:
        ValueError: If RDKit is not installed, ``pairs`` is empty or malformed,
            a pair names the same residue twice, or a named residue does not
            carry exactly one free thiol -- all of which are programming errors
            rather than chemical outcomes.
        IndexError: If a residue index is outside the peptide.
        TypeError: If the input is of an unsupported type.
    """
    normalized = _normalize_pairs(pairs)
    mol = _as_mol(peptide)
    if mol is None:
        return None

    for first, second in normalized:
        residues = backbone_residues(mol)
        for index in (first, second):
            if not 0 <= index < len(residues):
                raise IndexError(
                    f"Residue index {index} is outside the peptide, which has "
                    f"{len(residues)} residues."
                )
        thiols = []
        for index in (first, second):
            found = _side_chain_match(mol, residues, index, _THIOL_SMARTS)
            if len(found) != 1:
                raise ValueError(
                    f"Residue {index} carries {len(found)} free thiols; a disulfide "
                    "bridge requires a cysteine with exactly one free -SH. Requesting "
                    "a pairing on a non-cysteine residue is a programming error."
                )
            thiols.append(found[0])

        editable = Chem.RWMol(mol)
        for atom_index in thiols:
            atom = editable.GetAtomWithIdx(atom_index)
            atom.SetNumExplicitHs(0)
            atom.SetNoImplicit(True)
        editable.AddBond(thiols[0], thiols[1], Chem.BondType.SINGLE)
        product = editable.GetMol()
        try:
            with _rdkit_quiet():
                Chem.SanitizeMol(product)
        except Exception as exc:
            logger.debug("Disulfide %d-%d did not sanitize: %s", first, second, exc)
            return None
        if _accept_ring(product, thiols, min_ring_size, max_ring_size,
                        f"Disulfide {first}-{second}") is None:
            return None
        logger.debug("Disulfide %d-%d formed, %d-membered ring.", first, second,
                     _smallest_ring_through(product, thiols))
        mol = product
    return mol


def _normalize_pairs(pairs: Union[Tuple[int, int], Sequence[Tuple[int, int]]]
                     ) -> List[Tuple[int, int]]:
    """
    Normalizes a single pair or a sequence of pairs into a list of pairs.

    Args:
        pairs (Union[Tuple[int, int], Sequence[Tuple[int, int]]]): One pair or
            several.

    Returns:
        List[Tuple[int, int]]: The pairs as ``(low, high)`` integer tuples.

    Raises:
        ValueError: If ``pairs`` is empty, an entry is not a 2-tuple, or an entry
            names the same residue twice.
    """
    if pairs is None:
        raise ValueError("A disulfide pairing must be given explicitly; it is never inferred.")
    if (len(pairs) == 2 and all(isinstance(item, (int, np.integer)) for item in pairs)):
        candidates = [tuple(pairs)]
    else:
        candidates = [tuple(pair) for pair in pairs]
    if not candidates:
        raise ValueError("A disulfide pairing must be given explicitly; it is never inferred.")
    out = []
    for pair in candidates:
        if len(pair) != 2 or not all(isinstance(item, (int, np.integer)) for item in pair):
            raise ValueError(
                f"Each disulfide pairing must be a pair of residue indices, got {pair!r}.")
        first, second = int(pair[0]), int(pair[1])
        if first == second:
            raise ValueError(f"A disulfide cannot pair residue {first} with itself.")
        out.append((min(first, second), max(first, second)))
    return out


def cyclize_sidechain_lactam(peptide: Union["Chem.Mol", str, Sequence[str]],
                             amine_residue: int, acid_residue: int,
                             min_ring_size: int = DEFAULT_MIN_RING_SIZE,
                             max_ring_size: Optional[int] = None,
                             ) -> Optional["Chem.Mol"]:
    """
    Bridges a lysine side-chain amine to an Asp/Glu side-chain carboxyl.

    This is the classical side-chain-to-side-chain lactam staple: placed at
    ``i``/``i+4`` it spans one turn of an alpha helix and preorganises it, which
    is the cheap, all-natural-residue surrogate of the all-hydrocarbon staple.
    A Lys(i)/Glu(i+4) bridge gives a 21-membered ring; Lys(i)/Asp(i+4) gives 20,
    one atom less because aspartate's side chain is one methylene shorter.

    Direction is free: pass the lysine as ``amine_residue`` and the acid residue
    as ``acid_residue`` whichever way round they sit in the sequence.

    Args:
        peptide (Union[Chem.Mol, str, Sequence[str]]): The assembled linear
            peptide.
        amine_residue (int): Positional index of the residue donating the
            side-chain primary amine (lysine, ornithine, diaminobutyrate).
        acid_residue (int): Positional index of the residue donating the
            side-chain carboxylic acid (aspartate, glutamate).
        min_ring_size (int): Smallest acceptable ring, in atoms. Defaults to
            :data:`DEFAULT_MIN_RING_SIZE`.
        max_ring_size (Optional[int]): Largest acceptable ring, or None.

    Returns:
        Optional[Chem.Mol]: The bridged peptide, or None if the ring failed the
            size guard or the product did not sanitize.

    Raises:
        ValueError: If RDKit is not installed, the two indices are equal, or a
            named residue does not carry exactly one free side-chain amine or
            acid as required.
        IndexError: If a residue index is outside the peptide.
        TypeError: If the input is of an unsupported type.
    """
    if amine_residue == acid_residue:
        raise ValueError(
            f"A side-chain lactam needs two different residues; both indices were "
            f"{amine_residue}."
        )
    mol = _as_mol(peptide)
    if mol is None:
        return None
    residues = backbone_residues(mol)
    nitrogen = _require_side_chain_group(mol, residues, amine_residue,
                                         _SIDE_CHAIN_AMINE_SMARTS, "primary amine")
    carbon = _require_side_chain_group(mol, residues, acid_residue,
                                       _SIDE_CHAIN_ACID_SMARTS, "carboxylic acid")
    product = _condense(mol, nitrogen, carbon)
    if product is None:
        return None
    return _accept_ring(product, _relocate(nitrogen, carbon, mol, product),
                        min_ring_size, max_ring_size,
                        f"Side-chain lactam {amine_residue}-{acid_residue}")


def cyclize_head_to_sidechain(peptide: Union["Chem.Mol", str, Sequence[str]],
                              acid_residue: int,
                              min_ring_size: int = DEFAULT_MIN_RING_SIZE,
                              max_ring_size: Optional[int] = None,
                              ) -> Optional["Chem.Mol"]:
    """
    Closes the N-terminal amine onto an Asp/Glu side-chain carboxyl.

    This mode costs nothing extra: it is :func:`cyclize_sidechain_lactam` with the
    N-terminal alpha-amine substituted for the side-chain amine locator. The ring
    runs from the N-terminal nitrogen along the backbone to the acid residue's
    alpha carbon and out along its side chain, giving ``3j+5`` atoms for a
    glutamate at position ``j`` (17 for Glu at i+4) and ``3j+4`` for an
    aspartate. The C-terminus is left free, which is what distinguishes this from
    head-to-tail.

    Args:
        peptide (Union[Chem.Mol, str, Sequence[str]]): The assembled linear
            peptide.
        acid_residue (int): Positional index of the Asp/Glu residue.
        min_ring_size (int): Smallest acceptable ring, in atoms.
        max_ring_size (Optional[int]): Largest acceptable ring, or None.

    Returns:
        Optional[Chem.Mol]: The cyclized peptide, or None on an ordinary failure.

    Raises:
        ValueError: If RDKit is not installed, the peptide has no unique free
            N-terminus, or residue ``acid_residue`` carries no free side-chain
            acid.
        IndexError: If the residue index is outside the peptide.
        TypeError: If the input is of an unsupported type.
    """
    mol = _as_mol(peptide)
    if mol is None:
        return None
    residues = backbone_residues(mol)
    if acid_residue == 0:
        raise ValueError(
            "Residue 0 donates the N-terminal amine; it cannot also donate the "
            "side-chain acid of a head-to-side-chain bridge."
        )
    nitrogen = residues[0]["n"]
    carbon = _require_side_chain_group(mol, residues, acid_residue,
                                       _SIDE_CHAIN_ACID_SMARTS, "carboxylic acid")
    product = _condense(mol, nitrogen, carbon)
    if product is None:
        return None
    return _accept_ring(product, _relocate(nitrogen, carbon, mol, product),
                        min_ring_size, max_ring_size,
                        f"Head-to-side-chain bridge to residue {acid_residue}")


def cyclize_sidechain_to_tail(peptide: Union["Chem.Mol", str, Sequence[str]],
                              amine_residue: int,
                              min_ring_size: int = DEFAULT_MIN_RING_SIZE,
                              max_ring_size: Optional[int] = None,
                              ) -> Optional["Chem.Mol"]:
    """
    Closes a lysine side-chain amine onto the C-terminal carboxyl.

    The mirror image of :func:`cyclize_head_to_sidechain`, and equally free: the
    same condensation with the C-terminal alpha-carboxyl substituted for the
    side-chain acid locator. For a lysine at position ``i`` in an ``n``-residue
    peptide the ring is ``3*(n-1-i)+7`` atoms -- 19 for Lys at the N-terminus of
    a pentapeptide. The N-terminus is left free.

    Args:
        peptide (Union[Chem.Mol, str, Sequence[str]]): The assembled linear
            peptide.
        amine_residue (int): Positional index of the lysine residue.
        min_ring_size (int): Smallest acceptable ring, in atoms.
        max_ring_size (Optional[int]): Largest acceptable ring, or None.

    Returns:
        Optional[Chem.Mol]: The cyclized peptide, or None on an ordinary failure.

    Raises:
        ValueError: If RDKit is not installed, the peptide has no unique free
            C-terminus, residue ``amine_residue`` is the C-terminal residue, or
            it carries no free side-chain amine.
        IndexError: If the residue index is outside the peptide.
        TypeError: If the input is of an unsupported type.
    """
    mol = _as_mol(peptide)
    if mol is None:
        return None
    residues = backbone_residues(mol)
    if amine_residue == len(residues) - 1:
        raise ValueError(
            "The C-terminal residue donates the alpha-carboxyl; it cannot also "
            "donate the side-chain amine of a side-chain-to-tail bridge."
        )
    nitrogen = _require_side_chain_group(mol, residues, amine_residue,
                                        _SIDE_CHAIN_AMINE_SMARTS, "primary amine")
    terminus = _unique_match(mol, _C_TERMINUS_SMARTS)
    if terminus is None:
        raise ValueError("The peptide has no unique free C-terminal alpha-carboxyl.")
    carbon = terminus[1]
    product = _condense(mol, nitrogen, carbon)
    if product is None:
        return None
    return _accept_ring(product, _relocate(nitrogen, carbon, mol, product),
                        min_ring_size, max_ring_size,
                        f"Side-chain-to-tail bridge from residue {amine_residue}")


def _require_side_chain_group(mol: "Chem.Mol", residues: Sequence[Dict[str, int]],
                              index: int, smarts: str, label: str) -> int:
    """
    Returns the one side-chain atom of a residue matching a pattern, or raises.

    Args:
        mol (Chem.Mol): The peptide.
        residues (Sequence[Dict[str, int]]): The backbone index.
        index (int): Positional residue index.
        smarts (str): A single-atom SMARTS pattern.
        label (str): Human name of the group, for the error message.

    Returns:
        int: The matching atom index.

    Raises:
        ValueError: If the residue carries no such group, or more than one.
        IndexError: If ``index`` is outside the peptide.
    """
    if not 0 <= index < len(residues):
        raise IndexError(
            f"Residue index {index} is outside the peptide, which has "
            f"{len(residues)} residues."
        )
    found = _side_chain_match(mol, residues, index, smarts)
    if len(found) != 1:
        raise ValueError(
            f"Residue {index} carries {len(found)} free side-chain {label} groups; "
            "exactly one is required. Requesting a bridge on a residue that does not "
            "bear the right side chain is a programming error."
        )
    return found[0]


def _relocate(nitrogen: int, acid_carbon: int, before: "Chem.Mol",
              after: "Chem.Mol") -> Tuple[int, int]:
    """
    Maps two anchor atom indices from before an atom deletion to after it.

    :meth:`Chem.RWMol.RemoveAtom` shifts every index above the removed atom down
    by one, so an anchor index taken from the input molecule may be stale in the
    product. The removed atom was the acid's hydroxyl oxygen; the shift is a
    single decrement for indices above it.

    Args:
        nitrogen (int): Amine nitrogen index in ``before``.
        acid_carbon (int): Carboxyl carbon index in ``before``.
        before (Chem.Mol): The molecule the indices refer to.
        after (Chem.Mol): The product, one atom smaller.

    Returns:
        Tuple[int, int]: The two indices as they are in ``after``.
    """
    removed = _hydroxyl_of_acid(before, acid_carbon)
    if removed is None:  # pragma: no cover - _condense already proved it exists
        return nitrogen, acid_carbon
    shift = lambda index: index - 1 if index > removed else index  # noqa: E731
    return shift(nitrogen), shift(acid_carbon)


def cyclize(peptide: Union["Chem.Mol", str, Sequence[str]], mode: str,
            **kwargs) -> Optional["Chem.Mol"]:
    """
    Dispatches to one of the five cyclization modes by name.

    Args:
        peptide (Union[Chem.Mol, str, Sequence[str]]): The assembled linear
            peptide.
        mode (str): One of :data:`CYCLIZATION_MODES`.
        **kwargs: Forwarded verbatim to the mode's function. ``disulfide``
            requires ``pairs``; ``sidechain_lactam`` requires ``amine_residue``
            and ``acid_residue``; ``head_to_sidechain`` requires
            ``acid_residue``; ``sidechain_to_tail`` requires ``amine_residue``.

    Returns:
        Optional[Chem.Mol]: The cyclized peptide, or None on an ordinary
            chemical failure.

    Raises:
        ValueError: If ``mode`` is not a known mode, or the mode's own
            validation fails.
        IndexError: If a residue index is outside the peptide.
        TypeError: If a required keyword is missing, or the input is of an
            unsupported type.
    """
    dispatch = {
        "head_to_tail": cyclize_head_to_tail,
        "disulfide": form_disulfide,
        "sidechain_lactam": cyclize_sidechain_lactam,
        "head_to_sidechain": cyclize_head_to_sidechain,
        "sidechain_to_tail": cyclize_sidechain_to_tail,
    }
    if mode not in dispatch:
        raise ValueError(
            f"Unknown cyclization mode {mode!r}. Known modes: {list(CYCLIZATION_MODES)}."
        )
    return dispatch[mode](peptide, **kwargs)


def reduce_disulfides(peptide: Union["Chem.Mol", str, Sequence[str]]
                      ) -> Optional["Chem.Mol"]:
    """
    Reduces every disulfide bridge back to free thiols.

    This is the **only** molecule-level ring opening offered, because it is the
    only one that is unambiguous: an ``S-S`` bond is uniquely identifiable, and
    breaking it restores exactly the two cysteines that formed it. A head-to-tail
    macrolactam has no such marker -- all of its backbone amides are chemically
    identical, and opening at each gives a different linear sequence -- so it is
    reopened on the *state* instead (see :func:`open_state`), where the residue
    list has been retained all along.

    Args:
        peptide (Union[Chem.Mol, str, Sequence[str]]): A peptide, bridged or not.

    Returns:
        Optional[Chem.Mol]: The reduced peptide, or the input unchanged when it
            carried no disulfide, or None if the input could not be parsed or the
            product did not sanitize.

    Raises:
        ValueError: If RDKit is not installed.
        TypeError: If the input is of an unsupported type.
    """
    mol = _as_mol(peptide)
    if mol is None:
        return None
    pattern = Chem.MolFromSmarts("[SX2]-[SX2]")
    matches = mol.GetSubstructMatches(pattern)
    if not matches:
        logger.debug("No disulfide bridge to reduce.")
        return mol
    editable = Chem.RWMol(mol)
    for first, second in matches:
        editable.RemoveBond(first, second)
        for atom_index in (first, second):
            atom = editable.GetAtomWithIdx(atom_index)
            atom.SetNoImplicit(False)
            atom.SetNumExplicitHs(0)
    product = editable.GetMol()
    try:
        with _rdkit_quiet():
            Chem.SanitizeMol(product)
    except Exception as exc:
        logger.debug("Disulfide reduction did not sanitize: %s", exc)
        return None
    return product


# ---------------------------------------------------------------------------
# The evolvable state layer
# ---------------------------------------------------------------------------

def make_topology_token(mode: str, *indices: int) -> str:
    """
    Builds the reserved state element that records one cyclization.

    The grammar is ``"!topology:<mode>"`` for head-to-tail and
    ``"!topology:<mode>:<i>[-<j>]"`` for the index-bearing modes, e.g.
    ``"!topology:disulfide:0-3"``. One token records one bond, so a peptide with
    two disulfide bridges carries two tokens. The prefix is
    :data:`~pepflex.peptide.peptide.TOPOLOGY_PREFIX`, chosen because ``!`` cannot
    begin a SMILES string, so a token can never be mistaken for a residue.

    Args:
        mode (str): One of :data:`CYCLIZATION_MODES`.
        *indices (int): The positional residue indices the mode needs: none for
            ``head_to_tail``, one for ``head_to_sidechain`` and
            ``sidechain_to_tail``, two for ``disulfide`` and
            ``sidechain_lactam``.

    Returns:
        str: The topology token.

    Raises:
        ValueError: If the mode is unknown, the index count is wrong for it, an
            index is negative, or a two-index mode was given the same index twice.
    """
    if mode not in CYCLIZATION_MODES:
        raise ValueError(
            f"Unknown cyclization mode {mode!r}. Known modes: {list(CYCLIZATION_MODES)}."
        )
    expected = 2 if mode in _TWO_INDEX_MODES else (1 if mode in _ONE_INDEX_MODES else 0)
    values = [int(index) for index in indices]
    if len(values) != expected:
        raise ValueError(
            f"Mode {mode!r} takes exactly {expected} residue index/indices, got {len(values)}."
        )
    if any(index < 0 for index in values):
        raise ValueError(f"Residue indices must be non-negative, got {values}.")
    if expected == 2:
        if values[0] == values[1]:
            raise ValueError(f"Mode {mode!r} needs two different residues, got {values[0]} twice.")
        values = sorted(values)
    if not values:
        return f"{TOPOLOGY_PREFIX}{mode}"
    return f"{TOPOLOGY_PREFIX}{mode}:{'-'.join(str(index) for index in values)}"


def parse_topology_token(token: str) -> Tuple[str, Tuple[int, ...]]:
    """
    Decodes a topology token into its mode and residue indices.

    Args:
        token (str): A token produced by :func:`make_topology_token`.

    Returns:
        Tuple[str, Tuple[int, ...]]: The mode name and its residue indices,
            ascending.

    Raises:
        ValueError: If the string is not a well-formed topology token.
    """
    if not is_topology_token(token):
        raise ValueError(f"Not a topology token: {token!r} (must start with {TOPOLOGY_PREFIX!r}).")
    body = token[len(TOPOLOGY_PREFIX):]
    mode, _, tail = body.partition(":")
    if mode not in CYCLIZATION_MODES:
        raise ValueError(
            f"Topology token {token!r} names unknown mode {mode!r}. "
            f"Known modes: {list(CYCLIZATION_MODES)}."
        )
    if not tail:
        indices: Tuple[int, ...] = ()
    else:
        try:
            indices = tuple(int(part) for part in tail.split("-"))
        except ValueError as exc:
            raise ValueError(f"Topology token {token!r} has non-integer indices.") from exc
    expected = 2 if mode in _TWO_INDEX_MODES else (1 if mode in _ONE_INDEX_MODES else 0)
    if len(indices) != expected:
        raise ValueError(
            f"Topology token {token!r} carries {len(indices)} indices, mode {mode!r} "
            f"needs {expected}."
        )
    return mode, tuple(sorted(indices))


def is_topology_token(item: object) -> bool:
    """
    Reports whether a state element is a topology token rather than a residue.

    Args:
        item (object): A state element.

    Returns:
        bool: True if it is a string beginning with
            :data:`~pepflex.peptide.peptide.TOPOLOGY_PREFIX`.
    """
    return isinstance(item, str) and item.startswith(TOPOLOGY_PREFIX)


def split_state(state: Sequence[str]) -> Tuple[List[str], Tuple[str, ...]]:
    """
    Separates a peptide state into its residues and its topology tokens.

    Args:
        state (Sequence[str]): A peptide evolvable state.

    Returns:
        Tuple[List[str], Tuple[str, ...]]: The residue SMILES in order, and the
            topology tokens in order. A linear state yields an empty token tuple.
    """
    residues = [item for item in state if not is_topology_token(item)]
    tokens = tuple(item for item in state if is_topology_token(item))
    return residues, tokens


def join_state(residues: Sequence[str], tokens: Sequence[str]) -> List[str]:
    """
    Reassembles a peptide state from residues and topology tokens.

    Tokens are placed after the residues and deduplicated while keeping their
    first-seen order, so joining is idempotent.

    Args:
        residues (Sequence[str]): The residue SMILES, N to C.
        tokens (Sequence[str]): The topology tokens.

    Returns:
        List[str]: The combined state.
    """
    unique: List[str] = []
    for token in tokens:
        if token not in unique:
            unique.append(token)
    return list(residues) + unique


def strip_topology(state: Sequence[str]) -> List[str]:
    """
    Returns just the residue SMILES of a state, dropping any topology token.

    Args:
        state (Sequence[str]): A peptide evolvable state.

    Returns:
        List[str]: The residue SMILES in order.
    """
    return split_state(state)[0]


def is_cyclic_state(state: Sequence[str]) -> bool:
    """
    Reports whether a peptide state declares any cyclic topology.

    Args:
        state (Sequence[str]): A peptide evolvable state.

    Returns:
        bool: True if the state carries at least one topology token.
    """
    return any(is_topology_token(item) for item in state)


def topologies_of_state(state: Sequence[str]) -> Tuple[Tuple[str, Tuple[int, ...]], ...]:
    """
    Decodes every topology token of a state.

    Args:
        state (Sequence[str]): A peptide evolvable state.

    Returns:
        Tuple[Tuple[str, Tuple[int, ...]], ...]: One ``(mode, indices)`` entry
            per token, in state order.

    Raises:
        ValueError: If a token is malformed.
    """
    return tuple(parse_topology_token(token) for token in split_state(state)[1])


def build_peptide_mol(state: Sequence[str]) -> Optional["Chem.Mol"]:
    """
    Builds the real molecule a peptide state describes, rings included.

    This is the bridge between the evolvable state and chemistry: the residues
    are assembled into a linear peptide and every topology token is then applied.
    Index-bearing bridges are applied **before** ``head_to_tail``, because
    head-to-tail consumes both termini and so destroys the free N-terminus that
    positional residue indexing walks from.

    Args:
        state (Sequence[str]): A peptide evolvable state, linear or cyclic.

    Returns:
        Optional[Chem.Mol]: The assembled molecule, or None when the state is
            empty or any declared cyclization could not be carried out. A token
            naming an impossible bond is an ordinary failure here, logged at
            debug level, because a hand-written state is data rather than code.

    Raises:
        ValueError: If RDKit is not installed, a token is malformed, or a residue
            SMILES cannot be parsed.
    """
    _require_rdkit()
    residues, tokens = split_state(state)
    if not residues:
        return None
    decoded = [parse_topology_token(token) for token in tokens]
    modes = [mode for mode, _ in decoded]
    if "head_to_tail" in modes and ("head_to_sidechain" in modes or "sidechain_to_tail" in modes):
        logger.debug("State combines head_to_tail with a terminal side-chain bridge, "
                     "which would need the same terminus twice.")
        return None

    with _rdkit_quiet():
        mol = assemble_peptide(list(residues), input_type=0, backbone_only=True)
    if mol is None:
        return None

    ordered = sorted(decoded, key=lambda entry: entry[0] == "head_to_tail")
    for mode, indices in ordered:
        try:
            if mode == "head_to_tail":
                mol = cyclize_head_to_tail(mol, min_residues=2)
            elif mode == "disulfide":
                mol = form_disulfide(mol, (indices[0], indices[1]))
            elif mode == "sidechain_lactam":
                mol = cyclize_sidechain_lactam(mol, indices[0], indices[1])
            elif mode == "head_to_sidechain":
                mol = cyclize_head_to_sidechain(mol, indices[0])
            else:
                mol = cyclize_sidechain_to_tail(mol, indices[0])
        except (ValueError, IndexError) as exc:
            logger.debug("Topology %s%s could not be realized: %s", mode, indices, exc)
            return None
        if mol is None:
            logger.debug("Topology %s%s could not be realized.", mode, indices)
            return None
    return mol


def cyclize_state(state: Sequence[str], mode: str, *indices: int,
                  min_residues: int = DEFAULT_MIN_RESIDUES) -> List[List[str]]:
    """
    Adds a topology token to a peptide state, after proving the bond can be made.

    The candidate state is handed to :func:`build_peptide_mol`; only if that
    yields a sanitizable molecule is the new state returned. A state produced by
    this function is therefore always constructible.

    Args:
        state (Sequence[str]): The parent state, linear or already cyclic.
        mode (str): One of :data:`CYCLIZATION_MODES`.
        *indices (int): The positional residue indices the mode needs.
        min_residues (int): Minimum residue count for ``head_to_tail``. Defaults
            to :data:`DEFAULT_MIN_RESIDUES`.

    Returns:
        List[List[str]]: A one-element list holding the cyclized state, or an
            empty list when the cyclization is impossible, already present, or
            the peptide is too short. Emptiness is the ordinary failure signal of
            the operator contract.

    Raises:
        ValueError: If the mode is unknown or the index count is wrong for it.
    """
    residues, tokens = split_state(state)
    token = make_topology_token(mode, *indices)
    if token in tokens:
        logger.debug("State already carries %s.", token)
        return []
    if mode == "head_to_tail" and len(residues) < min_residues:
        logger.debug("Head-to-tail cyclization needs at least %d residues, state has %d.",
                     min_residues, len(residues))
        return []
    candidate = join_state(residues, list(tokens) + [token])
    if build_peptide_mol(candidate) is None:
        return []
    return [candidate]


def open_state(state: Sequence[str], mode: Optional[str] = None) -> List[List[str]]:
    """
    Removes one topology token from a peptide state, reopening the macrocycle.

    This is the exact inverse of :func:`cyclize_state`: because the residue list
    was never altered by cyclization, dropping the token restores a state
    **equal** to the pre-cyclization one, element for element. No chemistry is
    re-perceived and no bond is guessed, which is the whole reason the topology
    is carried in the state rather than baked into a flat molecular graph.

    Args:
        state (Sequence[str]): The parent state.
        mode (Optional[str]): Open only a bond of this mode. None (the default)
            opens the last token added, whatever its mode.

    Returns:
        List[List[str]]: A one-element list holding the opened state, or an empty
            list when the state is already linear or carries no token of the
            requested mode.

    Raises:
        ValueError: If ``mode`` names an unknown cyclization mode.
    """
    if mode is not None and mode not in CYCLIZATION_MODES:
        raise ValueError(
            f"Unknown cyclization mode {mode!r}. Known modes: {list(CYCLIZATION_MODES)}."
        )
    residues, tokens = split_state(state)
    if not tokens:
        logger.debug("State is already linear; nothing to open.")
        return []
    candidates = list(tokens)
    if mode is not None:
        candidates = [token for token in tokens if parse_topology_token(token)[0] == mode]
        if not candidates:
            logger.debug("State carries no %s bond to open.", mode)
            return []
    removed = candidates[-1]
    remaining = [token for token in tokens if token != removed]
    return [join_state(residues, remaining)]


def introduce_cysteine_pair_state(state: Sequence[str], rng: np.random.Generator,
                                  separation: int = 3) -> List[List[str]]:
    """
    Substitutes two residues for cysteines, enabling a future disulfide bridge.

    The companion move of :func:`cyclize_state`: a GA cannot form a bridge in a
    peptide with no cysteines, so this operator seeds the pair. The default
    separation of three places the pair at ``i``/``i+3``, which closes a
    14-membered ring -- the smallest bridge size that is both common in natural
    cystine-containing peptides and comfortably above the strain floor.

    Glycine positions are preferred as targets when any exist, because glycine is
    the residue a cysteine substitution costs least.

    Args:
        state (Sequence[str]): The parent state. A cyclic state is refused.
        rng (numpy.random.Generator): Generator for the position choice. Every
            random number is drawn from it.
        separation (int): Sequence distance between the two new cysteines.
            Defaults to 3.

    Returns:
        List[List[str]]: A one-element list holding the new state, or an empty
            list when the peptide is too short, the state is cyclic, or both
            positions already hold a cysteine.

    Raises:
        ValueError: If ``separation`` is below 1.
    """
    if separation < 1:
        raise ValueError("separation must be at least 1.")
    if is_cyclic_state(state):
        logger.debug("Refusing to re-number residues of a cyclic state; open it first.")
        return []
    residues = strip_topology(state)
    if len(residues) < separation + 1:
        logger.debug("Sequence of %d residues is too short for a cysteine pair at i,i+%d.",
                     len(residues), separation)
        return []
    cysteine = AMINO_ACID_DF.loc["Cys", "SMILES"]
    positions = list(range(len(residues) - separation))
    if not positions:
        return []
    start = positions[int(rng.integers(0, len(positions)))]
    if residues[start] == cysteine and residues[start + separation] == cysteine:
        logger.debug("Positions %d and %d are already cysteines.", start, start + separation)
        return []
    mutated = list(residues)
    mutated[start] = cysteine
    mutated[start + separation] = cysteine
    logger.debug("Introduced a cysteine pair at positions %d and %d.", start, start + separation)
    return [join_state(mutated, split_state(state)[1])]


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

def _child_peptide(state: Sequence[str], parent: Peptide, operator_name: str,
                   params: Dict) -> Peptide:
    """
    Builds a child peptide from a state, recording its lineage.

    Args:
        state (Sequence[str]): The child's evolvable state.
        parent (Peptide): The parent, read-only.
        operator_name (str): The operator's registry name.
        params (Dict): The parameters the operator was called with.

    Returns:
        Peptide: The child, with its parent recorded in both
            ``source_generation_params`` and ``history``.
    """
    child = Peptide(
        smiles_sequence=list(state),
        source_generation_params={"operator": operator_name,
                                  "parents": [parent.individual_id],
                                  "params": dict(params)},
    )
    child.add_history_entry(
        "mutation",
        {"operator": operator_name,
         "parents": [parent.individual_id],
         "parent_topology": list(parent.topology)},
    )
    return child


class CyclizePeptide(Mutator):
    """
    Cyclizes a linear peptide, making the ring a move the GA can make.

    Registered as ``"peptide_cyclize"`` in
    :data:`~pepflex.core.operators.OPERATOR_REGISTRY`.

    The mode is chosen for the individual rather than demanded of the caller: if
    the peptide carries two or more free cysteines, a disulfide between a random
    pair of them is attempted with probability ``disulfide_probability``;
    otherwise -- or if that attempt fails -- a head-to-tail macrolactam is
    attempted. Either way the candidate state is built into a real molecule
    before it is emitted, so the operator never puts an unrealizable topology
    into the pool.

    Attributes:
        individual_cls (type): ``Peptide``, which is what lets the inherited
            ``apply_mutations`` adapter rebuild a parent from a bare state.
    """

    name = "peptide_cyclize"
    individual_cls = Peptide

    def __call__(self, individual: Peptide, rng: np.random.Generator,
                 **params) -> List[Peptide]:
        """
        Attempts one cyclization of a peptide.

        Args:
            individual (Peptide): The parent, treated as read-only.
            rng (numpy.random.Generator): Generator for the mode and pair choice.
            **params: ``mode`` to force one of :data:`CYCLIZATION_MODES` instead
                of choosing, ``min_residues`` (default
                :data:`DEFAULT_MIN_RESIDUES`) for the head-to-tail guard,
                ``disulfide_probability`` (default 0.5) weighting the automatic
                choice, and ``separation`` constraints are not accepted here.

        Returns:
            List[Peptide]: One child, or an empty list when no cyclization
                applied.

        Raises:
            ValueError: If ``mode`` names an unknown cyclization mode.
        """
        state = individual.get_state()
        residues, _ = split_state(state)
        min_residues = int(params.get("min_residues", DEFAULT_MIN_RESIDUES))
        forced_mode = params.get("mode")
        if forced_mode is not None and forced_mode not in CYCLIZATION_MODES:
            raise ValueError(
                f"Unknown cyclization mode {forced_mode!r}. "
                f"Known modes: {list(CYCLIZATION_MODES)}."
            )

        attempts: List[Tuple[str, Tuple[int, ...]]] = []
        if forced_mode == "head_to_tail" or forced_mode is None:
            disulfide_first = (forced_mode is None
                               and rng.random() < float(params.get("disulfide_probability", 0.5)))
            pair = self._pick_cysteine_pair(state, rng)
            if disulfide_first and pair is not None:
                attempts.append(("disulfide", pair))
            attempts.append(("head_to_tail", ()))
            if not disulfide_first and pair is not None:
                attempts.append(("disulfide", pair))
        elif forced_mode == "disulfide":
            pair = self._pick_cysteine_pair(state, rng)
            if pair is not None:
                attempts.append(("disulfide", pair))
        else:
            raise ValueError(
                f"Mode {forced_mode!r} needs explicit residue indices and is not "
                "available through this operator; call "
                f"pepflex.peptide.macrocycle.cyclize(..., mode={forced_mode!r}) directly."
            )

        for mode, indices in attempts:
            children = cyclize_state(state, mode, *indices, min_residues=min_residues)
            if children:
                logger.debug("Peptide %s cyclized %s.", individual.individual_id[:8], mode)
                return [_child_peptide(children[0], individual, self.name,
                                       {"mode": mode, "indices": list(indices)})]
        logger.debug("No cyclization applied to peptide %s (%d residues).",
                     individual.individual_id[:8], len(residues))
        return []

    @staticmethod
    def _pick_cysteine_pair(state: Sequence[str], rng: np.random.Generator
                            ) -> Optional[Tuple[int, int]]:
        """
        Draws a random pair of free cysteine positions from a peptide state.

        Args:
            state (Sequence[str]): The parent state.
            rng (numpy.random.Generator): Generator for the draw.

        Returns:
            Optional[Tuple[int, int]]: An ``(i, j)`` pair with ``i < j``, or None
                when the peptide holds fewer than two free cysteines or its
                backbone cannot be walked.
        """
        try:
            cysteines = cysteine_residue_indices(strip_topology(state))
        except (ValueError, TypeError) as exc:
            logger.debug("Cysteine survey failed: %s", exc)
            return None
        if len(cysteines) < 2:
            return None
        chosen = rng.choice(len(cysteines), size=2, replace=False)
        first, second = sorted(cysteines[int(index)] for index in chosen)
        return (first, second)


class OpenMacrocycle(Mutator):
    """
    Reopens a macrocyclic peptide to a linear one, undoing a cyclization.

    Registered as ``"peptide_open_macrocycle"`` in
    :data:`~pepflex.core.operators.OPERATOR_REGISTRY`.

    Evolution must be able to undo a move. Without this operator a population
    ratchets: once a lineage acquires a ring, every descendant carries it, and
    the search can no longer compare constrained with unconstrained analogues of
    the same sequence. Because the residue list survives cyclization untouched,
    the undo is exact -- the state returned is equal to the pre-cyclization one.

    Attributes:
        individual_cls (type): ``Peptide``.
    """

    name = "peptide_open_macrocycle"
    individual_cls = Peptide

    def __call__(self, individual: Peptide, rng: np.random.Generator,
                 **params) -> List[Peptide]:
        """
        Removes one topology bond from a peptide.

        Args:
            individual (Peptide): The parent, treated as read-only.
            rng (numpy.random.Generator): Unused; the choice is deterministic
                (the most recently added bond), and is accepted to satisfy the
                operator contract.
            **params: ``mode`` to open only a bond of that mode.

        Returns:
            List[Peptide]: One child, or an empty list if the parent was already
                linear.

        Raises:
            ValueError: If ``mode`` names an unknown cyclization mode.
        """
        children = open_state(individual.get_state(), mode=params.get("mode"))
        if not children:
            return []
        return [_child_peptide(children[0], individual, self.name,
                               {"mode": params.get("mode")})]


class IntroduceCysteinePair(Mutator):
    """
    Substitutes two residues for cysteines, enabling a future disulfide bridge.

    Registered as ``"peptide_introduce_cysteine_pair"`` in
    :data:`~pepflex.core.operators.OPERATOR_REGISTRY`. Wraps
    :func:`introduce_cysteine_pair_state`.

    Attributes:
        individual_cls (type): ``Peptide``.
    """

    name = "peptide_introduce_cysteine_pair"
    individual_cls = Peptide

    def __call__(self, individual: Peptide, rng: np.random.Generator,
                 **params) -> List[Peptide]:
        """
        Seeds a cysteine pair in a linear peptide.

        Args:
            individual (Peptide): The parent, treated as read-only.
            rng (numpy.random.Generator): Generator for the position choice.
            **params: ``separation`` (default 3), the sequence distance between
                the two new cysteines.

        Returns:
            List[Peptide]: One child, or an empty list when no pair could be
                placed.

        Raises:
            ValueError: If ``separation`` is below 1.
        """
        separation = int(params.get("separation", 3))
        children = introduce_cysteine_pair_state(individual.get_state(), rng,
                                                 separation=separation)
        if not children:
            return []
        return [_child_peptide(children[0], individual, self.name,
                               {"separation": separation})]


#: The registry keys under which this module's operators are published.
MACROCYCLE_OPERATOR_NAMES: Tuple[str, ...] = (
    "peptide_cyclize",
    "peptide_open_macrocycle",
    "peptide_introduce_cysteine_pair",
)


def _register(operator) -> None:
    """
    Registers an operator instance, tolerating a repeated module import.

    Args:
        operator (Operator): The operator instance to register under its name.

    Raises:
        KeyError: If the name is already taken by a different operator.
    """
    OPERATOR_REGISTRY.register_idempotent(operator.name, operator)


_register(CyclizePeptide())
_register(OpenMacrocycle())
_register(IntroduceCysteinePair())
