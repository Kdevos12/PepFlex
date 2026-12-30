# -*- coding: utf-8 -*-

"""
Reaction-based operators: evolving the *synthesis*, not only the graph.

Why this module exists
----------------------

Graph-GA (:mod:`pepflex.molecule.graph_ops`) edits the molecular graph, so
nothing in it constrains the product to be *makeable*. The operators of this
very package demonstrably produce cyclopropane fused to an arene, polyenes from
an opened aromatic ring, and bromine or phosphorus grafted by ``graph_mutate``.
The synthetic-accessibility score shipped in :mod:`pepflex.molecule.filters`
(Ertl & Schuffenhauer 2009) filters the worst of that *after the fact*, which
is a penalty, not a guarantee.

The synthesis-aware answer, as formulated by SYNOPSIS (Vinkers et al. 2003) and
taken up by the modern reaction-space generators, is to build molecules the way
a chemist does: start from compounds you can buy and apply reactions that
reliably work. The product is then synthesizable **by construction**, because
the route is the thing that was enumerated.

What is in scope here, and what is not
--------------------------------------

Full reaction-space infrastructure -- a multi-million-compound purchasable
catalogue, a template library of hundreds of expert rules, a retrosynthesis
model -- is explicitly out of scope and cannot even be downloaded in a sandbox
without network access. What *is* tractable, and genuinely useful, is
**forward reaction-based enumeration from a small, curated, user-extensible set
of robust medicinal-chemistry reactions**, which is what this module is:

* :data:`REACTION_RULES` -- **fourteen** forward templates covering the
  reaction classes that dominate real medicinal-chemistry output: amide
  coupling (both directions), reductive amination (both directions), SNAr,
  Suzuki coupling, Buchwald-Hartwig amination (from the aryl halide and from
  the amine), sulfonamide formation, ester formation, CuAAC/triazole,
  Williamson ether synthesis, urea formation and Sonogashira coupling. The
  count is pinned by ``tests/test_reaction_ops.py`` so this prose cannot drift
  away from the table again -- it had, in both directions at once, naming
  twelve templates while claiming eleven of them.
* :data:`DEFAULT_BUILDING_BLOCKS` -- **67** common, purchasable-*class*
  reagents, as a documented **starting set**, with
  :func:`load_building_blocks` as the tested path to a user's own list. That
  count is pinned by the same test.
* two operators -- :func:`reaction_decorate` (elaborate the parent at a
  compatible functional group) and :func:`route_mutate` (swap the block or the
  reaction of the parent's route and re-enumerate).

Relation to the other synthesizability route in this package
------------------------------------------------------------

:mod:`pepflex.molecule.crem_ops` is the *other* synthesizability route and the
two are complementary, not redundant:

===================  ==========================  ==========================
                     ``crem_ops``                ``reaction_ops`` (here)
===================  ==========================  ==========================
evidence             fragment/context pairs      explicit reaction templates
                     mined from ChEMBL           plus purchasable blocks
guarantee            the substitution has a      the bond formed has a named
                     literature *precedent*      reaction that forms it
needs                a multi-GB SQLite database  nothing; ships self-contained
move                 replace a fragment in       append a block through a
                     place                       reaction
grows the molecule   only via ``crem_grow``      always (decoration) 
===================  ==========================  ==========================

CReM answers "has anyone ever made this substitution?"; this module answers
"name the reaction and the two reagents". Neither implies the other, and the
honest measurement of what this module buys over Graph-GA is in the test suite
(``tests/test_reaction_ops.py::test_sa_score_beats_graph_ga``), not in this
docstring.

The evolvable state, stated plainly
-----------------------------------

``Molecule``'s evolvable state is a canonical SMILES string. A synthetic route
is more than that -- it is a tree of blocks and templates -- and **v1 does not
put the route in the state.** Two constraints force this:

1. ``RoundProcessor._execute_mutation_step`` does ``copy.deepcopy(individual)``
   then ``set_state(state)`` and **never changes an individual's class**, so a
   ``RouteIndividual(Individual)`` subclass could never be *reached* by a
   mutation step (the same constraint :mod:`pepflex.peptide.macrocycle`
   documents).
2. The trick macrocycle used -- a reserved token appended *inside* the state --
   works there because a peptide's state is a ``List[str]``, where a non-SMILES
   element can live. ``Molecule``'s state is a single string that
   ``Molecule.__init__`` runs through ``canonical_smiles``; any token smuggled
   into it would be destroyed on the first ``from_state``, and fixing that
   means changing ``molecule.py``, which this module does not own.

So: **the state stays the product SMILES, and the route is provenance.** Each
product carries its route in ``source_generation_params`` and in its history
entry, and the route is additionally memoised in a process-local
:data:`ROUTE_CACHE` keyed by canonical product SMILES.

What that choice costs, exactly:

* **The route is not inherited across a process boundary.** Serialize a pool to
  Parquet, restart, reload: the history entry still *names* the route, but
  :data:`ROUTE_CACHE` is empty, so :func:`route_mutate` can no longer look the
  route up. It falls back to :func:`recover_routes`, which re-derives candidate
  routes from the product by retro-matching the shipped templates -- a real
  recovery, but only for bonds the thirteen retro-capable templates can cleave.
* **Only the last step is recorded, not a tree.** A molecule elaborated three
  times carries three independent single-step records (one per generation), not
  a three-step route. Route mutation therefore mutates *the last step*, never
  "re-run the route from block 1 with a different block 2".
* **Nothing enforces that a parent entering this module is itself
  synthesizable.** A molecule that arrived from ``graph_mutate`` keeps whatever
  unmakeable motif it had; decorating it adds one defensible bond to an
  indefensible scaffold. This module makes its *own* step synthesizable, and
  claims nothing more.
* **No route-level crossover.** Recombining two routes (take the core of one,
  the blocks of the other) is the natural reaction-space crossover and is not
  implemented, because without a route in the state there is nothing to
  recombine for a parent whose route is unknown.

A v2 that genuinely evolves routes needs the state to *be* the route, i.e. a
``Molecule`` whose state can carry a structured payload. That is a change to
``molecule.py`` and arguably to ``core``, and is a design decision for the
project, not for this module.

Conventions, as everywhere else in this package
-----------------------------------------------

* **Failure is an ordinary outcome.** Attempt -> sanitize -> drop, logged at
  debug level. No RDKit exception escapes a public function; an empty list is
  normal. Only configuration errors (an unknown rule name, a malformed block
  file) raise, and they raise actionably.
* Products are canonicalized, deduplicated, required to be a single connected
  fragment, required to pass the heavy-atom guards and required to differ from
  the parent.
* All randomness comes from the caller's ``numpy.random.Generator``.
* RDKit's logger is silenced only inside an attempt, from a snapshot of
  ``rdBase.LogStatus()``, and restored stream by stream -- never with
  ``EnableLog('rdApp.*')``, which would wrongly switch ``rdApp.debug`` and
  ``rdApp.info`` on.

References
----------
    Vinkers, H. M. et al. SYNOPSIS: SYNthesize and OPtimize System in Silico.
    *J. Med. Chem.* 2003, 46, 2765-2773. -- evolutionary design restricted to
    products of forward reactions from available starting materials; the direct
    ancestor of what this module does.

    Hartenfeller, M. et al. A collection of robust organic synthesis reactions
    for in silico molecule design. *J. Chem. Inf. Model.* 2011, 51, 3093-3098.
    -- the reference argument that a small set of *robust*, high-yielding
    reactions is what in-silico design should be restricted to, and the usual
    source of such template collections. The SMARTS below were written here
    from the named chemistry and validated substrate by substrate in the test
    suite; no template file is vendored.

    Roughley, S. D.; Jordan, A. M. The medicinal chemist's toolbox: an analysis
    of reactions used in the pursuit of drug candidates. *J. Med. Chem.* 2011,
    54, 3451-3479. -- the measurement of which reactions actually dominate
    med-chem output (amide formation and Suzuki coupling at the top), which is
    how the fourteen templates below were chosen.

    Brown, D. G.; Bostrom, J. Analysis of past and present synthetic
    methodologies on medicinal chemistry. *J. Med. Chem.* 2016, 59, 4443-4458.
    -- the same analysis a decade later, with the same conclusion.

    Bradshaw, J. et al. Barking up the right tree: an approach to search over
    molecule synthesis DAGs. *NeurIPS* 2019. -- generation in synthesis space
    rather than molecule space.

    Gao, W.; Coley, C. W. The synthesizability of molecules proposed by
    generative models. *J. Chem. Inf. Model.* 2020, 60, 5714-5723. -- the
    statement of the problem this module addresses, and the warning that
    heuristic scores are a weak proxy for it.

    Ertl, P.; Schuffenhauer, A. Estimation of synthetic accessibility score of
    drug-like molecules based on molecular complexity and fragment
    contributions. *J. Cheminform.* 2009, 1, 8. -- the SA score this module is
    measured against.
"""

import contextlib
import csv
import dataclasses
import functools
import logging
import os
from collections import OrderedDict
from typing import (Any, Dict, Iterable, Iterator, List, Optional, Sequence,
                    Tuple)

import numpy as np

from ..core.operators import OPERATOR_REGISTRY, Mutator
from .molecule import Molecule

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
except ImportError:  # pragma: no cover - exercised only without RDKit
    Chem = None
    RDLogger = None
    AllChem = None

logger = logging.getLogger(__name__)

__all__ = [
    # Rule and block tables
    "ReactionRule", "BuildingBlock", "REACTION_RULES", "REACTION_RULES_BY_NAME",
    "BLOCK_CLASSES", "BLOCK_CLASS_PATTERNS", "DEFAULT_BUILDING_BLOCKS",
    # Guards
    "DEFAULT_MAX_HEAVY_ATOMS", "DEFAULT_MIN_HEAVY_ATOMS", "DEFAULT_MAX_PRODUCTS",
    # Introspection and loading
    "reaction_rules", "blocks_by_class", "blocks_for_class",
    "load_building_blocks", "compatible_rules", "block_class_of",
    # Route provenance
    "RouteRecord", "ROUTE_CACHE", "record_route", "lookup_route",
    "clear_route_cache", "route_cache_info", "recover_routes",
    # Layer 1 operators
    "apply_reaction", "reaction_decorate", "route_mutate",
    # Layer 2
    "ReactionDecorator", "RouteMutator", "register_reaction_operators",
    "REACTION_OPERATOR_NAMES", "REGISTERED_OPERATORS",
]


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------

#: Upper heavy-atom bound for a product, matching ``graph_ops``. A decoration
#: *grows* the molecule, so this bound is the one that actually bites here.
DEFAULT_MAX_HEAVY_ATOMS: int = 40

#: Lower heavy-atom bound for a product, matching ``graph_ops``.
DEFAULT_MIN_HEAVY_ATOMS: int = 8

#: Number of products an operator returns by default. Enumerating every
#: (rule, block) pair of the shipped tables yields hundreds of products; one
#: drawn at random is the GA-appropriate default.
DEFAULT_MAX_PRODUCTS: int = 1

#: SMARTS for a primary or secondary amine that is a nucleophile: not an amide,
#: sulfonamide, hydrazine, N-oxide or imine nitrogen. Shared by every
#: amine-consuming template, which is why it is spelled once here.
_AMINE_NUCLEOPHILE = ("[N;H2,H1;!$(N=*);!$(N[!#6;!#1]);"
                      "!$(N[C,S]=[O,S,N]);!$(N#*)]")

#: SMARTS for a carboxylic acid whose acyl carbon bears carbon, i.e. a real
#: carboxylic acid rather than a carbamic or carbonic acid. Used as a substrate
#: pattern; the mapped form is written out in each rule that consumes it.
_CARBOXYLIC_ACID = "[CX3;$(C([#6])=O)](=O)[OX2H1]"


def _mapped(pattern: str, index: int) -> str:
    """
    Appends an atom-map index to a single-atom SMARTS pattern.

    The shared amine pattern is written once and reused in six templates under
    different map indices. Doing that with a string replacement on ``"]"`` would
    corrupt the recursive SMARTS inside it, so the map is appended to the
    *outermost* bracket explicitly.

    Args:
        pattern (str): A single bracketed atom SMARTS, e.g. ``"[N;H2,H1]"``.
        index (int): The atom-map index to attach.

    Returns:
        str: The same pattern carrying ``:index`` on its outermost atom.

    Raises:
        ValueError: If the pattern is not a single bracketed atom expression.
    """
    if not pattern.startswith("[") or not pattern.endswith("]"):
        raise ValueError(f"_mapped expects a bracketed atom SMARTS, got {pattern!r}")
    return f"{pattern[:-1]}:{index}]"


@dataclasses.dataclass(frozen=True)
class ReactionRule:
    """
    One named forward reaction, as an RDKit reaction SMARTS.

    The frozen-dataclass rule-table pattern is the one
    :class:`pepflex.molecule.scaffold_ops.ScaffoldRule` establishes for this
    package: a module-level list of immutable, documented, individually named
    rules that a user can read, restrict (``rule_names=``), extend or replace
    wholesale.

    Attributes:
        name (str): Stable identifier, usable in the ``rule_names`` parameter of
            every operator in this module.
        smarts (str): Forward reaction SMARTS with **exactly two reactant
            components, parent first and building block second**. The operator
            always passes the evolving molecule as the first reactant, so the
            two directions of a reaction (parent-as-acid and parent-as-amine for
            an amide coupling) are two separate rules, which is what makes the
            table readable.
        substrate_smarts (str): The functional group the *parent* must carry for
            this rule to be applicable. Used by :func:`compatible_rules` to
            avoid running reactions that cannot match, and nothing else: the
            reaction itself remains the authority.
        block_class (str): The building-block class this rule consumes, a key of
            :data:`BLOCK_CLASS_PATTERNS`.
        description (str): Prose description of the chemistry and of the reagent
            or catalyst a chemist would actually use, shown to users reading the
            table.
        reference (str): Where the transformation's standing in medicinal
            chemistry is documented.
        retro_smarts (Optional[str]): Single-reactant reaction SMARTS that
            cleaves the bond this rule forms, giving **two components: the core
            with its original functional group restored, then the building
            block**. Used by :func:`recover_routes` to re-derive a route from a
            product whose provenance was lost. None means this rule's bond is
            not recoverable and :func:`route_mutate` will not reconstruct it.
    """

    name: str
    smarts: str
    substrate_smarts: str
    block_class: str
    description: str
    reference: str
    retro_smarts: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class BuildingBlock:
    """
    One building block: a reagent the parent molecule is reacted with.

    Attributes:
        name (str): Human-readable name, used in provenance and in the
            ``block_names`` parameter of the operators.
        smiles (str): The block's SMILES. Canonicalized on load, not here, so a
            hand-written table stays readable.
        block_class (str): The class this block belongs to, a key of
            :data:`BLOCK_CLASS_PATTERNS`. Checked against the SMILES by
            :func:`load_building_blocks` and by the test suite.
    """

    name: str
    smiles: str
    block_class: str


# ---------------------------------------------------------------------------
# Building-block classes
# ---------------------------------------------------------------------------

#: SMARTS defining each building-block class, so that a block's declared class
#: can be *verified* rather than trusted. A user-supplied table whose rows
#: declare the wrong class is a configuration error that
#: :func:`load_building_blocks` reports with the offending line number, instead
#: of a silent failure to react later on.
BLOCK_CLASS_PATTERNS: Dict[str, str] = {
    "amine": _AMINE_NUCLEOPHILE,
    "carboxylic_acid": "[CX3;$(C([#6])=O)](=O)[OX2H1]",
    "boronic_acid": "[c,C]-[BX3]([OX2H1])[OX2H1]",
    "aryl_halide": "[c]-[F,Cl,Br,I]",
    "alkyl_halide": "[CX4;H2,H3]-[Cl,Br,I]",
    "azide": "[#7]=[N+]=[N-]",
    "terminal_alkyne": "[CX2;H1]#[CX2]",
    "sulfonyl_chloride": "[SX4](=O)(=O)[Cl]",
    "aldehyde": "[CX3;H1]=[OX1]",
    "alcohol": "[OX2H1;$(O[CX4;!$(C=O)]),$(Oc)]",
}

#: The building-block classes this module knows about, sorted.
BLOCK_CLASSES: Tuple[str, ...] = tuple(sorted(BLOCK_CLASS_PATTERNS))

#: **The shipped building-block set: a curated starting set, not a catalogue.**
#:
#: Every entry is a cheap, extremely common reagent of a *purchasable class*;
#: many of them are literally in every medicinal-chemistry stockroom. But 67
#: compounds is not a catalogue: a real reaction-space generator searches a
#: purchasable collection of 10^5 to 10^7 compounds (Enamine REAL, Mcule,
#: ZINC-in-stock), and PepFlex ships no such data and downloads none.
#:
#: **Do not read this table as an availability claim.** It is a default that
#: makes the operators runnable out of the box and the tests meaningful. For
#: real work, load your own list -- your company's stock, a vendor export, a
#: filtered ZINC subset -- with :func:`load_building_blocks`, which is the
#: supported path and is covered by the test suite.
DEFAULT_BUILDING_BLOCKS: Tuple[BuildingBlock, ...] = (
    # --- amines ------------------------------------------------------------
    BuildingBlock("methylamine", "CN", "amine"),
    BuildingBlock("dimethylamine", "CNC", "amine"),
    BuildingBlock("benzylamine", "NCc1ccccc1", "amine"),
    BuildingBlock("N-methylbenzylamine", "CNCc1ccccc1", "amine"),
    BuildingBlock("aniline", "Nc1ccccc1", "amine"),
    BuildingBlock("4-fluoroaniline", "Nc1ccc(F)cc1", "amine"),
    BuildingBlock("morpholine", "C1COCCN1", "amine"),
    BuildingBlock("piperidine", "C1CCNCC1", "amine"),
    BuildingBlock("1-methylpiperazine", "CN1CCNCC1", "amine"),
    BuildingBlock("pyrrolidine", "C1CCNC1", "amine"),
    BuildingBlock("azetidine", "C1CNC1", "amine"),
    BuildingBlock("cyclopropylamine", "NC1CC1", "amine"),
    BuildingBlock("ethanolamine", "NCCO", "amine"),
    BuildingBlock("3-aminopyridine", "Nc1cccnc1", "amine"),
    BuildingBlock("oxan-4-amine", "NC1CCOCC1", "amine"),
    # --- carboxylic acids ----------------------------------------------------
    BuildingBlock("acetic acid", "CC(=O)O", "carboxylic_acid"),
    BuildingBlock("propanoic acid", "CCC(=O)O", "carboxylic_acid"),
    BuildingBlock("methoxyacetic acid", "COCC(=O)O", "carboxylic_acid"),
    BuildingBlock("cyclopropanecarboxylic acid", "OC(=O)C1CC1", "carboxylic_acid"),
    BuildingBlock("cyclohexanecarboxylic acid", "OC(=O)C1CCCCC1", "carboxylic_acid"),
    BuildingBlock("benzoic acid", "OC(=O)c1ccccc1", "carboxylic_acid"),
    BuildingBlock("4-fluorobenzoic acid", "OC(=O)c1ccc(F)cc1", "carboxylic_acid"),
    BuildingBlock("nicotinic acid", "OC(=O)c1cccnc1", "carboxylic_acid"),
    BuildingBlock("isonicotinic acid", "OC(=O)c1ccncc1", "carboxylic_acid"),
    BuildingBlock("furan-2-carboxylic acid", "OC(=O)c1ccco1", "carboxylic_acid"),
    BuildingBlock("1H-pyrazole-4-carboxylic acid", "OC(=O)c1cn[nH]c1", "carboxylic_acid"),
    # --- boronic acids -------------------------------------------------------
    BuildingBlock("phenylboronic acid", "OB(O)c1ccccc1", "boronic_acid"),
    BuildingBlock("4-methoxyphenylboronic acid", "COc1ccc(B(O)O)cc1", "boronic_acid"),
    BuildingBlock("4-fluorophenylboronic acid", "OB(O)c1ccc(F)cc1", "boronic_acid"),
    BuildingBlock("pyridin-3-ylboronic acid", "OB(O)c1cccnc1", "boronic_acid"),
    BuildingBlock("thiophen-2-ylboronic acid", "OB(O)c1cccs1", "boronic_acid"),
    BuildingBlock("1-methylpyrazol-4-ylboronic acid", "Cn1cc(B(O)O)cn1", "boronic_acid"),
    # --- aryl halides --------------------------------------------------------
    BuildingBlock("bromobenzene", "Brc1ccccc1", "aryl_halide"),
    BuildingBlock("4-bromoanisole", "COc1ccc(Br)cc1", "aryl_halide"),
    BuildingBlock("4-bromobenzonitrile", "N#Cc1ccc(Br)cc1", "aryl_halide"),
    BuildingBlock("2-chloropyridine", "Clc1ccccn1", "aryl_halide"),
    BuildingBlock("2-chloropyrimidine", "Clc1ncccn1", "aryl_halide"),
    BuildingBlock("4-bromopyridine", "Brc1ccncc1", "aryl_halide"),
    # --- alkyl halides -------------------------------------------------------
    BuildingBlock("iodomethane", "CI", "alkyl_halide"),
    BuildingBlock("1-bromopropane", "CCCBr", "alkyl_halide"),
    BuildingBlock("benzyl bromide", "BrCc1ccccc1", "alkyl_halide"),
    BuildingBlock("4-(bromomethyl)pyridine", "BrCc1ccncc1", "alkyl_halide"),
    BuildingBlock("1-bromo-2-methoxyethane", "COCCBr", "alkyl_halide"),
    # --- azides --------------------------------------------------------------
    BuildingBlock("benzyl azide", "[N-]=[N+]=NCc1ccccc1", "azide"),
    BuildingBlock("1-azidopropane", "CCCN=[N+]=[N-]", "azide"),
    BuildingBlock("2-azidoethanol", "OCCN=[N+]=[N-]", "azide"),
    BuildingBlock("4-azidoanisole", "COc1ccc(N=[N+]=[N-])cc1", "azide"),
    # --- terminal alkynes ----------------------------------------------------
    BuildingBlock("phenylacetylene", "C#Cc1ccccc1", "terminal_alkyne"),
    BuildingBlock("3-ethynylpyridine", "C#Cc1cccnc1", "terminal_alkyne"),
    BuildingBlock("prop-2-yn-1-ol", "OCC#C", "terminal_alkyne"),
    BuildingBlock("hex-1-yne", "CCCCC#C", "terminal_alkyne"),
    # --- sulfonyl chlorides --------------------------------------------------
    BuildingBlock("methanesulfonyl chloride", "CS(=O)(=O)Cl", "sulfonyl_chloride"),
    BuildingBlock("benzenesulfonyl chloride", "O=S(=O)(Cl)c1ccccc1", "sulfonyl_chloride"),
    BuildingBlock("4-toluenesulfonyl chloride", "Cc1ccc(S(=O)(=O)Cl)cc1", "sulfonyl_chloride"),
    BuildingBlock("cyclopropanesulfonyl chloride", "O=S(=O)(Cl)C1CC1", "sulfonyl_chloride"),
    # --- aldehydes -----------------------------------------------------------
    BuildingBlock("acetaldehyde", "CC=O", "aldehyde"),
    BuildingBlock("2-methylpropanal", "CC(C)C=O", "aldehyde"),
    BuildingBlock("benzaldehyde", "O=Cc1ccccc1", "aldehyde"),
    BuildingBlock("pyridine-3-carbaldehyde", "O=Cc1cccnc1", "aldehyde"),
    BuildingBlock("cyclohexanecarbaldehyde", "O=CC1CCCCC1", "aldehyde"),
    BuildingBlock("oxane-4-carbaldehyde", "O=CC1CCOCC1", "aldehyde"),
    # --- alcohols ------------------------------------------------------------
    BuildingBlock("methanol", "CO", "alcohol"),
    BuildingBlock("ethanol", "CCO", "alcohol"),
    BuildingBlock("propan-2-ol", "CC(C)O", "alcohol"),
    BuildingBlock("2-methoxyethanol", "COCCO", "alcohol"),
    BuildingBlock("benzyl alcohol", "OCc1ccccc1", "alcohol"),
    BuildingBlock("phenol", "Oc1ccccc1", "alcohol"),
)


# ---------------------------------------------------------------------------
# The reaction table - inspectable, restrictable, extendable, overridable
# ---------------------------------------------------------------------------

#: **The shipped forward-reaction table: a curated starting set, not a
#: library.**
#:
#: Eleven templates, chosen because the published analyses of what medicinal
#: chemists actually run put these classes at the top: amide formation and
#: Suzuki coupling alone account for a large share of all bond constructions in
#: med-chem papers and patents (Roughley & Jordan 2011; Brown & Bostrom 2016).
#: A serious reaction-space generator carries hundreds of expert templates
#: (Hartenfeller et al. 2011 is the classic published collection of 58, and
#: commercial rule sets go far beyond it). What ships here is the handful that
#: is uncontroversial, cheap to validate, and audited rule by rule in the test
#: suite -- a template that never fires is dead code, which this project has
#: shipped once already.
#:
#: Each rule's ``smarts`` takes **the parent molecule as the first reactant and
#: the building block as the second**, so reactions that a parent can enter from
#: either side appear twice, once per direction. Reading the table tells you
#: exactly what the operator can do::
#:
#:     from pepflex.molecule import reaction_ops as ro
#:     for rule in ro.REACTION_RULES:
#:         print(rule.name, "+", rule.block_class, "--", rule.description)
#:
#: Restricting, extending and replacing all work the same way as in
#: ``scaffold_ops``::
#:
#:     ro.reaction_decorate(smiles, rng, rule_names=["amide_from_acid"])
#:     ro.REACTION_RULES.append(ro.ReactionRule(name="my_reaction", ...))
#:     ro.reaction_decorate(smiles, rng, rules=my_own_table)
REACTION_RULES: List[ReactionRule] = [
    ReactionRule(
        name="amide_from_acid",
        smarts=("[C;$(C([#6])=O);!$(C(=O)[O][#6]):1](=[O:2])[OX2H1]."
                + _mapped(_AMINE_NUCLEOPHILE, 3).replace(":3]", ":3]", 1)
                + ">>[C:1](=[O:2])[N:3]"),
        substrate_smarts=_CARBOXYLIC_ACID,
        block_class="amine",
        description=("Amide coupling, parent as the acid: the parent's carboxylic "
                     "acid is condensed with a primary or secondary amine from the "
                     "block set. In practice HATU/HBTU/EDC with a base, or the acid "
                     "chloride. The single most frequently run reaction in "
                     "medicinal chemistry."),
        reference="Roughley & Jordan 2011; Brown & Bostrom 2016",
        retro_smarts=("[C;$(C([#6])=O);!$(C(=O)[OX2]):1](=[O:2])-;!@[NX3:3]"
                      ">>[C:1](=[O:2])[OX2H1].[N:3]"),
    ),
    ReactionRule(
        name="amide_from_amine",
        smarts=(_mapped(_AMINE_NUCLEOPHILE, 1)
                + ".[C;$(C([#6])=O);!$(C(=O)[O][#6]):2](=[O:3])[OX2H1]"
                ">>[N:1][C:2]=[O:3]"),
        substrate_smarts=_AMINE_NUCLEOPHILE,
        block_class="carboxylic_acid",
        description=("Amide coupling, parent as the amine: the parent's primary or "
                     "secondary amine is acylated by a carboxylic acid from the "
                     "block set. Same chemistry as 'amide_from_acid', opposite "
                     "direction, which is what lets an amine-bearing parent grow."),
        reference="Roughley & Jordan 2011; Brown & Bostrom 2016",
        retro_smarts=("[NX3:1]-;!@[C;$(C([#6])=O);!$(C(=O)[OX2]):2](=[O:3])"
                      ">>[N:1].[C:2](=[O:3])[OX2H1]"),
    ),
    ReactionRule(
        name="reductive_amination_from_amine",
        smarts=(_mapped(_AMINE_NUCLEOPHILE, 1)
                + ".[CX3;H1:2]=[OX1]>>[N:1][C:2]"),
        substrate_smarts=_AMINE_NUCLEOPHILE,
        block_class="aldehyde",
        description=("Reductive amination, parent as the amine: the parent's amine "
                     "condenses with an aldehyde from the block set and the "
                     "resulting imine is reduced in situ (NaBH(OAc)3, NaBH3CN). "
                     "The standard way to install an N-alkyl group without "
                     "over-alkylation."),
        reference="Roughley & Jordan 2011 (reductive amination, second place "
                  "among N-C bond formations)",
        retro_smarts=("[NX3;!$(N[C,S]=[O,S,N]);!$(N[!#6;!#1]):1]-;!@"
                      "[CX4;H2;$(C-[#6]);!$(C-[O,S,F,Cl,Br,I]);!$(C(-[#7])-[#7]):2]"
                      ">>[N:1].[C:2]=[O]"),
    ),
    ReactionRule(
        name="reductive_amination_from_aldehyde",
        smarts=("[CX3;H1:1]=[OX1]." + _mapped(_AMINE_NUCLEOPHILE, 2)
                + ">>[C:1][N:2]"),
        substrate_smarts="[CX3;H1]=[OX1]",
        block_class="amine",
        description=("Reductive amination, parent as the aldehyde: the parent's "
                     "aldehyde is condensed with an amine from the block set and "
                     "reduced. The direction that turns a formyl handle into a "
                     "basic amine, which is how solubility is usually bought."),
        reference="Roughley & Jordan 2011",
        retro_smarts=None,
    ),
    ReactionRule(
        name="snar_heteroaryl",
        smarts=("[c;$(c(:n)):1]-[F,Cl,Br,I]."
                + _mapped(_AMINE_NUCLEOPHILE, 2)
                + ">>[c:1]-[N:2]"),
        substrate_smarts="[c;$(c(:n))]-[F,Cl,Br,I]",
        block_class="amine",
        description=("Nucleophilic aromatic substitution on an azine: the parent's "
                     "halogen alpha to a ring nitrogen (2-halopyridine, "
                     "2-halopyrimidine, 4-halopyridine and the like) is displaced "
                     "by an amine. No metal, no ligand, often just heat and a "
                     "base, which is why it is run constantly on heteroaromatic "
                     "cores. The ring nitrogen requirement is in the SMARTS: an "
                     "unactivated aryl halide does not do this."),
        reference="Roughley & Jordan 2011 (SNAr is the second N-arylation route "
                  "after Buchwald-Hartwig)",
        retro_smarts=("[c;$(c(:n)):1]-;!@[NX3;!$(N[C,S]=[O,S,N]);!$(N[!#6;!#1]):2]"
                      ">>[c:1]-[Cl].[N:2]"),
    ),
    ReactionRule(
        name="suzuki_coupling",
        smarts="[c:1]-[Cl,Br,I].[c:2]-[BX3]([OX2H1])[OX2H1]>>[c:1]-[c:2]",
        substrate_smarts="[c]-[Cl,Br,I]",
        block_class="boronic_acid",
        description=("Suzuki-Miyaura coupling: the parent's aryl halide is coupled "
                     "with an aryl or heteroaryl boronic acid, forming a biaryl "
                     "bond. Pd catalyst, base, aqueous co-solvent. The dominant "
                     "C-C bond construction of modern medicinal chemistry."),
        reference="Roughley & Jordan 2011 (Suzuki coupling is the most-used C-C "
                  "bond formation); Brown & Bostrom 2016",
        retro_smarts="[c:1]-;!@[c:2]>>[c:1]-[Br].[c:2][BX3]([OX2H1])[OX2H1]",
    ),
    ReactionRule(
        name="buchwald_amination",
        smarts=("[c:1]-[Cl,Br,I]." + _mapped(_AMINE_NUCLEOPHILE, 2)
                + ">>[c:1]-[N:2]"),
        substrate_smarts="[c]-[Cl,Br,I]",
        block_class="amine",
        description=("Buchwald-Hartwig amination: the parent's aryl halide is "
                     "aminated with a primary or secondary amine under Pd/ligand "
                     "catalysis. Unlike 'snar_heteroaryl' this needs no ring "
                     "activation, which is exactly why it needs a metal."),
        reference="Roughley & Jordan 2011 (first among N-arylations); "
                  "Brown & Bostrom 2016",
        retro_smarts=("[c:1]-;!@[NX3;!$(N[C,S]=[O,S,N]);!$(N[!#6;!#1]):2]"
                      ">>[c:1]-[Br].[N:2]"),
    ),
    ReactionRule(
        name="sulfonamide_from_amine",
        smarts=(_mapped(_AMINE_NUCLEOPHILE, 1)
                + ".[SX4:2](=[O:3])(=[O:4])[Cl]>>[N:1][S:2](=[O:3])=[O:4]"),
        substrate_smarts=_AMINE_NUCLEOPHILE,
        block_class="sulfonyl_chloride",
        description=("Sulfonamide formation: the parent's amine is sulfonylated by "
                     "a sulfonyl chloride from the block set, with a base. A "
                     "one-step, near-quantitative reaction, and the sulfonamide is "
                     "a privileged, metabolically robust amide surrogate."),
        reference="Roughley & Jordan 2011 (sulfonamide formation among the top "
                  "heteroatom alkylations/acylations)",
        retro_smarts=("[NX3;!$(N[C]=[O,S,N]):1]-;!@[SX4:2](=[O:3])=[O:4]"
                      ">>[N:1].[S:2](=[O:3])(=[O:4])[Cl]"),
    ),
    ReactionRule(
        name="ester_from_acid",
        smarts=("[C;$(C([#6])=O);!$(C(=O)[O][#6]):1](=[O:2])[OX2H1]."
                "[OX2H1;$(O[CX4;!$(C=O)]),$(Oc):3]>>[C:1](=[O:2])[O:3]"),
        substrate_smarts=_CARBOXYLIC_ACID,
        block_class="alcohol",
        description=("Esterification: the parent's carboxylic acid is esterified "
                     "with an alcohol or phenol from the block set (Fischer, "
                     "Steglich, or alkylation of the carboxylate). Mostly a "
                     "prodrug and permeability move -- the product is "
                     "hydrolytically labile, and that is often the point."),
        reference="Roughley & Jordan 2011",
        retro_smarts=("[C;$(C([#6])=O):1](=[O:2])-;!@[OX2;$(O[CX4]),$(Oc):3]"
                      ">>[C:1](=[O:2])[OX2H1].[O:3]"),
    ),
    ReactionRule(
        name="click_triazole_from_alkyne",
        smarts=("[CX2;H1:1]#[CX2:2].[#7;$([#7]=[N+]=[N-]):3]=[N+:4]=[N-:5]"
                ">>[#6:1]1=[#6:2]-[#7+0:5]=[#7+0:4]-[#7+0:3]-1"),
        substrate_smarts="[CX2;H1]#[CX2]",
        block_class="azide",
        description=("Copper-catalysed azide-alkyne cycloaddition (CuAAC): the "
                     "parent's terminal alkyne and an organic azide give the "
                     "1,4-disubstituted 1,2,3-triazole. Regiochemistry is in the "
                     "template -- the azide's substituted nitrogen becomes N1 and "
                     "the alkyne's substituted carbon becomes C4 -- because that is "
                     "what the copper-catalysed reaction delivers; the thermal "
                     "Huisgen reaction, which gives both regioisomers, is not what "
                     "this rule models. The triazole is also a recognised amide "
                     "bioisostere, which connects this rule to "
                     "``scaffold_ops.peptidomimetic_swap``."),
        reference="Hartenfeller et al. 2011 (Huisgen/CuAAC among the robust "
                  "reactions); Kolb, Finn & Sharpless 2001 (click chemistry)",
        retro_smarts=("[c:1]1[c:2][n:5][n:4][n:3]1>>[CH1:1]#[C:2]."
                      "[N:3]=[N+:4]=[N-:5]"),
    ),
    ReactionRule(
        name="ether_from_alcohol",
        smarts=("[OX2H1;$(Oc),$(O[CX4;!$(C=O)]):1]."
                "[CX4;H2,H3;!$(C[!#6;!#1;!F;!Cl;!Br;!I]):2]-[Cl,Br,I]"
                ">>[O:1][C:2]"),
        substrate_smarts="[OX2H1;$(Oc),$(O[CX4;!$(C=O)])]",
        block_class="alkyl_halide",
        description=("Williamson ether synthesis: the parent's phenol or aliphatic "
                     "alcohol is O-alkylated by an alkyl halide from the block set "
                     "(base, polar aprotic solvent). The cheapest way to cap a "
                     "hydroxyl, and the usual route to an aryl alkyl ether."),
        reference="Roughley & Jordan 2011 (heteroatom alkylation is the single "
                  "largest reaction category)",
        retro_smarts=("[OX2;$(Oc),$(O[CX4;!$(C=O)]):1]-;!@"
                      "[CX4;H2;$(C-[#6]);!$(C-[N,S,F,Cl,Br,I]);!$(C(-[O])-[O]):2]"
                      ">>[O:1].[C:2][Br]"),
    ),
    ReactionRule(
        name="urea_from_amine",
        smarts=(_mapped(_AMINE_NUCLEOPHILE, 1) + "."
                + _mapped(_AMINE_NUCLEOPHILE, 2)
                + ">>[N:1]C(=O)[N:2]"),
        substrate_smarts=_AMINE_NUCLEOPHILE,
        block_class="amine",
        description=("Urea formation: the parent's amine and an amine from the "
                     "block set are joined by a carbonyl, in practice through CDI, "
                     "triphosgene or an isocyanate generated in situ. Written as "
                     "amine + amine rather than amine + isocyanate so that the "
                     "shipped amine blocks serve it; the carbonyl comes from the "
                     "reagent, not from either block, which is why no atom of the "
                     "C=O is mapped from a reactant."),
        reference="Roughley & Jordan 2011 (urea formation among the top acylations)",
        retro_smarts=("[NX3:1]-;!@[CX3:2](=[O:3])-;!@[NX3:4]>>[N:1].[N:4]"),
    ),
    ReactionRule(
        name="buchwald_from_amine",
        smarts=(_mapped(_AMINE_NUCLEOPHILE, 1)
                + ".[c:2]-[Cl,Br,I]>>[N:1]-[c:2]"),
        substrate_smarts=_AMINE_NUCLEOPHILE,
        block_class="aryl_halide",
        description=("Buchwald-Hartwig amination, parent as the amine: the "
                     "parent's amine is arylated by an aryl or heteroaryl halide "
                     "from the block set. The direction that caps a basic amine "
                     "with an aromatic ring, and the one that makes the aryl "
                     "halide blocks reachable -- a block class no rule consumes is "
                     "dead data in exactly the way a template that never fires is "
                     "dead code."),
        reference="Roughley & Jordan 2011; Brown & Bostrom 2016",
        retro_smarts=("[NX3;!$(N[C,S]=[O,S,N]);!$(N[!#6;!#1]):1]-;!@[c:2]"
                      ">>[N:1].[c:2]-[Br]"),
    ),
    ReactionRule(
        name="sonogashira_coupling",
        smarts="[c:1]-[Cl,Br,I].[CX2;H1:2]#[CX2:3]>>[c:1]-[C:2]#[C:3]",
        substrate_smarts="[c]-[Cl,Br,I]",
        block_class="terminal_alkyne",
        description=("Sonogashira coupling: the parent's aryl halide is coupled "
                     "with a terminal alkyne under Pd/Cu catalysis, giving an aryl "
                     "alkyne. The standard way to install a rigid linear spacer, "
                     "and the rule that consumes the terminal-alkyne blocks."),
        reference="Roughley & Jordan 2011 (Sonogashira among the top C-C bond "
                  "formations after Suzuki)",
        retro_smarts=("[c:1]-;!@[CX2:2]#[CX2:3]>>[c:1]-[Br].[CH1:2]#[C:3]"),
    ),
]

#: The shipped rules keyed by name, rebuilt by :func:`reaction_rules` whenever
#: the list changed, so appending to :data:`REACTION_RULES` is enough to make a
#: new rule visible to ``rule_names=``.
REACTION_RULES_BY_NAME: Dict[str, ReactionRule] = {
    rule.name: rule for rule in REACTION_RULES
}


# ---------------------------------------------------------------------------
# Low-level RDKit helpers
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _rdkit_quiet() -> Iterator[None]:
    """
    Silences RDKit's own logging for the duration of a block.

    Failed sanitizations are an ordinary outcome here and RDKit reports each one
    on stderr, which would drown a GA run. The exact previous state of every
    ``rdApp`` stream is captured from ``rdBase.LogStatus()`` and restored stream
    by stream on exit, so an operator call is neutral: importing this module
    never silences RDKit globally, and restoring never switches on a stream
    (``rdApp.debug``, ``rdApp.info``) that the caller had deliberately left off.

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


@functools.lru_cache(maxsize=512)
def _pattern(smarts: str):
    """
    Builds and caches a substructure query from its SMARTS.

    Args:
        smarts (str): The query SMARTS.

    Returns:
        Optional[Chem.Mol]: The compiled query, or None if it does not compile.
    """
    if Chem is None:
        return None
    try:
        with _rdkit_quiet():
            return Chem.MolFromSmarts(smarts)
    except Exception as exc:  # pragma: no cover - only for a malformed pattern
        logger.debug("SMARTS %r did not compile: %s", smarts, exc)
        return None


def _parse(smiles: str):
    """
    Parses a SMILES string into an RDKit molecule.

    Args:
        smiles (str): The SMILES to parse.

    Returns:
        Optional[Chem.Mol]: The molecule, or None if the input is empty, not a
            string, not parseable, or RDKit is unavailable.
    """
    if Chem is None or not smiles or not isinstance(smiles, str):
        return None
    try:
        with _rdkit_quiet():
            return Chem.MolFromSmiles(smiles)
    except Exception as exc:
        logger.debug("SMILES %r could not be parsed: %s", smiles, exc)
        return None


def _relax_implicit_hydrogens(mol) -> None:
    """
    Lets atoms that lost a neighbour take a hydrogen back.

    An atom written as ``N(C)(C)C`` carries the "no implicit hydrogens" flag.
    When a retro template removes one of its neighbours, that flag survives into
    the product and leaves an unfillable free valence, so the fragment cannot be
    sanitized and the whole cleavage is lost. Clearing the flag on atoms that
    carry no *explicit* hydrogen restores RDKit's normal valence-derived
    hydrogen count; ``[nH]`` and friends are left alone.

    Args:
        mol (Chem.Mol): The product, modified in place.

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
    Sanitizes one reaction product and returns its canonical SMILES.

    This is the single gate every product passes through: a product is rejected
    when it does not sanitize, carries a dummy atom, or is not a single
    connected fragment. A GA pool must never contain a salt, a mixture or a
    dangling attachment point.

    Args:
        mol (Chem.Mol): The raw product.

    Returns:
        Optional[str]: Canonical SMILES, or None if the product is rejected.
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


def _size_ok(smiles: str, min_heavy_atoms: int, max_heavy_atoms: int) -> bool:
    """
    Checks a product against the heavy-atom size guards.

    Args:
        smiles (str): Canonical SMILES of the product.
        min_heavy_atoms (int): Inclusive lower bound.
        max_heavy_atoms (int): Inclusive upper bound.

    Returns:
        bool: True if the product is within bounds.
    """
    mol = _parse(smiles)
    if mol is None:
        return False
    return min_heavy_atoms <= mol.GetNumHeavyAtoms() <= max_heavy_atoms


def _has_group(mol, smarts: str) -> bool:
    """
    Reports whether a molecule carries a functional group.

    Args:
        mol (Chem.Mol): The molecule to inspect.
        smarts (str): The group's SMARTS.

    Returns:
        bool: True if the pattern matches at least once.
    """
    query = _pattern(smarts)
    if mol is None or query is None:
        return False
    try:
        with _rdkit_quiet():
            return mol.HasSubstructMatch(query)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Table introspection and user-supplied block sets
# ---------------------------------------------------------------------------

def reaction_rules(rule_names: Optional[Sequence[str]] = None,
                   rules: Optional[Sequence[ReactionRule]] = None
                   ) -> List[ReactionRule]:
    """
    Resolves a rule selection against the shipped table.

    Args:
        rule_names (Optional[Sequence[str]]): Names to keep, in the table's
            order. None keeps every rule.
        rules (Optional[Sequence[ReactionRule]]): The table to select from.
            Defaults to :data:`REACTION_RULES`, so a user who appended a rule to
            that list sees it here.

    Returns:
        List[ReactionRule]: The selected rules.

    Raises:
        KeyError: If a requested name is not in the table. That is a
            configuration error, not a chemistry failure, so it raises instead
            of silently returning fewer rules.
    """
    table = list(REACTION_RULES if rules is None else rules)
    if rule_names is None:
        return table
    by_name = {rule.name: rule for rule in table}
    missing = [name for name in rule_names if name not in by_name]
    if missing:
        raise KeyError(f"Unknown reaction rule(s): {missing}. "
                       f"Available: {sorted(by_name)}")
    wanted = set(rule_names)
    return [rule for rule in table if rule.name in wanted]


def block_class_of(smiles: str) -> Tuple[str, ...]:
    """
    Reports which building-block classes a SMILES satisfies.

    A reagent can belong to several classes -- 2-azidoethanol is both an azide
    and an alcohol -- which is chemistry, not an error, so every matching class
    is returned.

    Args:
        smiles (str): The reagent's SMILES.

    Returns:
        Tuple[str, ...]: The matching class names, sorted. Empty for an
            unparseable SMILES or a reagent of no known class.
    """
    mol = _parse(smiles)
    if mol is None:
        return ()
    return tuple(sorted(name for name, smarts in BLOCK_CLASS_PATTERNS.items()
                        if _has_group(mol, smarts)))


def blocks_by_class(blocks: Optional[Sequence[BuildingBlock]] = None
                    ) -> Dict[str, Tuple[BuildingBlock, ...]]:
    """
    Groups a block set by declared class.

    Args:
        blocks (Optional[Sequence[BuildingBlock]]): The set to group. Defaults
            to :data:`DEFAULT_BUILDING_BLOCKS`.

    Returns:
        Dict[str, Tuple[BuildingBlock, ...]]: Class name to the blocks declaring
            it, in table order.
    """
    table = DEFAULT_BUILDING_BLOCKS if blocks is None else blocks
    grouped: Dict[str, List[BuildingBlock]] = {}
    for block in table:
        grouped.setdefault(block.block_class, []).append(block)
    return {key: tuple(value) for key, value in grouped.items()}


def blocks_for_class(block_class: str,
                     blocks: Optional[Sequence[BuildingBlock]] = None
                     ) -> Tuple[BuildingBlock, ...]:
    """
    Returns the blocks of one class.

    Args:
        block_class (str): The class to select.
        blocks (Optional[Sequence[BuildingBlock]]): The set to select from.
            Defaults to :data:`DEFAULT_BUILDING_BLOCKS`.

    Returns:
        Tuple[BuildingBlock, ...]: The matching blocks, possibly empty.
    """
    return blocks_by_class(blocks).get(block_class, ())


def load_building_blocks(path: str,
                         block_class: Optional[str] = None,
                         validate: bool = True) -> List[BuildingBlock]:
    """
    Loads a user's own building blocks from a file.

    **This is the supported path for real work**, because
    :data:`DEFAULT_BUILDING_BLOCKS` is a 67-compound starting set and not a
    catalogue. Two formats are accepted, chosen by extension:

    * ``.csv`` / ``.tsv``: a header row naming at least ``smiles``, plus
      optional ``name`` and ``block_class`` columns. Column order is free and
      header names are matched case-insensitively.
    * anything else (``.smi``, ``.txt``): one block per line, whitespace
      separated, ``SMILES [name]``, with ``#`` comments and blank lines
      skipped. ``block_class`` must then come from the argument or be inferred.

    A row with no ``block_class`` is classified by :func:`block_class_of`; a
    reagent of several classes is ambiguous and must declare one.

    Args:
        path (str): Path to the file.
        block_class (Optional[str]): Class assigned to every row that does not
            declare one. None means "infer, and refuse the ambiguous".
        validate (bool): Whether each row's SMILES must parse *and* actually
            carry the functional group its class claims. Keep this on: a block
            that does not match its class simply never reacts, which is a silent
            failure a GA run will not report.

    Returns:
        List[BuildingBlock]: The loaded blocks, SMILES canonicalized.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the file is empty, a CSV has no ``smiles`` column, or a
            row is malformed. The message names the **line number** and what is
            wrong with it, because a 50 000-line vendor export is not something
            a user can bisect by hand.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Building-block file not found: {path!r}. Expected a CSV/TSV with a "
            "'smiles' column, or a whitespace-separated .smi file."
        )
    if block_class is not None and block_class not in BLOCK_CLASS_PATTERNS:
        raise ValueError(
            f"Unknown block_class {block_class!r}. Known classes: "
            f"{list(BLOCK_CLASSES)}. Add a SMARTS to BLOCK_CLASS_PATTERNS to "
            "introduce a new one."
        )

    extension = os.path.splitext(path)[1].lower()
    rows: List[Tuple[int, str, str, Optional[str]]] = []  # line, smiles, name, class

    with open(path, "r", encoding="utf-8", newline="") as handle:
        if extension in (".csv", ".tsv"):
            delimiter = "\t" if extension == ".tsv" else ","
            reader = csv.reader(handle, delimiter=delimiter)
            try:
                header = next(reader)
            except StopIteration:
                raise ValueError(f"Building-block file {path!r} is empty.") from None
            columns = {name.strip().lower(): index
                       for index, name in enumerate(header)}
            if "smiles" not in columns:
                raise ValueError(
                    f"Building-block file {path!r} has no 'smiles' column; its "
                    f"header is {header!r}. Expected columns: smiles, and "
                    "optionally name and block_class."
                )
            for line_number, record in enumerate(reader, start=2):
                if not record or all(not cell.strip() for cell in record):
                    continue
                if len(record) <= columns["smiles"]:
                    raise ValueError(
                        f"{path!r}, line {line_number}: row has {len(record)} "
                        f"field(s) but the 'smiles' column is number "
                        f"{columns['smiles'] + 1}."
                    )
                smiles = record[columns["smiles"]].strip()
                name = (record[columns["name"]].strip()
                        if "name" in columns and len(record) > columns["name"]
                        else "")
                declared = (record[columns["block_class"]].strip() or None
                            if "block_class" in columns
                            and len(record) > columns["block_class"] else None)
                rows.append((line_number, smiles, name, declared))
        else:
            for line_number, line in enumerate(handle, start=1):
                text = line.split("#", 1)[0].strip()
                if not text:
                    continue
                fields = text.split()
                smiles = fields[0]
                name = fields[1] if len(fields) > 1 else ""
                rows.append((line_number, smiles, name, None))

    if not rows:
        raise ValueError(
            f"Building-block file {path!r} contains no usable rows (only blank "
            "lines, comments or a header)."
        )

    loaded: List[BuildingBlock] = []
    for line_number, smiles, name, declared in rows:
        if not smiles:
            raise ValueError(f"{path!r}, line {line_number}: empty SMILES field.")
        mol = _parse(smiles)
        if mol is None:
            raise ValueError(
                f"{path!r}, line {line_number}: {smiles!r} is not a valid SMILES."
            )
        canonical = Chem.MolToSmiles(mol, canonical=True)
        chosen = declared or block_class
        if chosen is None:
            inferred = block_class_of(canonical)
            if not inferred:
                raise ValueError(
                    f"{path!r}, line {line_number}: {smiles!r} carries none of the "
                    f"known building-block groups {list(BLOCK_CLASSES)}; declare a "
                    "'block_class' column, pass block_class=, or drop the row."
                )
            if len(inferred) > 1:
                raise ValueError(
                    f"{path!r}, line {line_number}: {smiles!r} matches several "
                    f"block classes {list(inferred)}; declare which one is meant "
                    "in a 'block_class' column or with block_class=."
                )
            chosen = inferred[0]
        elif chosen not in BLOCK_CLASS_PATTERNS:
            raise ValueError(
                f"{path!r}, line {line_number}: unknown block_class {chosen!r}. "
                f"Known classes: {list(BLOCK_CLASSES)}."
            )
        if validate and not _has_group(mol, BLOCK_CLASS_PATTERNS[chosen]):
            raise ValueError(
                f"{path!r}, line {line_number}: {smiles!r} does not match the "
                f"SMARTS of its declared class {chosen!r} "
                f"({BLOCK_CLASS_PATTERNS[chosen]!r}); it would never react. Fix "
                "the class, or pass validate=False to load it anyway."
            )
        loaded.append(BuildingBlock(name=name or canonical, smiles=canonical,
                                    block_class=chosen))
    logger.debug("Loaded %d building block(s) from %r.", len(loaded), path)
    return loaded


def compatible_rules(smiles: str,
                     rule_names: Optional[Sequence[str]] = None,
                     rules: Optional[Sequence[ReactionRule]] = None,
                     blocks: Optional[Sequence[BuildingBlock]] = None
                     ) -> List[ReactionRule]:
    """
    Lists the rules a molecule can actually enter.

    A rule is compatible when the molecule carries its ``substrate_smarts`` and
    the block set contains at least one block of its ``block_class``: a rule
    with no block to react with is not applicable, however well it matches.

    Args:
        smiles (str): The parent's SMILES.
        rule_names (Optional[Sequence[str]]): Restrict to these rule names.
        rules (Optional[Sequence[ReactionRule]]): Table to select from.
        blocks (Optional[Sequence[BuildingBlock]]): Block set to require a
            partner from. Defaults to :data:`DEFAULT_BUILDING_BLOCKS`.

    Returns:
        List[ReactionRule]: The applicable rules, in table order, possibly
            empty -- which is the ordinary answer for methane.

    Raises:
        KeyError: If ``rule_names`` names a rule that is not in the table.
    """
    mol = _parse(smiles)
    if mol is None:
        return []
    available = blocks_by_class(blocks)
    return [rule for rule in reaction_rules(rule_names, rules)
            if available.get(rule.block_class)
            and _has_group(mol, rule.substrate_smarts)]


# ---------------------------------------------------------------------------
# Route provenance
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class RouteRecord:
    """
    One recorded synthetic step: "this product came from this core plus this
    block through this reaction".

    This is deliberately a *step*, not a tree. See the module docstring for why
    v1 records one step per generation rather than a route, and what that
    costs.

    Attributes:
        product_smiles (str): Canonical SMILES of the product.
        rule_name (str): Name of the :class:`ReactionRule` that was applied.
        core_smiles (str): Canonical SMILES of the molecule that entered the
            reaction as the first reactant.
        block_smiles (str): Canonical SMILES of the building block consumed.
        block_name (str): Human-readable name of the block, or its SMILES when
            the block came from a nameless file row.
        recovered (bool): False when the record was written by the forward
            operator that made the product, True when it was re-derived by
            :func:`recover_routes` from the product alone. A recovered route is
            a *plausible* route, not the one that was actually run.
    """

    product_smiles: str
    rule_name: str
    core_smiles: str
    block_smiles: str
    block_name: str = ""
    recovered: bool = False

    def as_dict(self) -> Dict[str, Any]:
        """
        Returns the record as a plain dictionary, for provenance payloads.

        Returns:
            Dict[str, Any]: The record's fields, JSON- and Parquet-friendly.
        """
        return dataclasses.asdict(self)


#: Maximum number of routes kept in :data:`ROUTE_CACHE`. A GA run generates
#: hundreds of thousands of molecules; an unbounded provenance cache is a slow
#: memory leak, so the oldest entries are evicted.
ROUTE_CACHE_MAX_ENTRIES: int = 20_000

#: Process-local memo of the last route that produced each canonical SMILES.
#:
#: This exists because ``Molecule``'s state is a bare SMILES string and cannot
#: carry a route (see the module docstring). It is **not** persistent: it is not
#: serialized with a pool, it does not survive a restart, and a worker process
#: has its own. :func:`route_mutate` falls back to :func:`recover_routes` when a
#: parent is not in it, which is the ordinary case for an individual that did
#: not come from this module.
ROUTE_CACHE: "OrderedDict[str, RouteRecord]" = OrderedDict()


def record_route(record: RouteRecord) -> None:
    """
    Memoises one route in :data:`ROUTE_CACHE`.

    Args:
        record (RouteRecord): The route to remember, keyed by its product.

    Returns:
        None
    """
    if not record.product_smiles:
        return
    ROUTE_CACHE[record.product_smiles] = record
    ROUTE_CACHE.move_to_end(record.product_smiles)
    while len(ROUTE_CACHE) > ROUTE_CACHE_MAX_ENTRIES:
        ROUTE_CACHE.popitem(last=False)


def lookup_route(smiles: str) -> Optional[RouteRecord]:
    """
    Returns the memoised route for a product, if this process made it.

    Args:
        smiles (str): Canonical SMILES of the product.

    Returns:
        Optional[RouteRecord]: The route, or None if unknown.
    """
    return ROUTE_CACHE.get(smiles)


def clear_route_cache() -> None:
    """
    Empties :data:`ROUTE_CACHE`.

    Returns:
        None
    """
    ROUTE_CACHE.clear()


def route_cache_info() -> Dict[str, int]:
    """
    Describes the route cache, for tests and for debugging a run.

    Returns:
        Dict[str, int]: ``size`` and ``max_entries``.
    """
    return {"size": len(ROUTE_CACHE), "max_entries": ROUTE_CACHE_MAX_ENTRIES}


def recover_routes(smiles: str,
                   rule_names: Optional[Sequence[str]] = None,
                   rules: Optional[Sequence[ReactionRule]] = None,
                   max_routes: int = 8) -> List[RouteRecord]:
    """
    Re-derives candidate routes to a molecule by retro-matching the table.

    Each rule carrying a ``retro_smarts`` is run backwards on the molecule: the
    template cleaves the bond that rule forms and returns the core with its
    original functional group restored, plus the block that was installed. A
    hit means "this rule, with this core and this block, would have made this
    molecule" -- which is enough for :func:`route_mutate` to swap either and
    re-enumerate.

    This is a single-step retro-match against the thirteen templates that
    carry a ``retro_smarts`` -- of fourteen in the table -- **not
    retrosynthesis**: it does not score routes, does not check the core against
    any catalogue, does not recurse, and has no model of what is buyable. A
    recovered route is marked ``recovered=True`` for exactly that reason.

    Args:
        smiles (str): The molecule to take apart.
        rule_names (Optional[Sequence[str]]): Restrict to these rules.
        rules (Optional[Sequence[ReactionRule]]): Table to use.
        max_routes (int): Stop after this many distinct routes. Enumerating
            every amide of a polyamide is pointless work.

    Returns:
        List[RouteRecord]: Distinct candidate routes, in table order, possibly
            empty. Empty is the ordinary answer for a molecule whose bonds none
            of the templates form.

    Raises:
        KeyError: If ``rule_names`` names a rule that is not in the table.
    """
    parent = _parse(smiles)
    if parent is None:
        return []
    found: List[RouteRecord] = []
    seen: set = set()
    for rule in reaction_rules(rule_names, rules):
        if not rule.retro_smarts:
            continue
        reaction = _reaction(rule.retro_smarts)
        if reaction is None:
            continue
        try:
            with _rdkit_quiet():
                product_sets = reaction.RunReactants((parent,))
        except Exception as exc:
            logger.debug("Retro rule %r failed on %r: %s", rule.name, smiles, exc)
            continue
        for product_set in product_sets:
            if len(product_set) != 2:
                continue
            core = _product_smiles(product_set[0])
            block = _product_smiles(product_set[1])
            if not core or not block:
                continue
            if not _has_group(_parse(core), rule.substrate_smarts):
                continue
            if not _has_group(_parse(block), BLOCK_CLASS_PATTERNS[rule.block_class]):
                continue
            key = (rule.name, core, block)
            if key in seen:
                continue
            seen.add(key)
            found.append(RouteRecord(product_smiles=smiles, rule_name=rule.name,
                                     core_smiles=core, block_smiles=block,
                                     block_name=block, recovered=True))
            if len(found) >= max_routes:
                return found
    return found


# ---------------------------------------------------------------------------
# Layer 1 - the reaction engine and the two operators
# ---------------------------------------------------------------------------

def _enumerate(core_smiles: str, rule: ReactionRule, block_smiles: str
               ) -> List[str]:
    """
    Runs one (core, rule, block) triple and returns its accepted products.

    Args:
        core_smiles (str): The molecule entering as the first reactant.
        rule (ReactionRule): The rule to apply.
        block_smiles (str): The building block, the second reactant.

    Returns:
        List[str]: Canonical SMILES of the sanitized products, deduplicated and
            in RDKit's enumeration order, possibly empty.
    """
    reaction = _reaction(rule.smarts)
    core = _parse(core_smiles)
    block = _parse(block_smiles)
    if reaction is None or core is None or block is None:
        return []
    try:
        with _rdkit_quiet():
            product_sets = reaction.RunReactants((core, block))
    except Exception as exc:
        logger.debug("Rule %r failed on %r + %r: %s",
                     rule.name, core_smiles, block_smiles, exc)
        return []
    products: List[str] = []
    seen: set = set()
    for product_set in product_sets:
        for product in product_set:
            smiles = _product_smiles(product)
            if smiles and smiles not in seen:
                seen.add(smiles)
                products.append(smiles)
    return products


def apply_reaction(smiles: str,
                   rule: Any,
                   block: Any,
                   exclude: Sequence[str] = (),
                   **params) -> List[str]:
    """
    Applies one named reaction to one molecule with one building block.

    The deterministic, fully specified entry point: no randomness, no selection.
    It is what the operators call once a (rule, block) pair has been drawn, and
    it is the function to use directly when enumerating a library rather than
    running a GA.

    Args:
        smiles (str): The parent molecule, the reaction's first reactant.
        rule (Union[str, ReactionRule]): The rule, or its name.
        block (Union[str, BuildingBlock]): The building block, or its SMILES.
        exclude (Sequence[str]): Canonical SMILES that must not be returned. The
            parent is always excluded in addition to these.
        **params: ``min_heavy_atoms`` (default 8), ``max_heavy_atoms``
            (default 40) and ``max_products`` (default 1, 0 or less meaning "no
            limit") guards.

    Returns:
        List[str]: Canonical, deduplicated, single-fragment products within the
            size guards and different from the parent. Possibly empty, which is
            the ordinary outcome when the rule does not match.

    Raises:
        KeyError: If ``rule`` names a rule that is not in the table.
    """
    if isinstance(rule, str):
        rule = reaction_rules([rule])[0]
    block_smiles = block.smiles if isinstance(block, BuildingBlock) else block
    if not smiles or not block_smiles:
        return []

    min_heavy = int(params.get("min_heavy_atoms", DEFAULT_MIN_HEAVY_ATOMS))
    max_heavy = int(params.get("max_heavy_atoms", DEFAULT_MAX_HEAVY_ATOMS))
    max_products = int(params.get("max_products", DEFAULT_MAX_PRODUCTS))

    parent = _parse(smiles)
    parent_canonical = (Chem.MolToSmiles(parent, canonical=True)
                        if parent is not None else smiles)
    excluded = set(exclude) | {parent_canonical, smiles}

    kept: List[str] = []
    for product in _enumerate(smiles, rule, block_smiles):
        if product in excluded or product in kept:
            continue
        if not _size_ok(product, min_heavy, max_heavy):
            continue
        kept.append(product)
        if 0 < max_products <= len(kept):
            break
    return kept


def _draw_order(rng: np.random.Generator, count: int) -> List[int]:
    """
    Returns the indices 0..count-1 in an order drawn from the generator.

    Args:
        rng (numpy.random.Generator): The run's generator.
        count (int): Number of items to order.

    Returns:
        List[int]: A permutation of ``range(count)``.
    """
    if count <= 0:
        return []
    return [int(index) for index in rng.permutation(count)]


def _resolve_blocks(params: Dict[str, Any]) -> List[BuildingBlock]:
    """
    Resolves the ``blocks`` / ``block_names`` parameters to a block set.

    Args:
        params (Dict[str, Any]): The operator's parameters; ``blocks`` and
            ``block_names`` are consumed from it.

    Returns:
        List[BuildingBlock]: The block set to draw from.

    Raises:
        KeyError: If ``block_names`` names a block that is not in the set.
    """
    blocks = list(params.pop("blocks", None) or DEFAULT_BUILDING_BLOCKS)
    names = params.pop("block_names", None)
    if names is None:
        return blocks
    by_name = {block.name: block for block in blocks}
    missing = [name for name in names if name not in by_name]
    if missing:
        raise KeyError(f"Unknown building block(s): {missing}. "
                       f"{len(by_name)} block(s) available.")
    wanted = set(names)
    return [block for block in blocks if block.name in wanted]


def reaction_decorate(smiles: str, rng: np.random.Generator,
                      **params) -> List[str]:
    """
    Elaborates the parent through one robust reaction with one building block.

    This is the decoration / elaboration move: the parent keeps everything it
    has and gains a group that a named reaction installs at a functional group
    the parent actually carries. Compared with a graph edit, the product is one
    *documented reaction* away from its parent and from a common reagent, which
    is the whole claim of this module.

    How a move is drawn, all of it from ``rng``: the compatible rules are
    shuffled; for each rule in turn, the blocks of its class are shuffled; pairs
    are tried until ``max_products`` products have been accepted or ``n_tries``
    pairs have been attempted. Products are canonicalized, deduplicated,
    required to be one fragment, to satisfy the size guards and to differ from
    the parent. Every accepted product is recorded in :data:`ROUTE_CACHE`.

    Args:
        smiles (str): The parent molecule's SMILES.
        rng (numpy.random.Generator): Generator for every stochastic choice.
        **params: Optional keyword parameters:

            * ``rule_names`` (Sequence[str]): Restrict to these rules.
            * ``rules`` (Sequence[ReactionRule]): Replace the rule table.
            * ``blocks`` (Sequence[BuildingBlock]): Replace the block set, e.g.
              with the output of :func:`load_building_blocks`.
            * ``block_names`` (Sequence[str]): Restrict to these blocks.
            * ``max_products`` (int): Products to return. Default 1.
            * ``min_heavy_atoms`` / ``max_heavy_atoms`` (int): Size guards,
              default 8 and 40. A decoration grows the molecule, so the upper
              guard is the one that bites.
            * ``n_tries`` (int): Maximum (rule, block) pairs to attempt.
              Default 24.

    Returns:
        List[str]: Canonical SMILES of the products, possibly empty. Empty is
            the ordinary outcome for a parent with no compatible functional
            group -- benzene, methane, an invalid or empty SMILES.

    Raises:
        KeyError: If ``rule_names`` or ``block_names`` names something that is
            not in the table. That is a configuration error, not a chemistry
            failure.
    """
    params = dict(params)
    rule_names = params.pop("rule_names", None)
    rules = params.pop("rules", None)
    blocks = _resolve_blocks(params)
    max_products = int(params.pop("max_products", DEFAULT_MAX_PRODUCTS))
    n_tries = max(1, int(params.pop("n_tries", 24)))
    guards = {
        "min_heavy_atoms": int(params.pop("min_heavy_atoms",
                                          DEFAULT_MIN_HEAVY_ATOMS)),
        "max_heavy_atoms": int(params.pop("max_heavy_atoms",
                                          DEFAULT_MAX_HEAVY_ATOMS)),
        "max_products": 0,
    }

    applicable = compatible_rules(smiles, rule_names=rule_names, rules=rules,
                                  blocks=blocks)
    if not applicable:
        logger.debug("No compatible reaction for %r.", smiles)
        return []

    grouped = blocks_by_class(blocks)
    kept: List[str] = []
    attempts = 0
    for rule_index in _draw_order(rng, len(applicable)):
        rule = applicable[rule_index]
        candidates = grouped.get(rule.block_class, ())
        for block_index in _draw_order(rng, len(candidates)):
            if attempts >= n_tries or len(kept) >= max_products:
                break
            block = candidates[block_index]
            attempts += 1
            products = apply_reaction(smiles, rule, block, exclude=kept, **guards)
            for product in products:
                if product in kept:
                    continue
                kept.append(product)
                record_route(RouteRecord(product_smiles=product,
                                         rule_name=rule.name,
                                         core_smiles=smiles,
                                         block_smiles=block.smiles,
                                         block_name=block.name))
                if len(kept) >= max_products:
                    break
        if attempts >= n_tries or len(kept) >= max_products:
            break
    logger.debug("reaction_decorate: %d product(s) from %d attempt(s) on %r.",
                 len(kept), attempts, smiles)
    return kept[:max_products]


def route_mutate(smiles: str, rng: np.random.Generator, **params) -> List[str]:
    """
    Mutates the *route* to the parent: swap its block, or swap its reaction.

    This is the move that makes a synthesis, rather than a graph, the thing
    being evolved. The parent's last synthetic step is obtained from
    :data:`ROUTE_CACHE` (if this process made it) or re-derived by
    :func:`recover_routes` (if not), giving a (core, rule, block) triple. One
    of two mutations is then drawn and the step is re-run:

    * ``swap_block`` -- keep the core and the reaction, react with a *different*
      block of the same class. The analogue of a side-chain scan, and the move a
      chemist can run in the same plate.
    * ``swap_reaction`` -- keep the core, apply a *different* rule that the core
      is compatible with, with a block of that rule's class. A different bond
      type at the same handle.

    Because the product is re-enumerated from the core rather than edited, it is
    again exactly one documented reaction away from a purchasable-class reagent.

    Args:
        smiles (str): The parent molecule's SMILES.
        rng (numpy.random.Generator): Generator for every stochastic choice,
            including which of the two mutations is drawn.
        **params: Optional keyword parameters:

            * ``mode`` (str): ``"swap_block"``, ``"swap_reaction"`` or
              ``"any"`` (default: draw one).
            * ``allow_recovered`` (bool): Whether a route re-derived by
              :func:`recover_routes` may be used when the parent is not in the
              cache. Default True. Pass False to restrict the operator to
              molecules this module actually built, which is the stricter and
              more honest setting for a provenance audit.
            * ``rule_names`` / ``rules`` / ``blocks`` / ``block_names``: as in
              :func:`reaction_decorate`.
            * ``max_products``, ``min_heavy_atoms``, ``max_heavy_atoms``,
              ``n_tries``: as in :func:`reaction_decorate`.

    Returns:
        List[str]: Canonical SMILES of the re-enumerated products, possibly
            empty. Empty is the ordinary outcome when no route to the parent is
            known *and* none can be recovered -- there is then nothing to
            mutate, and this operator deliberately does **not** silently fall
            back to decoration, so that a run's logs distinguish "the route was
            mutated" from "the molecule was grown".

    Raises:
        KeyError: If a rule or block name is unknown, or ``mode`` is not one of
            the three accepted values.
    """
    params = dict(params)
    mode = str(params.pop("mode", "any"))
    if mode not in ("any", "swap_block", "swap_reaction"):
        raise KeyError(f"Unknown route mutation mode {mode!r}; expected "
                       "'any', 'swap_block' or 'swap_reaction'.")
    allow_recovered = bool(params.pop("allow_recovered", True))
    rule_names = params.pop("rule_names", None)
    rules = params.pop("rules", None)
    blocks = _resolve_blocks(params)
    max_products = int(params.pop("max_products", DEFAULT_MAX_PRODUCTS))
    n_tries = max(1, int(params.pop("n_tries", 24)))
    guards = {
        "min_heavy_atoms": int(params.pop("min_heavy_atoms",
                                          DEFAULT_MIN_HEAVY_ATOMS)),
        "max_heavy_atoms": int(params.pop("max_heavy_atoms",
                                          DEFAULT_MAX_HEAVY_ATOMS)),
        "max_products": 0,
    }

    if not smiles:
        return []
    record = lookup_route(smiles)
    if record is None:
        if not allow_recovered:
            logger.debug("No recorded route for %r and recovery disabled.", smiles)
            return []
        candidates = recover_routes(smiles, rule_names=rule_names, rules=rules)
        if not candidates:
            logger.debug("No route to %r could be recovered.", smiles)
            return []
        record = candidates[int(rng.integers(len(candidates)))]

    try:
        rule = reaction_rules([record.rule_name], rules)[0]
    except KeyError:
        logger.debug("Recorded rule %r is no longer in the table.",
                     record.rule_name)
        return []

    if mode == "any":
        mode = "swap_block" if rng.random() < 0.5 else "swap_reaction"

    grouped = blocks_by_class(blocks)
    if mode == "swap_block":
        pairs = [(rule, block) for block in grouped.get(rule.block_class, ())
                 if block.smiles != record.block_smiles]
    else:
        alternatives = [other for other in compatible_rules(
            record.core_smiles, rule_names=rule_names, rules=rules, blocks=blocks)
            if other.name != rule.name]
        pairs = [(other, block) for other in alternatives
                 for block in grouped.get(other.block_class, ())]
    if not pairs:
        logger.debug("No alternative %s for %r.", mode, smiles)
        return []

    kept: List[str] = []
    attempts = 0
    for index in _draw_order(rng, len(pairs)):
        if attempts >= n_tries or len(kept) >= max_products:
            break
        new_rule, new_block = pairs[index]
        attempts += 1
        products = apply_reaction(record.core_smiles, new_rule, new_block,
                                  exclude=kept + [smiles], **guards)
        for product in products:
            if product in kept or product == smiles:
                continue
            kept.append(product)
            record_route(RouteRecord(product_smiles=product,
                                     rule_name=new_rule.name,
                                     core_smiles=record.core_smiles,
                                     block_smiles=new_block.smiles,
                                     block_name=new_block.name))
            if len(kept) >= max_products:
                break
    logger.debug("route_mutate(%s): %d product(s) from %d attempt(s) on %r.",
                 mode, len(kept), attempts, smiles)
    return kept[:max_products]


# ---------------------------------------------------------------------------
# Layer 2 - Operator classes and registration
# ---------------------------------------------------------------------------

class _ReactionMutator(Mutator):
    """
    Shared plumbing for the two reaction-based ``Mutator`` wrappers.

    The wrapped functions work on SMILES; this lifts them to ``Molecule``
    objects, which is what the round pipeline and the registry expect. The
    ``apply_mutations`` adapter is inherited from
    :class:`pepflex.core.operators.Mutator` -- ``individual_cls`` is what lets
    that chemistry-agnostic base rebuild a ``Molecule`` from a bare SMILES
    state, so no wrapper is needed to drive a ``RoundProcessor``.

    Attributes:
        name (str): The registry key, set by each subclass.
        default_params (dict): Parameters merged into every call and overridden
            by call-time parameters.
        rng (Optional[numpy.random.Generator]): Generator used by
            ``apply_mutations``, which the round processor calls without one.

    Class Attributes:
        individual_cls (type): ``Molecule``.
        state_function (Callable): The wrapped ``(smiles, rng, **params) ->
            List[str]`` function.
    """

    individual_cls = Molecule
    state_function: Any = None
    history_kind: str = "reaction_mutation"

    def __init__(self, name: Optional[str] = None,
                 rng: Optional[np.random.Generator] = None, **default_params):
        """
        Initializes the wrapper.

        Args:
            name (Optional[str]): Registry key. Defaults to the class attribute.
            rng (Optional[numpy.random.Generator]): Generator used only by
                ``apply_mutations``. Pass a seeded generator to make a round
                reproducible.
            **default_params: Parameters applied to every call.
        """
        super().__init__(name=name or type(self).name)
        self.rng = rng
        self.default_params = dict(default_params)

    def __call__(self, individual: Molecule, rng: np.random.Generator,
                 **params) -> List[Molecule]:
        """
        Applies the operator to one molecule.

        Args:
            individual (Molecule): The parent, treated as read-only.
            rng (numpy.random.Generator): Generator for every stochastic choice.
            **params: Forwarded to the wrapped function, overriding this
                instance's defaults.

        Returns:
            List[Molecule]: The children, possibly empty. Each carries the
                route that produced it in ``source_generation_params`` and in a
                history entry, which is where the route lives given that the
                state cannot hold it.
        """
        merged = {**self.default_params, **params}
        function = type(self).state_function
        children: List[Molecule] = []
        for state in function(individual.get_state(), rng, **merged):
            route = lookup_route(state)
            payload: Dict[str, Any] = {
                "type": "mutation",
                "operator": self.name,
                "parent_id": individual.individual_id,
            }
            if route is not None:
                payload["route"] = route.as_dict()
            child = Molecule.from_state(state, source_generation_params=payload)
            child.add_history_entry(self.history_kind, {
                "operator": self.name,
                "parent_id": individual.individual_id,
                "parent_smiles": individual.get_state(),
                "route": route.as_dict() if route is not None else None,
            })
            children.append(child)
        return children


class ReactionDecorator(_ReactionMutator):
    """
    ``Mutator`` wrapper around :func:`reaction_decorate`.

    Registered as ``"reaction_decorate"`` in
    :data:`pepflex.core.operators.OPERATOR_REGISTRY`.
    """

    name = "reaction_decorate"
    state_function = staticmethod(reaction_decorate)
    history_kind = "reaction_decoration"


class RouteMutator(_ReactionMutator):
    """
    ``Mutator`` wrapper around :func:`route_mutate`.

    Registered as ``"route_mutate"`` in
    :data:`pepflex.core.operators.OPERATOR_REGISTRY`.
    """

    name = "route_mutate"
    state_function = staticmethod(route_mutate)
    history_kind = "route_mutation"


#: The registry keys this module publishes.
REACTION_OPERATOR_NAMES: Tuple[str, ...] = (
    "reaction_decorate",
    "route_mutate",
)


def register_reaction_operators(registry=OPERATOR_REGISTRY,
                                overwrite: bool = False) -> List[str]:
    """
    Registers this module's operators under their stable string keys.

    Args:
        registry (OperatorRegistry): The registry to populate. Defaults to the
            process-wide ``OPERATOR_REGISTRY``.
        overwrite (bool): Whether an existing entry may be replaced. Defaults to
            False, matching every other operator module here: re-registering an
            equivalent operator (a module reload) is a no-op, while a genuine
            clash with a *different* operator raises instead of silently
            shadowing it.

    Returns:
        List[str]: The keys that were registered, sorted.

    Raises:
        KeyError: If a key is already taken by a different operator and
            ``overwrite`` is False.
    """
    operators = (ReactionDecorator(), RouteMutator())
    for operator in operators:
        if overwrite:
            registry.register(operator.name, operator, overwrite=True)
        else:
            registry.register_idempotent(operator.name, operator)
    return sorted(operator.name for operator in operators)


#: Keys registered at import time, so naming an operator in a configuration file
#: works as soon as this module is imported.
REGISTERED_OPERATORS: List[str] = register_reaction_operators()
