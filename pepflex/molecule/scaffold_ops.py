# -*- coding: utf-8 -*-

"""
Scaffold-hopping operators, organised by the four degrees of Sun et al.

Graph-GA is a commodity: everybody reimplements it and it works. A *principled*
scaffold-hopping operator set is not, and this module is where PepFlex earns
its keep. Rather than inventing a private taxonomy, the operators here are
mapped one-to-one onto the reference classification of scaffold hopping into
**four degrees** (Sun, H. et al. *Drug Discov. Today* 2012, 17, 44-57), so that
a user can tell, from the operator name alone, how large a structural jump is
being attempted.

Taxonomy
--------

================  ====================================  ==============================
Degree            What changes                          Operator(s)
================  ====================================  ==============================
**1 - heterocycle replacement**
                  One ring of the core is exchanged     :func:`heterocycle_swap`
                  for a ring bioisostere (pyridine
                  <-> pyrimidine <-> pyrazine, phenyl
                  <-> thiophene). The ring *count* is
                  preserved; only ring composition and
                  size change. The smallest, safest
                  hop.
**2 - ring opening / closure**
                  Conformational rigidity is            :func:`ring_open`,
                  modulated. Closure rigidifies,        :func:`ring_close`
                  opening increases flexibility.
                  Directed at the Murcko scaffold's
                  ring systems, not at an arbitrary
                  bond.
**3 - peptidomimetic replacement**
                  A backbone amide is exchanged for a   :func:`peptidomimetic_swap`
                  classical amide bioisostere
                  (1,2,3-triazole, olefin,
                  sulfonamide, ester, retro-amide,
                  N-methyl amide).
**4 - topology-based hopping**
                  A core of *different connectivity*    :func:`ring_system_swap_2d`
                  but similar 3D shape and              -- a declared 2D
                  pharmacophore. Measuring it needs     approximation ONLY; and
                  conformers and shape/pharmacophore    :func:`pepflex.molecule.shape_ops.topology_hop`
                  alignment, which live in              -- the real, 3D-verified
                  :mod:`pepflex.molecule.shape_ops`.    operator. See the note below.
================  ====================================  ==============================

Plus the operator that is used most in real hit-to-lead work:
:func:`decorate_scaffold`, which freezes the Bemis-Murcko scaffold and mutates
only the substituents around it.

.. warning::

   **Fourth-degree hopping is implemented, but not in this module, and only in
   part.** Two distinct things ship under the fourth degree, and conflating
   them is the mistake this note exists to prevent.

   :func:`ring_system_swap_2d`, *here*, is and remains a **2D surrogate**: it
   exchanges one ring system for another of comparable heavy-atom size and the
   same attachment pattern, using a hand-curated table of literature ring
   surrogates. It never measures a shape, a volume or a pharmacophore, and it
   cannot discover a new topology that is not already written in its table.
   Treat it as a cheap enumeration of known core replacements, **not** as
   fourth-degree scaffold hopping.

   :func:`pepflex.molecule.shape_ops.topology_hop`, in the optional 3D layer,
   is the genuine fourth-degree operator. It embeds parent and candidate with
   ETKDG, overlays them with Open3DAlign, and returns only products whose
   aligned shape *and* pharmacophore match the parent while their Morgan
   fingerprint similarity stays below a documented threshold -- so the
   defining "same shape, same features, different connectivity" condition is
   measured and enforced rather than assumed.

   **It is a partial fourth-degree capability, and the part that is partial is
   the search, not the measurement.** ``topology_hop`` generates candidates by
   composing the 2D operators of this module and of
   :mod:`pepflex.molecule.graph_ops`, then re-scores them in 3D; nothing
   proposes an atom placement from a shape. It therefore cannot find a core
   that those generators cannot reach, and it is not a search of chemical
   space -- a shape-based screen of a large library would find hops it
   structurally cannot. It also needs the optional 3D layer
   (:mod:`pepflex.molecule.conformers`), costs an ETKDG embedding per
   candidate, and is far too expensive to apply to every individual of a large
   population. See that module's docstring for the full statement of what it
   can and cannot discover.

Rule tables
-----------

The three bioisostere tables -- :data:`RING_BIOISOSTERE_RULES`,
:data:`PEPTIDOMIMETIC_RULES` and :data:`RING_SYSTEM_SURROGATE_RULES_2D` -- plus
the decoration table :data:`DECORATION_RULES` are **module-level, documented
and user-overridable**. They are plain lists of :class:`ScaffoldRule`, each
carrying its reaction SMARTS and a prose description, so a user can read what
the operator will do, append to it, or replace it wholesale::

    from pepflex.molecule import scaffold_ops as so

    so.RING_BIOISOSTERE_RULES.append(so.ScaffoldRule(
        name="pyridine_to_pyridine_n_oxide",
        smarts="[n:1]1[c:2][c:3][c:4][c:5][c:6]1>>[n+:1]1([O-])[c:2][c:3][c:4][c:5][c:6]1",
        degree=1,
        description="Pyridine to its N-oxide.",
    ))

    # or, per call, use only part of the shipped table:
    so.heterocycle_swap(smiles, rng, rule_names=["pyridine_to_pyrimidine"])

**The shipped tables are a curated starting set, not an exhaustive
enumeration.** Medicinal-chemistry bioisostere compilations run to hundreds of
ring pairs, and matched-molecular-pair mining of ChEMBL yields thousands more;
what ships here is the handful of transformations that are uncontroversial,
cheap to validate and commonly applied. Users doing serious work are expected
to extend the tables, or to use a data-driven replacement source
(``crem_ops``) alongside them.

The peptide bridge
------------------

:func:`peptidomimetic_swap` is the single most distinctive capability of this
project, and it is worth stating plainly what it enables: **a peptide and a
small molecule can evolve in the same pool, and a peptide can be evolved
*toward* a small molecule.** Replacing backbone amides with triazoles,
olefins, sulfonamides or esters is exactly the medicinal-chemistry route out of
peptide space -- it removes the protease-labile, poorly permeable amide while
keeping the pharmacophore's spacing. Because a ``Peptide`` assembled by
:func:`pepflex.peptide.assembly.assemble_peptide` is just a molecule, its SMILES
can be handed to this operator directly, and what comes back is a
peptidomimetic that the small-molecule operators in this package can continue
to evolve. PepFlex holds both ends of that transition in one API.

Implementation notes
--------------------

* Every transformation is an RDKit reaction SMARTS run through
  ``AllChem.RunReactants``, the same mechanism
  :func:`pepflex.peptide.assembly.assemble_peptide` already uses.
* **Failure is an ordinary outcome.** Each attempt is sanitized and dropped on
  failure with a debug log; an empty result list is normal and never an
  exception. No RDKit exception escapes a public function in this module.
* Products are canonicalized, deduplicated, required to be a single connected
  fragment, required to satisfy the heavy-atom guards, and **required to differ
  from the input**: a "swap" that gives back its input is a bug, not a result.
* All randomness comes from the caller's ``numpy.random.Generator``. The global
  ``random`` and ``numpy.random`` are never touched, so a fixed seed reproduces
  a run exactly.
* RDKit's logger is silenced only for the duration of an attempt and restored
  afterwards; it is never disabled globally at import time.

References:
    Sun, H.; Tawa, G.; Wallqvist, A. Classification of scaffold-hopping
    approaches. *Drug Discov. Today* 2012, 17, 44-57. -- the four-degree
    taxonomy this module is organised around.

    Bohm, H.-J.; Flohr, A.; Stahl, M. Scaffold hopping. *Drug Discov. Today
    Technol.* 2004, 1, 217-224. -- the original framing of the problem.

    Schneider, G.; Neidhart, W.; Giller, T.; Schmid, G. "Scaffold-hopping" by
    topological pharmacophore search: a contribution to virtual screening.
    *Angew. Chem. Int. Ed.* 1999, 38, 2894-2896. -- the term itself, and the
    3D-pharmacophore basis of fourth-degree hopping, which this module does not
    implement and :mod:`pepflex.molecule.shape_ops` does.

    Hu, Y.; Stumpfe, D.; Bajorath, J. Recent advances in scaffold hopping.
    *J. Med. Chem.* 2017, 60, 1238-1246.

    Bemis, G. W.; Murcko, M. A. The properties of known drugs. 1. Molecular
    frameworks. *J. Med. Chem.* 1996, 39, 2887-2893. -- the scaffold definition
    every operator here is directed at.

    Patani, G. A.; LaVoie, E. J. Bioisosterism: a rational approach in drug
    design. *Chem. Rev.* 1996, 96, 3147-3176. -- source of the classical ring
    and amide replacements in the shipped tables.

    Meanwell, N. A. Synopsis of some recent tactical application of bioisosteres
    in drug design. *J. Med. Chem.* 2011, 54, 2529-2591.

    Subbaiah, M. A. M.; Meanwell, N. A. Bioisosteres of the phenyl ring: recent
    strategic applications in lead optimization and drug design. *J. Med. Chem.*
    2021, 64, 14046-14128. -- basis of the 2D ring-system surrogate table.

    Stepan, A. F. et al. Application of the bicyclo[1.1.1]pentane motif as a
    nonclassical phenyl ring bioisostere in the design of a potent and orally
    active gamma-secretase inhibitor. *J. Med. Chem.* 2012, 55, 3414-3424.

    Vagner, J.; Qu, H.; Hruby, V. J. Peptidomimetics, a synthetic tool of drug
    discovery. *Curr. Opin. Chem. Biol.* 2008, 12, 292-296. -- the amide
    bioisostere set used by :func:`peptidomimetic_swap`.

    Horne, W. S.; Yadav, M. K.; Stout, C. D.; Ghadiri, M. R. Heterocyclic
    peptide backbone modifications in an alpha-helical coiled coil. *J. Am.
    Chem. Soc.* 2004, 126, 15366-15367. -- the 1,4-disubstituted 1,2,3-triazole
    as an amide surrogate.

    Jensen, J. H. A graph-based genetic algorithm and generative model/Monte
    Carlo tree search for the exploration of chemical space. *Chem. Sci.* 2019,
    10, 3567-3572. DOI: 10.1039/C8SC05372C -- the attempt/sanitize/discard
    discipline and the list-returning operator contract.
"""

import contextlib
import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..core.operators import OPERATOR_REGISTRY, Mutator
from .molecule import Molecule, canonical_smiles

logger = logging.getLogger(__name__)

try:
    from rdkit import Chem, rdBase
    from rdkit.Chem import AllChem, rdMolDescriptors
    from rdkit.Chem.Scaffolds import MurckoScaffold
except ImportError:  # pragma: no cover - exercised only without RDKit
    Chem = None
    rdBase = None
    AllChem = None
    rdMolDescriptors = None
    MurckoScaffold = None

__all__ = [
    "ScaffoldRule",
    "RING_BIOISOSTERE_RULES",
    "PEPTIDOMIMETIC_RULES",
    "RING_SYSTEM_SURROGATE_RULES_2D",
    "DECORATION_RULES",
    "RING_OPEN_RULES",
    "RING_CLOSE_RULES",
    "DEFAULT_MAX_HEAVY_ATOMS",
    "DEFAULT_MIN_HEAVY_ATOMS",
    "scaffold_atom_indices",
    "heterocycle_swap",
    "ring_open",
    "ring_close",
    "peptidomimetic_swap",
    "ring_system_swap_2d",
    "decorate_scaffold",
    "HeterocycleSwap",
    "RingOpen",
    "RingClose",
    "PeptidomimeticSwap",
    "RingSystemSwap2D",
    "DecorateScaffold",
    "SCAFFOLD_OPERATOR_NAMES",
]

#: Default upper bound on heavy atoms, aligned with the design note's target of
#: "a small organic molecule, up to a few aromatic rings".
DEFAULT_MAX_HEAVY_ATOMS: int = 40

#: Default lower bound on heavy atoms. A genetic algorithm left unguarded will
#: happily shrink its population down to methane.
DEFAULT_MIN_HEAVY_ATOMS: int = 8


# --------------------------------------------------------------------------
# Rule tables
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ScaffoldRule:
    """
    One named scaffold transformation, expressed as a reaction SMARTS.

    Attributes:
        name (str): Stable identifier, usable in the ``rule_names`` parameter of
            every operator in this module.
        smarts (str): The RDKit reaction SMARTS, ``reactant>>product``. It must
            describe a *single* reactant component: these are intramolecular
            edits of one molecule.
        degree (int): The scaffold-hopping degree this rule belongs to, 1 to 4
            in the sense of Sun et al. 2012, or 0 for scaffold decoration, which
            is not a hop at all.
        description (str): Prose description of the chemistry, shown to users
            reading the table.
        reset_implicit_h (bool): Whether the hydrogen count of the reacting
            atoms should be recomputed from valence after the reaction. Needed
            whenever an atom's connectivity or hybridisation changes (ring
            opening, aromatic to aliphatic), harmful for aromatic N-H, which is
            why it is per-rule and defaults to True while aromatic reacting
            atoms are always left alone.
    """

    name: str
    smarts: str
    degree: int
    description: str
    reset_implicit_h: bool = True


#: **First degree -- ring bioisostere replacements.**
#:
#: Each entry swaps one ring of the core for a classical ring bioisostere while
#: preserving the number of rings. Six-membered azine interconversions move a
#: single aromatic nitrogen around the ring; the 6-to-5 entries exchange a
#: benzene for a five-membered heteroaromatic, which changes ring *size* and
#: exit-vector geometry while keeping the ring count.
#:
#: This is a curated starting set, not an exhaustive compilation. See
#: Patani & LaVoie 1996 and Meanwell 2011 for the full medicinal-chemistry
#: catalogues these were drawn from.
RING_BIOISOSTERE_RULES: List[ScaffoldRule] = [
    ScaffoldRule(
        name="benzene_to_pyridine",
        smarts="[cH:1]1[c:2][c:3][c:4][c:5][c:6]1>>[n:1]1[c:2][c:3][c:4][c:5][c:6]1",
        degree=1,
        description="Replaces one aromatic C-H of a benzene ring by N, giving a "
                    "pyridine. Lowers logP and adds a hydrogen-bond acceptor at "
                    "constant ring count and ring size.",
    ),
    ScaffoldRule(
        name="azine_to_benzene",
        smarts="[n:1]1[c:2][c:3][c:4][c:5][c:6]1>>[c:1]1[c:2][c:3][c:4][c:5][c:6]1",
        degree=1,
        description="The reverse direction: replaces one aromatic ring nitrogen "
                    "of a six-membered azine by C-H. Applied to a diazine it "
                    "gives the corresponding pyridine.",
    ),
    ScaffoldRule(
        name="pyridine_to_pyrimidine",
        smarts="[c:1]1[cH:2][c:3][n:4][c:5][c:6]1>>[c:1]1[n:2][c:3][n:4][c:5][c:6]1",
        degree=1,
        description="Pyridine to pyrimidine: adds a second aromatic nitrogen "
                    "meta to the first (1,3-diazine).",
    ),
    ScaffoldRule(
        name="pyridine_to_pyrazine",
        smarts="[cH:1]1[c:2][c:3][n:4][c:5][c:6]1>>[n:1]1[c:2][c:3][n:4][c:5][c:6]1",
        degree=1,
        description="Pyridine to pyrazine: adds a second aromatic nitrogen para "
                    "to the first (1,4-diazine).",
    ),
    ScaffoldRule(
        name="pyridine_to_pyridazine",
        smarts="[c:1]1[c:2][cH:3][n:4][c:5][c:6]1>>[c:1]1[c:2][n:3][n:4][c:5][c:6]1",
        degree=1,
        description="Pyridine to pyridazine: adds a second aromatic nitrogen "
                    "ortho to the first (1,2-diazine). The strongest dipole of "
                    "the three diazines.",
    ),
    ScaffoldRule(
        name="pyrimidine_to_pyridine",
        smarts="[c:1]1[n:2][c:3][n:4][c:5][c:6]1>>[c:1]1[c:2][c:3][n:4][c:5][c:6]1",
        degree=1,
        description="Pyrimidine to pyridine: removes one of the two 1,3-related "
                    "aromatic nitrogens.",
    ),
    ScaffoldRule(
        name="pyrazine_to_pyridine",
        smarts="[n:1]1[c:2][c:3][n:4][c:5][c:6]1>>[c:1]1[c:2][c:3][n:4][c:5][c:6]1",
        degree=1,
        description="Pyrazine to pyridine: removes one of the two 1,4-related "
                    "aromatic nitrogens.",
    ),
    ScaffoldRule(
        name="pyridazine_to_pyridine",
        smarts="[c:1]1[c:2][n:3][n:4][c:5][c:6]1>>[c:1]1[c:2][c:3][n:4][c:5][c:6]1",
        degree=1,
        description="Pyridazine to pyridine: removes one of the two adjacent "
                    "aromatic nitrogens.",
    ),
    ScaffoldRule(
        name="benzene_to_thiophene",
        smarts="[cH:1]1[cH:2][cH:3][cH][c:5][c:6]1>>[c:5]1[c:6][cH:1][cH:2][s:3]1",
        degree=1,
        description="Benzene to thiophene, the textbook 6-to-5 aromatic "
                    "bioisostere: one ring C-H becomes S and an adjacent C-H is "
                    "excised, contracting the ring while keeping the ring count "
                    "and the substituent that bore the core.",
    ),
    ScaffoldRule(
        name="thiophene_to_furan",
        smarts="[s:1]1[c:2][c:3][c:4][c:5]1>>[o:1]1[c:2][c:3][c:4][c:5]1",
        degree=1,
        description="Thiophene to furan: exchanges the ring sulfur for oxygen.",
    ),
    ScaffoldRule(
        name="furan_to_thiophene",
        smarts="[o:1]1[c:2][c:3][c:4][c:5]1>>[s:1]1[c:2][c:3][c:4][c:5]1",
        degree=1,
        description="Furan to thiophene: exchanges the ring oxygen for sulfur. "
                    "Usually metabolically preferable to the furan.",
    ),
    ScaffoldRule(
        name="thiophene_to_pyrrole",
        smarts="[s:1]1[c:2][c:3][c:4][c:5]1>>[nH:1]1[c:2][c:3][c:4][c:5]1",
        degree=1,
        description="Thiophene to pyrrole: exchanges the ring sulfur for N-H, "
                    "adding a hydrogen-bond donor.",
        reset_implicit_h=False,
    ),
    ScaffoldRule(
        name="pyrrole_to_pyrazole",
        smarts="[nX3:1]1[c:2][c:3][c:4][cH:5]1>>[n:1]1[c:2][c:3][c:4][n:5]1",
        degree=1,
        description="Pyrrole to pyrazole: converts the ring carbon adjacent to "
                    "the N-H into a second, basic aromatic nitrogen.",
        reset_implicit_h=False,
    ),
    ScaffoldRule(
        name="oxazole_to_thiazole",
        smarts="[o:1]1[c:2][n:3][c:4][c:5]1>>[s:1]1[c:2][n:3][c:4][c:5]1",
        degree=1,
        description="Oxazole to thiazole: exchanges the ring oxygen for sulfur.",
    ),
    ScaffoldRule(
        name="thiazole_to_oxazole",
        smarts="[s:1]1[c:2][n:3][c:4][c:5]1>>[o:1]1[c:2][n:3][c:4][c:5]1",
        degree=1,
        description="Thiazole to oxazole: exchanges the ring sulfur for oxygen.",
    ),
]


#: **Second degree -- ring opening.**
#:
#: A single generic template: break one *non-aromatic ring bond* of the scaffold
#: and let both atoms refill their valence with hydrogen. Breaking one bond of a
#: ring leaves the molecule connected, which is why the product template uses the
#: grouped form ``>>([*:1].[*:2])``: the two fragments it names are components of
#: one product, not two separate products.
#:
#: Aromatic ring bonds are deliberately excluded. Tearing open an aromatic core
#: is not a second-degree hop, it is the destruction of the core.
RING_OPEN_RULES: List[ScaffoldRule] = [
    ScaffoldRule(
        name="ring_bond_cleavage",
        smarts="[C,N,O,S;!a;R:1]-@[C,N,O,S;!a;R:2]>>([*:1].[*:2])",
        degree=2,
        description="Cleaves one single, non-aromatic ring bond between two "
                    "carbon/nitrogen/oxygen/sulfur ring atoms, increasing "
                    "conformational flexibility.",
    ),
]


#: **Second degree -- ring closure.**
#:
#: Closes an acyclic chain of 5, 6 or 7 atoms into a ring by bonding its two
#: ends, which rigidifies the molecule. Both ends must carry at least one
#: hydrogen to give up (``!H0``) and no chain atom may already be in a ring.
RING_CLOSE_RULES: List[ScaffoldRule] = [
    ScaffoldRule(
        name="close_five_membered_ring",
        smarts="[C,N,O;!R;!H0:1]~[C,N,O;!R:2]~[C,N,O;!R:3]~[C,N,O;!R:4]"
               "~[C,N,O;!R;!H0:5]>>[*:1]1~[*:2]~[*:3]~[*:4]~[*:5]1",
        degree=2,
        description="Closes a five-atom acyclic chain into a five-membered ring.",
    ),
    ScaffoldRule(
        name="close_six_membered_ring",
        smarts="[C,N,O;!R;!H0:1]~[C,N,O;!R:2]~[C,N,O;!R:3]~[C,N,O;!R:4]"
               "~[C,N,O;!R:5]~[C,N,O;!R;!H0:6]"
               ">>[*:1]1~[*:2]~[*:3]~[*:4]~[*:5]~[*:6]1",
        degree=2,
        description="Closes a six-atom acyclic chain into a six-membered ring.",
    ),
    ScaffoldRule(
        name="close_seven_membered_ring",
        smarts="[C,N,O;!R;!H0:1]~[C,N,O;!R:2]~[C,N,O;!R:3]~[C,N,O;!R:4]"
               "~[C,N,O;!R:5]~[C,N,O;!R:6]~[C,N,O;!R;!H0:7]"
               ">>[*:1]1~[*:2]~[*:3]~[*:4]~[*:5]~[*:6]~[*:7]1",
        degree=2,
        description="Closes a seven-atom acyclic chain into a seven-membered ring.",
    ),
]


#: **Third degree -- peptidomimetic amide replacements.**
#:
#: Every rule matches a *secondary* amide ``C(=O)N-H``, the backbone linkage of
#: a peptide, and replaces it with a classical bioisostere. This is the bridge
#: between PepFlex's peptide domain and small-molecule space: applied to a
#: peptide assembled by ``assemble_peptide``, these rules walk it out of peptide
#: space one linkage at a time.
#:
#: Two honest caveats. First, the olefin product is written **without
#: stereochemistry**: the medicinally relevant surrogate is the *trans* (E)
#: olefin, but a reaction SMARTS cannot assign double-bond geometry reliably on
#: an arbitrary substitution pattern, so the configuration is left unspecified
#: for a downstream conformer/stereo-enumeration step to set. Second, the
#: matching pattern ``[CX3](=O)[NX3;H1]`` is the amide pattern and will also
#: match a secondary carbamate or urea linkage; that is a deliberate
#: simplification, not an oversight.
PEPTIDOMIMETIC_RULES: List[ScaffoldRule] = [
    ScaffoldRule(
        name="amide_to_triazole",
        smarts="[CX3:1](=[OX1])[NX3;H1:2]>>[c:1]1c[n:2]nn1",
        degree=3,
        description="Secondary amide to a 1,4-disubstituted 1,2,3-triazole, the "
                    "most used non-hydrolysable amide surrogate: the amide "
                    "carbon becomes C4 and the amide nitrogen becomes N1, which "
                    "reproduces the amide's dipole and donor/acceptor spacing "
                    "while being inert to proteases (Horne et al. 2004).",
        reset_implicit_h=False,
    ),
    ScaffoldRule(
        name="amide_to_olefin",
        smarts="[CX3:1](=[OX1])[NX3;H1:2]>>[C:1]=[C:2]",
        degree=3,
        description="Secondary amide to an olefin (C=C), the classical "
                    "non-hydrolysable isostere preserving backbone length and "
                    "planarity. The product carries NO double-bond "
                    "stereochemistry: the trans (E) isomer is the relevant one "
                    "and must be assigned downstream.",
    ),
    ScaffoldRule(
        name="amide_to_sulfonamide",
        smarts="[CX3:1](=[OX1])[NX3;H1:2]>>[S:1](=O)(=O)[N:2]",
        degree=3,
        description="Secondary amide to a sulfonamide: tetrahedral sulfur in "
                    "place of the planar carbonyl, a stronger acceptor and a "
                    "markedly different geometry.",
    ),
    ScaffoldRule(
        name="amide_to_ester",
        smarts="[CX3:1](=[OX1:3])[NX3;H1:2]>>[C:1](=[O:3])[O:2]",
        degree=3,
        description="Secondary amide to an ester (depsipeptide linkage): removes "
                    "the N-H donor. Note that an ester is *more* labile than the "
                    "amide, so this is a probe of the donor's contribution "
                    "rather than a stability fix.",
    ),
    ScaffoldRule(
        name="amide_to_retro_amide",
        smarts="[CX3:1](=[OX1:3])[NX3;H1:2]>>[N:1][C:2]=[O:3]",
        degree=3,
        description="Amide bond reversal (retro-amide): the carbonyl and the "
                    "N-H exchange places, keeping both hydrogen-bonding groups "
                    "while inverting their direction along the backbone.",
    ),
    ScaffoldRule(
        name="amide_to_n_methyl_amide",
        smarts="[CX3:1](=[OX1:3])[NX3;H1:2]>>[C:1](=[O:3])[N:2]C",
        degree=3,
        description="N-methylation of the amide: removes the hydrogen-bond "
                    "donor and raises permeability, the standard first move in "
                    "peptide optimisation. NOTE: the product is still an amide, "
                    "so unlike the other rules here it does not reduce the amide "
                    "count.",
    ),
]


#: **Fourth degree -- 2D ring-system surrogates. NOT topology-based hopping.**
#:
#: See the module-level warning. These entries exchange a ring system for a
#: literature surrogate of comparable heavy-atom size and identical attachment
#: pattern. No 3D shape, volume or pharmacophore is computed anywhere in this
#: module, so what the table delivers is a table lookup, not a topology search.
#:
#: Note also that these rules do **not** preserve the ring count: replacing a
#: benzene by a bicyclo[1.1.1]pentane turns one ring into a bridged bicycle
#: (RDKit's symmetrised SSSR reports three rings for bicyclo[1.1.1]pentane), and
#: that is the point of the replacement, not a defect.
RING_SYSTEM_SURROGATE_RULES_2D: List[ScaffoldRule] = [
    ScaffoldRule(
        name="para_phenylene_to_bicyclopentane",
        smarts="[c:1]1[cH][cH][c:2][cH][cH]1>>[C:1]12C[C:2](C1)C2",
        degree=4,
        description="para-Disubstituted benzene to bicyclo[1.1.1]pentane-1,3-diyl, "
                    "the best known non-classical phenyl surrogate: it keeps the "
                    "two exit vectors roughly collinear and at a similar distance "
                    "while removing all aromaticity (Stepan et al. 2012).",
    ),
    ScaffoldRule(
        name="para_phenylene_to_bicyclooctane",
        smarts="[c:1]1[cH][cH][c:2][cH][cH]1>>[C:1]12CC[C:2](CC1)CC2",
        degree=4,
        description="para-Disubstituted benzene to bicyclo[2.2.2]octane-1,4-diyl, "
                    "the saturated para-phenylene surrogate with a longer exit "
                    "vector separation than bicyclo[1.1.1]pentane.",
    ),
    ScaffoldRule(
        name="phenyl_to_cyclohexane",
        smarts="[c:1]1[c:2][c:3][c:4][c:5][c:6]1>>[C:1]1[C:2][C:3][C:4][C:5][C:6]1",
        degree=4,
        description="Benzene to cyclohexane: same ring size and substitution "
                    "pattern, no aromatic surface. A crude saturation probe, "
                    "included because it is the cheapest way to ask whether the "
                    "aromatic ring is doing pi work or only filling space.",
    ),
]


#: **Scaffold decoration (degree 0 -- not a hop).**
#:
#: Substituent-level edits used by :func:`decorate_scaffold`. Every product is
#: additionally verified to have the *same Bemis-Murcko scaffold as the input*,
#: so the table does not have to be conservative: a rule that happens to touch
#: the core is rejected by that check rather than by its SMARTS.
DECORATION_RULES: List[ScaffoldRule] = [
    ScaffoldRule(name="add_fluorine", degree=0,
                 smarts="[cH:1]>>[c:1]F",
                 description="Fluorinates an aromatic C-H, the cheapest way to block "
                             "a metabolic soft spot or tune the ring pKa."),
    ScaffoldRule(name="add_chlorine", degree=0,
                 smarts="[cH:1]>>[c:1]Cl",
                 description="Chlorinates an aromatic C-H, adding lipophilic bulk "
                             "in a single heavy atom."),
    ScaffoldRule(name="add_methyl", degree=0,
                 smarts="[cH:1]>>[c:1]C",
                 description="Adds a methyl group to an aromatic C-H: the "
                             "'magic methyl', which can buy an order of "
                             "magnitude of potency or cost one."),
    ScaffoldRule(name="add_hydroxy", degree=0,
                 smarts="[cH:1]>>[c:1]O",
                 description="Adds a phenolic hydroxyl to an aromatic C-H, "
                             "introducing a donor and an acceptor at once."),
    ScaffoldRule(name="add_methoxy", degree=0,
                 smarts="[cH:1]>>[c:1]OC",
                 description="Adds a methoxy group to an aromatic C-H: an acceptor "
                             "plus a conformationally biased methyl."),
    ScaffoldRule(name="add_amino", degree=0,
                 smarts="[cH:1]>>[c:1]N",
                 description="Adds a primary aromatic amine to an aromatic C-H, "
                             "introducing a hydrogen-bond donor."),
    ScaffoldRule(name="add_nitrile", degree=0,
                 smarts="[cH:1]>>[c:1]C#N",
                 description="Adds a nitrile to an aromatic C-H: a linear, strongly "
                             "polar acceptor with a small footprint."),
    ScaffoldRule(name="add_trifluoromethyl", degree=0,
                 smarts="[cH:1]>>[c:1]C(F)(F)F",
                 description="Adds a trifluoromethyl group to an aromatic C-H, the "
                             "standard metabolically robust lipophilic group."),
    ScaffoldRule(name="delete_terminal_atom", degree=0,
                 smarts="[*;!R;D1:1]-[*:2]>>[*:2]",
                 description="Deletes a terminal, acyclic heavy atom, trimming a "
                             "substituent by one atom."),
    ScaffoldRule(name="extend_methyl_to_ethyl", degree=0,
                 smarts="[CH3:1]-[*:2]>>[*:2]-[CH2:1]C",
                 description="Homologates a methyl group to an ethyl group, probing "
                             "whether the pocket has room for one more atom."),
    ScaffoldRule(name="methyl_to_trifluoromethyl", degree=0,
                 smarts="[CH3:1]-[c:2]>>[c:2]-[C:1](F)(F)F",
                 description="Replaces an aryl methyl group by trifluoromethyl. "
                             "Restricted to aromatic attachment: an N-CF3 amine, "
                             "which the unrestricted rule would also produce, is "
                             "not a decoration a chemist wants offered."),
    ScaffoldRule(name="hydroxy_to_amino", degree=0,
                 smarts="[OX2;H1;!R;!$(OC=O):1]-[C,c:2]>>[N:1]-[*:2]",
                 description="Replaces an acyclic alcohol or phenol by a primary "
                             "amine. Carboxylic acids are excluded, so this never "
                             "silently turns an acid into an amide."),
    ScaffoldRule(name="amino_to_hydroxy", degree=0,
                 smarts="[NX3;H2;!R;!$(NC=O);!$(N[S,P]):1]-[C,c:2]>>[O:1]-[*:2]",
                 description="Replaces a primary amine by a hydroxyl. Amide and "
                             "sulfonamide nitrogens are excluded, so a "
                             "sulfonamide is not degraded to a sulfonic acid."),
]


# --------------------------------------------------------------------------
# RDKit plumbing
# --------------------------------------------------------------------------

@contextlib.contextmanager
def _rdkit_quiet():
    """
    Silences the RDKit logger for the duration of the block, then restores it.

    RDKit writes sanitization failures straight to stderr, and a genetic
    algorithm produces them by the thousand. The block is scoped: the previous
    logger state is restored on exit, and nothing is disabled at import time.

    Yields:
        None: Control, with the RDKit logger muted.
    """
    if rdBase is None:
        yield
        return
    blocker = None
    try:
        blocker = rdBase.BlockLogs()
    except AttributeError:  # pragma: no cover - very old RDKit
        blocker = None
    try:
        yield
    finally:
        del blocker


_REACTION_CACHE: Dict[str, object] = {}


def _reaction(smarts: str):
    """
    Compiles a reaction SMARTS, caching the result per SMARTS string.

    Args:
        smarts (str): The reaction SMARTS to compile.

    Returns:
        Optional[AllChem.ChemicalReaction]: The compiled reaction, or None if it
            does not compile or RDKit is unavailable.
    """
    if AllChem is None:
        return None
    if smarts in _REACTION_CACHE:
        return _REACTION_CACHE[smarts]
    reaction = None
    try:
        with _rdkit_quiet():
            reaction = AllChem.ReactionFromSmarts(smarts)
            if reaction is not None:
                reaction.Initialize()
    except Exception as exc:
        logger.debug("Reaction SMARTS %r failed to compile: %s", smarts, exc)
        reaction = None
    _REACTION_CACHE[smarts] = reaction
    return reaction


def _finalize_product(product, reset_implicit_h: bool) -> Optional[str]:
    """
    Sanitizes one raw reaction product and returns its canonical SMILES.

    RDKit copies the hydrogen bookkeeping of a reacting atom straight from the
    reactant, which leaves a carbon that has just lost a ring bond holding a
    stale explicit-hydrogen count (it comes out as a carbene rather than a
    methyl). Resetting the count on the *non-aromatic* reacting atoms and
    letting RDKit recompute the implicit valence fixes that; aromatic reacting
    atoms are never touched, because clearing an aromatic N-H breaks
    kekulization.

    Args:
        product (Chem.Mol): A raw product from ``RunReactants``, modified in
            place.
        reset_implicit_h (bool): Whether to clear the hydrogen count of the
            non-aromatic reacting atoms before sanitizing.

    Returns:
        Optional[str]: The canonical SMILES of the sanitized product, or None if
            it could not be sanitized, carries a radical, or is not a single
            connected fragment.
    """
    try:
        with _rdkit_quiet():
            if reset_implicit_h:
                for atom in product.GetAtoms():
                    if atom.HasProp("old_mapno") and not atom.GetIsAromatic():
                        atom.SetNoImplicit(False)
                        atom.SetNumExplicitHs(0)
            Chem.SanitizeMol(product)
            Chem.AssignStereochemistry(product, cleanIt=True, force=True)
            if any(atom.GetNumRadicalElectrons() for atom in product.GetAtoms()):
                return None
            smiles = Chem.MolToSmiles(product, canonical=True)
    except Exception as exc:
        logger.debug("Product rejected during sanitization: %s", exc)
        return None
    if not smiles or "." in smiles:
        return None
    # Re-parse: a string RDKit writes but cannot read back is not a usable state.
    with _rdkit_quiet():
        round_trip = Chem.MolFromSmiles(smiles)
    if round_trip is None:
        logger.debug("Product %r did not round-trip through SMILES.", smiles)
        return None
    return smiles


def _reacting_atom_indices(product) -> Set[int]:
    """
    Returns the indices, in the *reactant*, of the atoms a reaction touched.

    ``RunReactants`` tags every mapped product atom with ``old_mapno`` and with
    ``react_atom_idx``, the index it had in the reactant. That is what makes
    scaffold-directed editing possible without labelling tricks: the reaction
    template stays generic, and the products whose reacting atoms fall outside
    the targeted region are discarded afterwards.

    Args:
        product (Chem.Mol): A raw product from ``RunReactants``.

    Returns:
        Set[int]: Reactant atom indices of the atoms carrying a map number.
    """
    indices: Set[int] = set()
    for atom in product.GetAtoms():
        if atom.HasProp("old_mapno") and atom.HasProp("react_atom_idx"):
            indices.add(atom.GetIntProp("react_atom_idx"))
    return indices


def scaffold_atom_indices(mol) -> Set[int]:
    """
    Returns the indices of the atoms belonging to the Bemis-Murcko scaffold.

    This is the targeting primitive of the module: ``ring_open`` only cuts bonds
    whose two atoms are in this set, ``heterocycle_swap`` only swaps rings inside
    it, and ``ring_close`` requires the closing chain to touch it. The union over
    *all* substructure matches is taken, so a symmetric scaffold does not depend
    on which match RDKit happens to return first.

    Args:
        mol (Chem.Mol): The molecule to analyse.

    Returns:
        Set[int]: Atom indices of the Murcko scaffold. Empty for an acyclic
            molecule, which has no scaffold. If the scaffold cannot be matched
            back onto the molecule -- which happens for a handful of structures
            where aromaticity is perceived differently in the stripped scaffold
            -- the set of ring atoms is returned instead, and a debug message
            says so.
    """
    if mol is None or MurckoScaffold is None:
        return set()
    try:
        with _rdkit_quiet():
            scaffold = MurckoScaffold.GetScaffoldForMol(mol)
            if scaffold is None or scaffold.GetNumAtoms() == 0:
                return set()
            matches = mol.GetSubstructMatches(scaffold, useChirality=False)
    except Exception as exc:
        logger.debug("Scaffold perception failed: %s", exc)
        return set()
    if not matches:
        logger.debug("Murcko scaffold did not match its own molecule; "
                     "falling back to the set of ring atoms.")
        return {atom.GetIdx() for atom in mol.GetAtoms() if atom.IsInRing()}
    indices: Set[int] = set()
    for match in matches:
        indices.update(match)
    return indices


def _murcko_smiles(mol) -> str:
    """
    Returns the canonical SMILES of a molecule's Bemis-Murcko scaffold.

    Args:
        mol (Chem.Mol): The molecule to analyse.

    Returns:
        str: The scaffold SMILES, or an empty string if it cannot be computed
            (which includes the legitimate case of an acyclic molecule).
    """
    if mol is None or MurckoScaffold is None:
        return ""
    try:
        with _rdkit_quiet():
            return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol))
    except Exception:
        return ""


def _select_rules(rules: Sequence[ScaffoldRule],
                  rule_names: Optional[Sequence[str]]) -> List[ScaffoldRule]:
    """
    Filters a rule table down to a requested subset, preserving table order.

    Args:
        rules (Sequence[ScaffoldRule]): The table to filter.
        rule_names (Optional[Sequence[str]]): Names to keep. None keeps all.

    Returns:
        List[ScaffoldRule]: The selected rules.

    Raises:
        KeyError: If a requested name is absent from the table. This is a
            programming error in the caller's configuration, not a chemistry
            failure, so it raises rather than returning an empty list.
    """
    if rule_names is None:
        return list(rules)
    requested = list(rule_names)
    available = {rule.name: rule for rule in rules}
    unknown = [name for name in requested if name not in available]
    if unknown:
        raise KeyError(
            f"Unknown scaffold rule(s) {unknown}. Available: {sorted(available)}"
        )
    return [available[name] for name in requested]


def _apply_rules(smiles: str,
                 rules: Sequence[ScaffoldRule],
                 rng: np.random.Generator,
                 n_products: int = 1,
                 max_heavy_atoms: int = DEFAULT_MAX_HEAVY_ATOMS,
                 min_heavy_atoms: int = DEFAULT_MIN_HEAVY_ATOMS,
                 rule_names: Optional[Sequence[str]] = None,
                 atom_filter: Optional[Callable[[Set[int]], bool]] = None,
                 product_filter: Optional[Callable[["Chem.Mol"], bool]] = None,
                 context: str = "scaffold_op") -> List[str]:
    """
    Runs a rule table against a molecule and collects the acceptable products.

    This is the shared engine behind every operator in the module. Rules are
    tried in an order drawn from ``rng``, and within a rule the candidate
    products are shuffled with ``rng`` as well, so the operator explores the
    transformation space rather than always returning the first match RDKit
    reports. Every stochastic choice comes from the passed generator, which is
    what makes a seeded run reproducible.

    Args:
        smiles (str): The parent SMILES.
        rules (Sequence[ScaffoldRule]): The rule table to apply.
        rng (numpy.random.Generator): Generator for every random choice.
        n_products (int): Maximum number of products to return. Defaults to 1.
        max_heavy_atoms (int): Upper heavy-atom bound for a product.
        min_heavy_atoms (int): Lower heavy-atom bound for a product.
        rule_names (Optional[Sequence[str]]): Restrict to these rule names.
        atom_filter (Optional[Callable[[Set[int]], bool]]): Predicate on the set
            of reactant atom indices a candidate product touched. Used for
            scaffold-directed targeting.
        product_filter (Optional[Callable[[Chem.Mol], bool]]): Predicate on the
            sanitized product molecule, for chemistry-level guarantees such as
            "the ring count went down by exactly one".
        context (str): Operator name, used in debug messages only.

    Returns:
        List[str]: Canonical SMILES of the accepted products, deduplicated, all
            different from the input, possibly empty.

    Raises:
        KeyError: If ``rule_names`` mentions a rule absent from the table.
    """
    if Chem is None:
        logger.debug("%s: RDKit is unavailable; returning no products.", context)
        return []
    if not smiles or not isinstance(smiles, str):
        return []
    if n_products < 1:
        return []

    with _rdkit_quiet():
        parent = Chem.MolFromSmiles(smiles)
    if parent is None:
        logger.debug("%s: parent SMILES %r is not parseable.", context, smiles)
        return []
    parent_canonical = Chem.MolToSmiles(parent, canonical=True)

    selected = _select_rules(rules, rule_names)
    if not selected:
        return []
    order = rng.permutation(len(selected))

    accepted: List[str] = []
    seen: Set[str] = {parent_canonical}

    for position in order:
        rule = selected[int(position)]
        reaction = _reaction(rule.smarts)
        if reaction is None:
            continue
        try:
            with _rdkit_quiet():
                product_sets = reaction.RunReactants((parent,))
        except Exception as exc:
            logger.debug("%s: rule '%s' raised while running: %s",
                         context, rule.name, exc)
            continue
        if not product_sets:
            continue

        candidates: List[str] = []
        for product_set in product_sets:
            for raw in product_set:
                if atom_filter is not None and not atom_filter(_reacting_atom_indices(raw)):
                    continue
                product_smiles = _finalize_product(raw, rule.reset_implicit_h)
                if product_smiles is None or product_smiles in seen:
                    continue
                with _rdkit_quiet():
                    product_mol = Chem.MolFromSmiles(product_smiles)
                if product_mol is None:
                    continue
                heavy = product_mol.GetNumHeavyAtoms()
                if heavy > max_heavy_atoms or heavy < min_heavy_atoms:
                    logger.debug("%s: rule '%s' product %r outside the "
                                 "heavy-atom bounds [%d, %d].",
                                 context, rule.name, product_smiles,
                                 min_heavy_atoms, max_heavy_atoms)
                    continue
                if product_filter is not None and not product_filter(product_mol):
                    continue
                candidates.append(product_smiles)
                seen.add(product_smiles)

        if not candidates:
            logger.debug("%s: rule '%s' produced no acceptable product.",
                         context, rule.name)
            continue

        for index in rng.permutation(len(candidates)):
            accepted.append(candidates[int(index)])
            if len(accepted) >= n_products:
                logger.debug("%s: returning %d product(s).", context, len(accepted))
                return accepted

    logger.debug("%s: returning %d product(s).", context, len(accepted))
    return accepted


def _ring_count(mol) -> int:
    """
    Returns the ring count of a molecule.

    Args:
        mol (Chem.Mol): The molecule.

    Returns:
        int: ``CalcNumRings``, RDKit's symmetrised SSSR count.
    """
    return rdMolDescriptors.CalcNumRings(mol)


def _rotatable_bonds(mol) -> int:
    """
    Returns the rotatable-bond count of a molecule.

    Args:
        mol (Chem.Mol): The molecule.

    Returns:
        int: ``CalcNumRotatableBonds`` under RDKit's default strictness, which
            does not count amide C-N bonds as rotatable.
    """
    return rdMolDescriptors.CalcNumRotatableBonds(mol)


# --------------------------------------------------------------------------
# First degree: heterocycle replacement
# --------------------------------------------------------------------------

def heterocycle_swap(smiles: str, rng: np.random.Generator, **params) -> List[str]:
    """
    First-degree hop: exchanges a core ring for a ring bioisostere.

    Driven by :data:`RING_BIOISOSTERE_RULES`, a documented and user-overridable
    SMARTS rule table. Only rings of the Bemis-Murcko scaffold are eligible: a
    ring hanging off a substituent is decoration, not a core hop, and swapping it
    would blur the distinction this module exists to draw. The ring count is
    required to be unchanged, which is what makes this the smallest and safest of
    the four degrees -- a pyridine becomes a pyrimidine, not a bicycle.

    Args:
        smiles (str): The parent molecule's SMILES.
        rng (numpy.random.Generator): Generator for every random choice. Rule
            order and product choice are drawn from it, so a fixed seed gives a
            reproducible result.
        **params: Optional keyword parameters:

            * ``n_products`` (int): Maximum products to return. Default 1.
            * ``rule_names`` (Sequence[str]): Restrict to these rules of
              :data:`RING_BIOISOSTERE_RULES`.
            * ``rules`` (Sequence[ScaffoldRule]): Use this table instead of the
              module-level one.
            * ``max_heavy_atoms`` (int): Default
              :data:`DEFAULT_MAX_HEAVY_ATOMS`.
            * ``min_heavy_atoms`` (int): Default
              :data:`DEFAULT_MIN_HEAVY_ATOMS`.
            * ``require_scaffold`` (bool): Require the swapped ring to be part of
              the Murcko scaffold. Default True.

    Returns:
        List[str]: Canonical SMILES of the products: valid, single-fragment,
            deduplicated, all different from the input, all with the input's ring
            count. Possibly empty -- a molecule with no swappable ring, or one
            outside the size bounds, legitimately yields nothing.

    Raises:
        KeyError: If ``rule_names`` names a rule that is not in the table.
    """
    rules = params.pop("rules", RING_BIOISOSTERE_RULES)
    require_scaffold = params.pop("require_scaffold", True)
    if Chem is None:
        return []
    with _rdkit_quiet():
        parent = Chem.MolFromSmiles(smiles) if smiles else None
    if parent is None:
        return []
    parent_rings = _ring_count(parent)
    if parent_rings == 0:
        logger.debug("heterocycle_swap: %r has no ring to swap.", smiles)
        return []

    scaffold_indices = scaffold_atom_indices(parent) if require_scaffold else None

    def _in_scaffold(indices: Set[int]) -> bool:
        if scaffold_indices is None:
            return True
        return bool(indices) and indices.issubset(scaffold_indices)

    def _same_ring_count(mol) -> bool:
        return _ring_count(mol) == parent_rings

    return _apply_rules(smiles, rules, rng,
                        atom_filter=_in_scaffold,
                        product_filter=_same_ring_count,
                        context="heterocycle_swap",
                        **params)


# --------------------------------------------------------------------------
# Second degree: ring opening and closure
# --------------------------------------------------------------------------

def ring_open(smiles: str, rng: np.random.Generator, **params) -> List[str]:
    """
    Second-degree hop: opens a ring of the scaffold, increasing flexibility.

    Unlike a blind graph mutation this is **directed**: the bond that is cut must
    be a single, non-aromatic ring bond whose two atoms both belong to the
    Bemis-Murcko scaffold. That targeting is the whole difference between this
    operator and the generic ``ring_bond_change`` of ``graph_ops`` -- the point of
    a second-degree hop is to relax the *core*, not to nick a ring somewhere out
    on a substituent.

    Two product guarantees are enforced rather than hoped for:

    * the ring count drops by exactly one, and
    * the rotatable-bond count rises by at least ``min_rotatable_gain``.

    The second guard is not redundant. Opening a three-membered ring, or a
    lactam whose new bond RDKit does not count as rotatable, yields no extra
    rotatable bond at all; the design note's claim that opening "increases
    flexibility" is true in general but false in those cases, so products that do
    not deliver the flexibility are discarded. Set ``min_rotatable_gain=0`` to
    see them.

    Args:
        smiles (str): The parent molecule's SMILES.
        rng (numpy.random.Generator): Generator for every random choice.
        **params: Optional keyword parameters:

            * ``n_products`` (int): Maximum products to return. Default 1.
            * ``rules`` / ``rule_names``: Override or restrict
              :data:`RING_OPEN_RULES`.
            * ``max_heavy_atoms`` / ``min_heavy_atoms`` (int): Size guards.
            * ``require_scaffold`` (bool): Require the cut bond to lie in the
              Murcko scaffold. Default True.
            * ``min_rotatable_gain`` (int): Minimum increase in rotatable bonds.
              Default 1.

    Returns:
        List[str]: Canonical SMILES of the opened products, possibly empty. An
            acyclic molecule, or one whose only rings are aromatic, yields
            nothing.

    Raises:
        KeyError: If ``rule_names`` names a rule that is not in the table.
    """
    rules = params.pop("rules", RING_OPEN_RULES)
    require_scaffold = params.pop("require_scaffold", True)
    min_rotatable_gain = int(params.pop("min_rotatable_gain", 1))
    if Chem is None:
        return []
    with _rdkit_quiet():
        parent = Chem.MolFromSmiles(smiles) if smiles else None
    if parent is None:
        return []
    parent_rings = _ring_count(parent)
    if parent_rings == 0:
        logger.debug("ring_open: %r is acyclic, nothing to open.", smiles)
        return []
    parent_rotatable = _rotatable_bonds(parent)
    scaffold_indices = scaffold_atom_indices(parent) if require_scaffold else None

    def _bond_in_scaffold(indices: Set[int]) -> bool:
        if scaffold_indices is None:
            return len(indices) == 2
        return len(indices) == 2 and indices.issubset(scaffold_indices)

    def _opened(mol) -> bool:
        if _ring_count(mol) != parent_rings - 1:
            return False
        return _rotatable_bonds(mol) - parent_rotatable >= min_rotatable_gain

    return _apply_rules(smiles, rules, rng,
                        atom_filter=_bond_in_scaffold,
                        product_filter=_opened,
                        context="ring_open",
                        **params)


def ring_close(smiles: str, rng: np.random.Generator, **params) -> List[str]:
    """
    Second-degree hop: closes a chain into a ring, rigidifying the molecule.

    The mirror image of :func:`ring_open`. An acyclic chain of five, six or seven
    atoms is bonded end to end, and the new ring is required to be anchored to
    the existing core: at least one chain atom must be in, or directly bonded to,
    the Bemis-Murcko scaffold. Closing a floating side chain into a ring far from
    the core is a decoration, not a conformational hop of the scaffold.

    Two product guarantees, symmetric to :func:`ring_open`:

    * the ring count rises by exactly one, and
    * the rotatable-bond count drops by at least ``min_rotatable_loss``.

    Args:
        smiles (str): The parent molecule's SMILES.
        rng (numpy.random.Generator): Generator for every random choice.
        **params: Optional keyword parameters:

            * ``n_products`` (int): Maximum products to return. Default 1.
            * ``rules`` / ``rule_names``: Override or restrict
              :data:`RING_CLOSE_RULES`.
            * ``max_heavy_atoms`` / ``min_heavy_atoms`` (int): Size guards.
            * ``require_scaffold_contact`` (bool): Require the closing chain to
              touch the Murcko scaffold. Default True. Ignored for a molecule
              with no scaffold at all, where any closure is by definition the
              first ring.
            * ``min_rotatable_loss`` (int): Minimum decrease in rotatable bonds.
              Default 1.

    Returns:
        List[str]: Canonical SMILES of the closed products, possibly empty. A
            molecule with no acyclic chain long enough to close yields nothing.

    Raises:
        KeyError: If ``rule_names`` names a rule that is not in the table.
    """
    rules = params.pop("rules", RING_CLOSE_RULES)
    require_contact = params.pop("require_scaffold_contact", True)
    min_rotatable_loss = int(params.pop("min_rotatable_loss", 1))
    if Chem is None:
        return []
    with _rdkit_quiet():
        parent = Chem.MolFromSmiles(smiles) if smiles else None
    if parent is None:
        return []
    parent_rings = _ring_count(parent)
    parent_rotatable = _rotatable_bonds(parent)

    scaffold_indices = scaffold_atom_indices(parent) if require_contact else set()
    contact_indices: Set[int] = set(scaffold_indices)
    for index in scaffold_indices:
        for neighbor in parent.GetAtomWithIdx(index).GetNeighbors():
            contact_indices.add(neighbor.GetIdx())

    def _touches_scaffold(indices: Set[int]) -> bool:
        if not require_contact or not contact_indices:
            return bool(indices)
        return bool(indices & contact_indices)

    def _closed(mol) -> bool:
        if _ring_count(mol) != parent_rings + 1:
            return False
        return parent_rotatable - _rotatable_bonds(mol) >= min_rotatable_loss

    return _apply_rules(smiles, rules, rng,
                        atom_filter=_touches_scaffold,
                        product_filter=_closed,
                        context="ring_close",
                        **params)


# --------------------------------------------------------------------------
# Third degree: peptidomimetic replacement
# --------------------------------------------------------------------------

def peptidomimetic_swap(smiles: str, rng: np.random.Generator, **params) -> List[str]:
    """
    Third-degree hop: replaces an amide bond with a classical bioisostere.

    **This is the bridge back to PepFlex's original domain.** A peptide produced
    by :func:`pepflex.peptide.assembly.assemble_peptide` is, as far as this module
    is concerned, just a molecule with several secondary amides in it. Applying
    this operator replaces one of them with a 1,2,3-triazole, an olefin, a
    sulfonamide, an ester, a retro-amide or an N-methyl amide -- the classical
    medicinal-chemistry exits from peptide space, which remove the
    protease-labile and permeability-limiting amide while preserving backbone
    spacing. Concretely, that means **a peptide can be evolved toward a small
    molecule inside a single pool**, with the same operator registry, the same
    round processor and the same evaluator holding both ends of the transition.

    Driven by :data:`PEPTIDOMIMETIC_RULES`, a documented and user-overridable
    SMARTS table. Unlike the other operators here it is *not* restricted to the
    Murcko scaffold: in a peptide the amides are the backbone, and the Murcko
    scaffold of a linear peptide is frequently empty.

    Args:
        smiles (str): The parent molecule's SMILES.
        rng (numpy.random.Generator): Generator for every random choice.
        **params: Optional keyword parameters:

            * ``n_products`` (int): Maximum products to return. Default 1.
            * ``rule_names`` (Sequence[str]): Restrict to these rules, e.g.
              ``["amide_to_triazole"]``.
            * ``rules`` (Sequence[ScaffoldRule]): Use this table instead.
            * ``max_heavy_atoms`` / ``min_heavy_atoms`` (int): Size guards.

    Returns:
        List[str]: Canonical SMILES of the peptidomimetic products, possibly
            empty. A molecule with no secondary amide yields nothing.

    Raises:
        KeyError: If ``rule_names`` names a rule that is not in the table.
    """
    rules = params.pop("rules", PEPTIDOMIMETIC_RULES)
    return _apply_rules(smiles, rules, rng,
                        context="peptidomimetic_swap",
                        **params)


# --------------------------------------------------------------------------
# Fourth degree: declared 2D approximation only
# --------------------------------------------------------------------------

def ring_system_swap_2d(smiles: str, rng: np.random.Generator, **params) -> List[str]:
    """
    A 2D ring-system replacement. **NOT fourth-degree scaffold hopping.**

    What this does: it looks up the parent's ring systems in
    :data:`RING_SYSTEM_SURROGATE_RULES_2D`, a hand-curated table of literature
    core replacements, and returns the products of the matching entries. The
    replacements preserve the attachment pattern (a para-disubstituted benzene is
    replaced by a surrogate substituted at its two bridgeheads) and are of
    comparable heavy-atom size.

    What this does **not** do, and what a real fourth-degree hop requires:

    * it computes no 3D conformer, no shape overlap, no volume, no
      pharmacophore fingerprint, and no alignment of any kind;
    * it therefore cannot verify that the replacement core presents the same
      pharmacophore in space, which is the *definition* of a topology-based hop
      in Sun et al. 2012;
    * it cannot discover a surrogate that is not already written in its table,
      so it does not search topology space -- it enumerates a reading list.

    **A genuine fourth-degree hop needs 3D shape and pharmacophore alignment**
    (conformer generation, shape-similarity scoring such as ROCS-style Gaussian
    overlap, and pharmacophore-feature matching). That now exists, in the
    optional 3D layer, as :func:`pepflex.molecule.shape_ops.topology_hop`, which
    measures both conditions and enforces 2D dissimilarity as well -- use that
    when you want a topology hop. It is **not** this function, and this function
    has not become it: nothing below computes a coordinate. Do not read this
    operator's output as topology-based scaffold hopping; read it as a cheap
    enumeration of known core replacements that a chemist still has to look at.
    The honest division of labour is that ``ring_system_swap_2d`` is fast and
    blind, ``topology_hop`` is slow and sighted but can only see candidates the
    2D operators -- this one included -- hand it.

    Note that, unlike :func:`heterocycle_swap`, this operator does **not**
    preserve the ring count: replacing a benzene by a bicyclo[1.1.1]pentane turns
    one ring into a bridged bicycle on purpose.

    Args:
        smiles (str): The parent molecule's SMILES.
        rng (numpy.random.Generator): Generator for every random choice.
        **params: Optional keyword parameters:

            * ``n_products`` (int): Maximum products to return. Default 1.
            * ``rules`` / ``rule_names``: Override or restrict
              :data:`RING_SYSTEM_SURROGATE_RULES_2D`.
            * ``max_heavy_atoms`` / ``min_heavy_atoms`` (int): Size guards.
            * ``require_scaffold`` (bool): Require the replaced ring system to be
              part of the Murcko scaffold. Default True.

    Returns:
        List[str]: Canonical SMILES of the products, possibly empty.

    Raises:
        KeyError: If ``rule_names`` names a rule that is not in the table.
    """
    rules = params.pop("rules", RING_SYSTEM_SURROGATE_RULES_2D)
    require_scaffold = params.pop("require_scaffold", True)
    if Chem is None:
        return []
    with _rdkit_quiet():
        parent = Chem.MolFromSmiles(smiles) if smiles else None
    if parent is None:
        return []
    scaffold_indices = scaffold_atom_indices(parent) if require_scaffold else None

    def _in_scaffold(indices: Set[int]) -> bool:
        if scaffold_indices is None:
            return True
        return bool(indices) and indices.issubset(scaffold_indices)

    return _apply_rules(smiles, rules, rng,
                        atom_filter=_in_scaffold,
                        context="ring_system_swap_2d",
                        **params)


# --------------------------------------------------------------------------
# Scaffold decoration
# --------------------------------------------------------------------------

def decorate_scaffold(smiles: str, rng: np.random.Generator, **params) -> List[str]:
    """
    Freezes the Bemis-Murcko scaffold and mutates only the substituents.

    Per the design note this is the most-requested operation in real work: hit
    optimisation at constant scaffold. The chemist has a core that binds and
    wants the periphery explored, not the core replaced.

    The contract is **verified, not assumed**. Every candidate's Murcko scaffold
    is recomputed and compared with the parent's, and any product whose scaffold
    differs is discarded -- so the guarantee holds even if a rule in
    :data:`DECORATION_RULES` is extended carelessly by a user. Note that adding a
    substituent to a core *atom* (fluorinating an aromatic C-H of the core, say)
    preserves the Murcko scaffold by construction, because the scaffold
    definition strips substituents: such a product is accepted, and correctly so.

    A molecule with no ring has no scaffold to freeze, so it returns nothing
    rather than silently decorating a chain.

    Args:
        smiles (str): The parent molecule's SMILES.
        rng (numpy.random.Generator): Generator for every random choice.
        **params: Optional keyword parameters:

            * ``n_products`` (int): Maximum products to return. Default 1.
            * ``rules`` / ``rule_names``: Override or restrict
              :data:`DECORATION_RULES`.
            * ``max_heavy_atoms`` / ``min_heavy_atoms`` (int): Size guards.

    Returns:
        List[str]: Canonical SMILES of the decorated products, every one of them
            carrying exactly the parent's Murcko scaffold. Possibly empty.

    Raises:
        KeyError: If ``rule_names`` names a rule that is not in the table.
    """
    rules = params.pop("rules", DECORATION_RULES)
    if Chem is None:
        return []
    with _rdkit_quiet():
        parent = Chem.MolFromSmiles(smiles) if smiles else None
    if parent is None:
        return []
    parent_scaffold = _murcko_smiles(parent)
    if not parent_scaffold:
        logger.debug("decorate_scaffold: %r has no Murcko scaffold to freeze.",
                     smiles)
        return []

    def _scaffold_preserved(mol) -> bool:
        return _murcko_smiles(mol) == parent_scaffold

    return _apply_rules(smiles, rules, rng,
                        product_filter=_scaffold_preserved,
                        context="decorate_scaffold",
                        **params)


# --------------------------------------------------------------------------
# Framework operator wrappers
# --------------------------------------------------------------------------

def _child_molecule(smiles: str, parent: Molecule, operator_name: str,
                    params: dict) -> Molecule:
    """
    Wraps a child SMILES in a ``Molecule`` carrying its lineage.

    Args:
        smiles (str): The child's canonical SMILES.
        parent (Molecule): The parent, whose identifier is recorded.
        operator_name (str): The operator name written into the history.
        params (dict): The operator parameters, recorded for traceability.

    Returns:
        Molecule: The child, with a history entry already appended.
    """
    child = Molecule(
        smiles,
        canonicalize=False,
        source_generation_params={"operator": operator_name,
                                  "parents": [parent.individual_id],
                                  "params": dict(params)},
    )
    child.add_history_entry(
        "mutation",
        {"operator": operator_name,
         "parents": [parent.individual_id],
         "parent_smiles": [parent.smiles]},
    )
    return child


class _ScaffoldMutator(Mutator):
    """
    Base wrapper turning a state-level scaffold function into a ``Mutator``.

    Subclasses set ``name`` and ``state_function``; everything else -- reading
    the parent's state, forwarding ``rng`` and ``params``, and wrapping the
    resulting SMILES into ``Molecule`` children with their lineage recorded --
    is identical across the family.

    The state-in/state-out ``apply_mutations`` adapter the round processor
    drives a mutation step with is inherited from
    :class:`pepflex.core.operators.Mutator`; ``individual_cls`` is what tells
    that chemistry-agnostic base to rebuild a ``Molecule`` from a bare SMILES.

    Attributes:
        state_function (Callable): The ``(smiles, rng, **params) -> List[str]``
            function this operator wraps.

    Class Attributes:
        individual_cls (type): ``Molecule``.
    """

    state_function: Optional[Callable[..., List[str]]] = None
    individual_cls = Molecule

    def __call__(self, individual: Molecule, rng: np.random.Generator,
                 **params) -> List[Molecule]:
        """
        Applies the wrapped scaffold operation to one molecule.

        Args:
            individual (Molecule): The parent, treated as read-only.
            rng (numpy.random.Generator): Generator for every random choice.
            **params: Forwarded verbatim to the wrapped state-level function.

        Returns:
            List[Molecule]: The children, possibly empty.

        Raises:
            KeyError: If ``rule_names`` names a rule absent from the table.
        """
        function = type(self).state_function
        smiles_list = function(individual.get_state(), rng, **params)
        return [_child_molecule(s, individual, self.name, params)
                for s in smiles_list]


class HeterocycleSwap(_ScaffoldMutator):
    """
    First-degree operator: ``Mutator`` wrapper around :func:`heterocycle_swap`.

    Registered as ``"heterocycle_swap"`` in
    :data:`~pepflex.core.operators.OPERATOR_REGISTRY`.
    """

    name = "heterocycle_swap"
    state_function = staticmethod(heterocycle_swap)


class RingOpen(_ScaffoldMutator):
    """
    Second-degree operator: ``Mutator`` wrapper around :func:`ring_open`.

    Registered as ``"ring_open"`` in
    :data:`~pepflex.core.operators.OPERATOR_REGISTRY`.
    """

    name = "ring_open"
    state_function = staticmethod(ring_open)


class RingClose(_ScaffoldMutator):
    """
    Second-degree operator: ``Mutator`` wrapper around :func:`ring_close`.

    Registered as ``"ring_close"`` in
    :data:`~pepflex.core.operators.OPERATOR_REGISTRY`.
    """

    name = "ring_close"
    state_function = staticmethod(ring_close)


class PeptidomimeticSwap(_ScaffoldMutator):
    """
    Third-degree operator: wrapper around :func:`peptidomimetic_swap`.

    Registered as ``"peptidomimetic_swap"`` in
    :data:`~pepflex.core.operators.OPERATOR_REGISTRY`. This is the operator that
    moves an individual from peptide space into small-molecule space.
    """

    name = "peptidomimetic_swap"
    state_function = staticmethod(peptidomimetic_swap)


class RingSystemSwap2D(_ScaffoldMutator):
    """
    Declared 2D approximation: wrapper around :func:`ring_system_swap_2d`.

    Registered as ``"ring_system_swap_2d"`` in
    :data:`~pepflex.core.operators.OPERATOR_REGISTRY`. The name carries the
    ``_2d`` suffix deliberately: this is **not** fourth-degree, topology-based
    scaffold hopping, which needs 3D shape and pharmacophore alignment and is
    registered separately as ``"topology_hop"`` by
    :mod:`pepflex.molecule.shape_ops`. See :func:`ring_system_swap_2d` for
    exactly what is and is not done here.
    """

    name = "ring_system_swap_2d"
    state_function = staticmethod(ring_system_swap_2d)


class DecorateScaffold(_ScaffoldMutator):
    """
    Constant-scaffold operator: wrapper around :func:`decorate_scaffold`.

    Registered as ``"decorate_scaffold"`` in
    :data:`~pepflex.core.operators.OPERATOR_REGISTRY`.
    """

    name = "decorate_scaffold"
    state_function = staticmethod(decorate_scaffold)


#: The registry keys under which this module's operators are published.
SCAFFOLD_OPERATOR_NAMES: Tuple[str, ...] = (
    "heterocycle_swap",
    "ring_open",
    "ring_close",
    "peptidomimetic_swap",
    "ring_system_swap_2d",
    "decorate_scaffold",
)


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


_register(HeterocycleSwap())
_register(RingOpen())
_register(RingClose())
_register(PeptidomimeticSwap())
_register(RingSystemSwap2D())
_register(DecorateScaffold())
