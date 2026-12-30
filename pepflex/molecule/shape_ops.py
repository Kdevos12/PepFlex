# -*- coding: utf-8 -*-

"""
Fourth-degree scaffold hopping: 3D shape, pharmacophore, and :func:`topology_hop`.

:mod:`pepflex.molecule.scaffold_ops` implements degrees 1-3 of the Sun et al.
scaffold-hopping taxonomy and ships a *declared* 2D surrogate in place of the
fourth. This module supplies what that surrogate could not: **the fourth degree
is defined by cores of different 2D connectivity that present a similar shape
and a similar pharmacophore in space**, so measuring it requires conformers,
rigid-body alignment and a 3D similarity. All three now exist, built on RDKit
alone -- no external shape engine, no licensed toolkit, no model file.

What a fourth-degree hop is, operationally
------------------------------------------

Two conditions, and *both* are enforced by :func:`topology_hop`:

* **high 3D similarity** to the parent -- shape overlap and pharmacophore
  feature agreement, after alignment;
* **low 2D similarity** to the parent -- Morgan (ECFP4-like) fingerprint
  Tanimoto below :data:`DEFAULT_MAX_2D_SIMILARITY`.

The second condition is the one that is easy to omit and fatal to omit. An
operator that proposes a close 2D analogue with a near-identical shape has
proposed a first-degree bioisostere wearing a fourth-degree label, and that is
precisely the failure mode this module guards against: every product of
:func:`topology_hop` is checked against the 2D threshold and discarded if it
fails, with no option to turn the check off.

Which RDKit tools, and why
--------------------------

*Alignment*: **Open3DAlign** (``rdMolAlign.GetO3A``), with
``rdMolAlign.GetCrippenO3A`` as the fallback when MMFF cannot type a molecule.
The alternative, ``rdMolAlign.AlignMol``, needs an atom map, which it derives
from a common substructure -- and two cores of *different connectivity* do not
have one. That is not a limitation to work around; it is the whole problem.
O3A matches atoms by MMFF atom type and local property rather than by shared
topology, which is exactly the right primitive for comparing a benzene with a
bicyclo[1.1.1]pentane.

*Shape score*: **``rdShapeHelpers.ShapeTanimotoDist``**, converted to a
similarity as ``1 - dist``. The other candidate, ``ShapeProtrudeDist``, is
*asymmetric* by design: it measures how much of the probe sticks out of the
reference, which answers "does A fit inside B" rather than "are A and B the
same size and shape". For a hop, "same shape" is the question, so Tanimoto is
the default; protrude is exposed through ``metric="protrude"`` for the fit-in
question, and is documented as asymmetric where it appears.

Shape Tanimoto is computed on a grid, so it is symmetric only to within the
grid spacing, and the alignment itself is directional (O3A moves the probe onto
the reference). :func:`shape_similarity` therefore scores **both directions and
returns the better overlay**, which makes the public metric symmetric by
construction rather than by luck.

*Pharmacophore*: RDKit's own feature factory over ``BaseFeatures.fdef`` from
``RDConfig.RDDataDir`` -- donors, acceptors, aromatic rings, hydrophobes and
the two ionisable families. Features are reduced to 3D centroids on the aligned
conformers and matched greedily within a distance tolerance, family by family;
the score is the Dice-style ``2 * matched / (n_probe + n_ref)``. A deliberate
choice was made *not* to use ``Generate.Gen2DFingerprint`` or the 3D
pharmacophore fingerprint: a fingerprint bins distances between feature pairs,
which measures the internal geometry of each molecule separately, whereas a hop
needs to know whether the features of the two molecules land *in the same place*
once overlaid. Matching positions after alignment answers that question
directly.

``rdMolDescriptors.GetUSRCAT`` was evaluated and rejected as the primary
metric: it is alignment-free, which makes it fast and attractive as a
pre-screen, but it summarises shape and atom types as moment distributions
rather than measuring an overlay, and it cannot say that two molecules'
acceptors coincide. It is a reasonable future pre-filter, not a replacement for
align-then-score.

What :func:`topology_hop` can and cannot discover
-------------------------------------------------

**It is a generate-and-filter operator, and its reach is exactly the reach of
its generators.** Candidates come from an iterated random walk over the
*already-registered 2D operators* -- the first-, second- and third-degree
scaffold operators, the 2D ring-system surrogate table, the Graph-GA mutations,
and the SELFIES point mutation when ``selfies`` is installed -- applied
``walk_steps`` times in sequence so that the accumulated 2D distance from the
parent is large enough to clear the fingerprint threshold. Each survivor is
then embedded and scored in 3D against the parent, and only those that are
simultaneously 3D-similar and 2D-dissimilar are returned.

So, plainly:

* it **can** find a core replacement reachable by composing two or three of
  those 2D transformations -- phenyl to bicyclo[1.1.1]pentane plus a ring-atom
  substitution, an amide to a triazole plus a ring opening, and so on -- and it
  verifies in 3D that the result really does occupy the parent's shape and
  present the parent's features;
* it **cannot** discover a core that none of those generators can reach. There
  is no 3D-driven *construction* step here: nothing proposes an atom placement
  from a shape. A topology that requires an unusual ring system absent from
  :data:`~pepflex.molecule.scaffold_ops.RING_SYSTEM_SURROGATE_RULES_2D` and
  unreachable by a few Graph-GA edits will not be found, however well it would
  have scored;
* it is therefore **not a search of chemical space.** It is a 3D re-scoring of
  a 2D neighbourhood. A shape-based virtual screen over a multi-million
  compound library -- the thing commercial ROCS-style tools do -- would find
  hops this operator structurally cannot, and nothing here substitutes for one.

That is the honest statement of a **partial** fourth-degree capability: the
*measurement* of fourth-degree character is genuine and complete, the
*generation* of candidates is a 2D neighbourhood walk, and the limiting factor
is the generation, not the measurement.

Failure is not a score
----------------------

A similarity these functions could not *measure* -- a structure ETKDG will not
embed, a pair on which both O3A variants fail -- is reported as **NaN**, not as
0.0. That is a deliberate change of contract: 0.0 is also what two completely
unalike molecules score, and on a *minimised* objective axis the failure value
then dominates every honest measurement, so the structures nothing could be
computed for win. :data:`DEFAULT_ON_FAILURE` states the case in full and
``on_failure="zero"`` restores the old value for a caller that needs it;
``full=True`` and :attr:`ShapeResult.aligned` are the sharper tool, since they
say which of the two happened instead of encoding it in the number.

Cost
----

Every candidate costs one conformer embedding plus ``n_probe * n_ref * 2``
alignments. With the defaults -- 3 conformers either side, 24 candidates
screened -- a hop on a drug-sized parent takes a few seconds on this 2-core
box. This is not an operator to put in the inner loop of a large GA without
thinking; use it sparingly, with a low weight, and rely on the conformer cache
in :mod:`pepflex.molecule.conformers`.

References:
    Sun, H.; Tawa, G.; Wallqvist, A. Classification of scaffold-hopping
    approaches. *Drug Discov. Today* 2012, 17, 44-57. -- the four-degree
    taxonomy, whose fourth degree this module addresses.

    Schneider, G.; Neidhart, W.; Giller, T.; Schmid, G. "Scaffold-hopping" by
    topological pharmacophore search: a contribution to virtual screening.
    *Angew. Chem. Int. Ed.* 1999, 38, 2894-2896. -- the term, and the
    pharmacophore basis of topology-based hopping.

    Tosco, P.; Balle, T.; Shiri, F. Open3DALIGN: an open-source software
    aimed at unsupervised ligand alignment. *J. Comput. Aided Mol. Des.* 2011,
    25, 777-783. DOI: 10.1007/s10822-011-9462-9 -- the O3A algorithm used for
    every alignment here.

    Tosco, P.; Balle, T. Open3DQSAR: a new open-source software aimed at
    high-throughput chemometric analysis of molecular interaction fields.
    *J. Mol. Model.* 2011, 17, 201-208.

    Grant, J. A.; Gallardo, M. A.; Pickup, B. T. A fast method of molecular
    shape comparison: a simple application of a Gaussian description of
    molecular shape. *J. Comput. Chem.* 1996, 17, 1653-1666. -- the Gaussian
    shape-overlap formulation that shape Tanimoto approximates.

    Rush, T. S.; Grant, J. A.; Mosyak, L.; Nicholls, A. A shape-based 3-D
    scaffold hopping method and its application to a bacterial protein-protein
    interaction. *J. Med. Chem.* 2005, 48, 1489-1495. -- shape-based scaffold
    hopping as a method, and the benchmark this module is a small open echo of.

    Gund, P. Three-dimensional pharmacophoric pattern searching. *Prog. Mol.
    Subcell. Biol.* 1977, 5, 117-143. -- the pharmacophore concept being
    matched.

    Rogers, D.; Hahn, M. Extended-connectivity fingerprints. *J. Chem. Inf.
    Model.* 2010, 50, 742-754. -- the Morgan/ECFP fingerprint used for the 2D
    dissimilarity guard.

    Maggiora, G.; Vogt, M.; Stumpfe, D.; Bajorath, J. Molecular similarity in
    medicinal chemistry. *J. Med. Chem.* 2014, 57, 3186-3204. -- the basis for
    reading an ECFP4 Tanimoto below roughly 0.4 as "not a close analogue".

    Stepan, A. F. et al. Application of the bicyclo[1.1.1]pentane motif as a
    nonclassical phenyl ring bioisostere. *J. Med. Chem.* 2012, 55, 3414-3424.
    -- the reference hop this module's test suite measures itself against.

    Ertl, P. et al.; and Jensen, J. H. *Chem. Sci.* 2019, 10, 3567-3572. --
    the attempt/sanitize/discard operator discipline inherited from the rest of
    this package.
"""

import logging
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.operators import OPERATOR_REGISTRY, Mutator
from .conformers import (ConformerEnsemble, ConformerParams, conformer_ensemble,
                         seed_from_rng)
from .molecule import Molecule, canonical_smiles

logger = logging.getLogger(__name__)

try:
    from rdkit import Chem, DataStructs, rdBase
    from rdkit.Chem import (AllChem, ChemicalFeatures, RDConfig,
                            rdFingerprintGenerator, rdMolAlign,
                            rdMolDescriptors, rdShapeHelpers)
except ImportError:  # pragma: no cover - exercised only without RDKit
    Chem = DataStructs = rdBase = None
    AllChem = ChemicalFeatures = RDConfig = rdFingerprintGenerator = None
    rdMolAlign = rdMolDescriptors = rdShapeHelpers = None

__all__ = [
    "DEFAULT_SHAPE_WEIGHT",
    "DEFAULT_FEATURE_TOLERANCE",
    "DEFAULT_PHARMACOPHORE_FAMILIES",
    "DEFAULT_MIN_3D_SIMILARITY",
    "DEFAULT_MAX_2D_SIMILARITY",
    "DEFAULT_MAX_HEAVY_ATOM_CHANGE",
    "DEFAULT_MORGAN_RADIUS",
    "DEFAULT_MORGAN_BITS",
    "ON_FAILURE_MODES",
    "DEFAULT_ON_FAILURE",
    "ShapeResult",
    "feature_factory",
    "pharmacophore_features",
    "fingerprint_similarity_2d",
    "align_pair",
    "shape_similarity",
    "pharmacophore_similarity",
    "combined_similarity",
    "TOPOLOGY_CANDIDATE_GENERATORS",
    "topology_candidates",
    "topology_hop",
    "TopologyHop",
    "SHAPE_OPERATOR_NAMES",
]


#: Weight of the shape term in :func:`combined_similarity`; the pharmacophore
#: term takes ``1 - DEFAULT_SHAPE_WEIGHT``. Equal weighting is the default
#: because the fourth degree is defined by *both* conditions and there is no
#: principled reason, absent a target, to privilege one. Pass ``shape_weight``
#: to use shape alone (1.0) or the pharmacophore alone (0.0).
DEFAULT_SHAPE_WEIGHT: float = 0.5

#: Distance in angstrom within which two pharmacophore features of the same
#: family, on aligned conformers, count as matched. 1.5 A is the usual
#: pharmacophore-model tolerance: tight enough that a donor two bonds away does
#: not count, loose enough to survive the geometric slop of an MMFF minimum.
DEFAULT_FEATURE_TOLERANCE: float = 1.5

#: Feature families scored by default. ``ZnBinder`` is excluded: it is a
#: metalloenzyme-specific family that overlaps heavily with ``Acceptor`` and
#: would double-count carboxylates and hydroxamates.
DEFAULT_PHARMACOPHORE_FAMILIES: Tuple[str, ...] = (
    "Donor", "Acceptor", "Aromatic", "Hydrophobe", "LumpedHydrophobe",
    "PosIonizable", "NegIonizable",
)

#: Minimum combined 3D similarity for a :func:`topology_hop` product. 0.55 is
#: calibrated against the measured reference hop: paracetamol to its
#: bicyclo[1.1.1]pentane analogue (Stepan et al. 2012) scores 0.73 combined,
#: while paracetamol against hexadecane -- same heavy-atom count, unrelated
#: shape -- scores 0.38. A threshold between those two is what separates a hop
#: from a coincidence.
DEFAULT_MIN_3D_SIMILARITY: float = 0.55

#: Maximum Morgan-fingerprint Tanimoto for a :func:`topology_hop` product. An
#: ECFP4 Tanimoto above roughly 0.4 is conventionally read as "close analogue"
#: (Maggiora et al. 2014); a product at or above this value is a bioisostere,
#: not a topology hop, and is discarded.
DEFAULT_MAX_2D_SIMILARITY: float = 0.40

#: Maximum fractional change in heavy-atom count a :func:`topology_hop`
#: product may show relative to its parent. A topology hop replaces a core; it
#: does not delete half the molecule. Without this guard the candidate walk
#: happily proposes a *fragment* of the parent, which scores well on
#: pharmacophore agreement (its features are a subset of the parent's, all in
#: the right places) and is plainly not a hop. 0.25 allows a benzene-to-
#: bicyclopentane kind of change and rejects a truncation.
DEFAULT_MAX_HEAVY_ATOM_CHANGE: float = 0.25

#: Morgan fingerprint radius for the 2D guard. Radius 2 is ECFP4.
DEFAULT_MORGAN_RADIUS: int = 2

#: Morgan fingerprint length for the 2D guard.
DEFAULT_MORGAN_BITS: int = 2048

#: Accepted values of the ``on_failure`` argument of :func:`shape_similarity`,
#: :func:`pharmacophore_similarity` and :func:`combined_similarity`.
ON_FAILURE_MODES: Tuple[str, ...] = ("nan", "zero")

#: What the scalar-returning similarity functions return when the comparison
#: **could not be made at all** -- a conformer that would not embed, or a pair
#: on which both O3A variants failed.
#:
#: **This default changed, deliberately, and it is a breaking change.** These
#: functions used to return ``0.0`` for that case, which is the same value they
#: return for two molecules that genuinely do not resemble each other. The two
#: are not the same thing, and conflating them is not merely untidy: on a
#: *minimised* Pareto axis -- an anti-target similarity, the obvious use for
#: these functions -- a 0.0 embedding failure is the **best** attainable score,
#: so a structure that could not be measured dominates every structure that
#: could. That is not hypothetical; it put an unembeddable molecule on a
#: reported Pareto front, and ``nan_policy="worst"`` could not intervene
#: because the value was a real 0.0 rather than a NaN.
#:
#: ``"nan"`` therefore makes a failure a NaN, which
#: :data:`pepflex.core.pareto.NAN_POLICIES` was built to handle and which is
#: never the best value on any axis in either direction. Pass
#: ``on_failure="zero"`` for the old behaviour where a caller does arithmetic
#: on the result and cannot tolerate a NaN; ``full=True`` is the better answer
#: there, since :attr:`ShapeResult.aligned` says outright which case it is.
DEFAULT_ON_FAILURE: str = "nan"


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ShapeResult:
    """
    The outcome of comparing two conformer ensembles in 3D.

    Attributes:
        shape (float): Shape similarity of the best overlay, in ``[0, 1]``.
        pharmacophore (float): Pharmacophore-feature similarity of that same
            overlay, in ``[0, 1]``.
        combined (float): The weighted combination that the overlay was chosen
            to maximise.
        shape_weight (float): The weight used, recorded so a stored result is
            interpretable later.
        probe_conf (int): Conformer id of the probe in the best overlay, or -1.
        ref_conf (int): Conformer id of the reference in the best overlay,
            or -1.
        n_alignments (int): How many overlays were evaluated, for cost
            accounting.
        aligned (bool): Whether any alignment succeeded at all. False means the
            scores are zero because nothing could be compared, not because the
            molecules differ. This is the flag the scalar-returning functions
            consult: with the default ``on_failure="nan"`` they return NaN
            exactly when this is False (see :data:`DEFAULT_ON_FAILURE`).
    """

    shape: float = 0.0
    pharmacophore: float = 0.0
    combined: float = 0.0
    shape_weight: float = DEFAULT_SHAPE_WEIGHT
    probe_conf: int = -1
    ref_conf: int = -1
    n_alignments: int = 0
    aligned: bool = False


# --------------------------------------------------------------------------
# Pharmacophore features
# --------------------------------------------------------------------------

_FEATURE_FACTORY = None


def feature_factory():
    """
    Returns RDKit's shipped pharmacophore feature factory, built once.

    The definitions come from ``BaseFeatures.fdef`` in ``RDConfig.RDDataDir``,
    which is RDKit's own data directory, so no SMARTS are vendored here and the
    families follow RDKit's maintained definitions.

    Returns:
        Optional[ChemicalFeatures.MolChemicalFeatureFactory]: The factory, or
            None when RDKit or the definition file is unavailable.
    """
    global _FEATURE_FACTORY
    if _FEATURE_FACTORY is None:
        if ChemicalFeatures is None or RDConfig is None:  # pragma: no cover
            return None
        path = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
        if not os.path.exists(path):  # pragma: no cover - broken install
            logger.debug("BaseFeatures.fdef not found at %s.", path)
            return None
        try:
            _FEATURE_FACTORY = ChemicalFeatures.BuildFeatureFactory(path)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("Could not build the feature factory: %s", exc)
            return None
    return _FEATURE_FACTORY


def pharmacophore_features(
        mol: Any, conf_id: int = -1,
        families: Sequence[str] = DEFAULT_PHARMACOPHORE_FAMILIES
) -> Dict[str, List["np.ndarray"]]:
    """
    Extracts pharmacophore features of one conformer as 3D centroids.

    A multi-atom feature -- an aromatic ring, a lumped hydrophobe -- is
    represented by the centroid RDKit computes for it, which is the point a
    pharmacophore model would place.

    Args:
        mol (Chem.Mol): A molecule carrying at least one conformer.
        conf_id (int): Which conformer to use. -1 is RDKit's default conformer.
        families (Sequence[str]): Feature families to keep.

    Returns:
        Dict[str, List[numpy.ndarray]]: Family name to a list of ``(3,)``
            position arrays. Empty when features cannot be computed.
    """
    factory = feature_factory()
    if factory is None or mol is None:
        return {}
    wanted = set(families)
    out: Dict[str, List["np.ndarray"]] = {}
    try:
        feats = factory.GetFeaturesForMol(mol, confId=int(conf_id))
    except Exception as exc:
        logger.debug("Feature perception failed: %s", exc)
        return {}
    for feat in feats:
        family = feat.GetFamily()
        if family not in wanted:
            continue
        pos = feat.GetPos()
        out.setdefault(family, []).append(
            np.array([pos.x, pos.y, pos.z], dtype=float))
    return out


def _feature_match_score(probe: Dict[str, List["np.ndarray"]],
                         ref: Dict[str, List["np.ndarray"]],
                         tolerance: float) -> float:
    """
    Scores two feature sets by greedy within-family nearest-neighbour matching.

    Family by family, each probe feature claims the nearest unclaimed reference
    feature of its family that lies within ``tolerance``. The score is
    ``2 * matched / (n_probe + n_ref)``, a Dice coefficient over features: it is
    1.0 only when every feature on both sides is matched, and it is penalised
    both for a feature the probe lacks and for one it has in excess.

    The matching is greedy rather than optimal (no Hungarian assignment). On
    the feature counts a drug-sized molecule produces -- typically under ten
    per family -- the two agree in practice, and greedy is cheap enough to run
    inside an alignment loop.

    Args:
        probe (Dict[str, List[numpy.ndarray]]): Probe features by family.
        ref (Dict[str, List[numpy.ndarray]]): Reference features by family.
        tolerance (float): Maximum match distance in angstrom.

    Returns:
        float: The Dice score in ``[0, 1]``. 0.0 when neither side has a
            feature, which is the conservative reading of "nothing to agree on".
    """
    families = set(probe) | set(ref)
    matched = 0
    total = 0
    for family in families:
        a_list = probe.get(family, [])
        b_list = ref.get(family, [])
        total += len(a_list) + len(b_list)
        claimed: set = set()
        for a_pos in a_list:
            best_j = None
            best_d = float(tolerance)
            for j, b_pos in enumerate(b_list):
                if j in claimed:
                    continue
                dist = float(np.linalg.norm(a_pos - b_pos))
                if dist < best_d:
                    best_d = dist
                    best_j = j
            if best_j is not None:
                claimed.add(best_j)
                matched += 2
    return (matched / total) if total else 0.0


# --------------------------------------------------------------------------
# 2D guard
# --------------------------------------------------------------------------

_MORGAN_GENERATORS: Dict[Tuple[int, int], Any] = {}


def _morgan_generator(radius: int, n_bits: int):
    """
    Returns a cached Morgan fingerprint generator.

    ``rdFingerprintGenerator`` is used rather than the older
    ``rdMolDescriptors.GetMorganFingerprintAsBitVect``, which RDKit 2026.09
    deprecates loudly; a generator is also cheaper to reuse than to rebuild per
    comparison, and this function is called once per candidate.

    Args:
        radius (int): Morgan radius.
        n_bits (int): Fingerprint length.

    Returns:
        The generator.
    """
    key = (radius, n_bits)
    if key not in _MORGAN_GENERATORS:
        _MORGAN_GENERATORS[key] = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius, fpSize=n_bits)
    return _MORGAN_GENERATORS[key]


def fingerprint_similarity_2d(a: Any, b: Any,
                              radius: int = DEFAULT_MORGAN_RADIUS,
                              n_bits: int = DEFAULT_MORGAN_BITS) -> float:
    """
    Returns the Morgan-fingerprint Tanimoto similarity of two structures.

    This is the **2D dissimilarity guard** of :func:`topology_hop`. It exists so
    that a product which merely swaps a methyl for an ethyl cannot be presented
    as a topology hop.

    Args:
        a (Any): SMILES string, ``Mol`` or ``Molecule``.
        b (Any): SMILES string, ``Mol`` or ``Molecule``.
        radius (int): Morgan radius. 2 corresponds to ECFP4.
        n_bits (int): Fingerprint length.

    Returns:
        float: Tanimoto similarity in ``[0, 1]``, or 1.0 when either structure
            cannot be parsed -- the conservative value, since 1.0 fails the
            dissimilarity guard and an unparseable candidate is dropped.
    """
    mol_a, mol_b = _to_mol(a), _to_mol(b)
    if mol_a is None or mol_b is None or rdFingerprintGenerator is None:
        return 1.0
    try:
        generator = _morgan_generator(int(radius), int(n_bits))
        fp_a = generator.GetFingerprint(mol_a)
        fp_b = generator.GetFingerprint(mol_b)
        return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Fingerprint comparison failed: %s", exc)
        return 1.0


def _to_mol(obj: Any) -> Optional[Any]:
    """
    Coerces a SMILES string, a ``Molecule`` or an RDKit ``Mol`` into a ``Mol``.

    Args:
        obj (Any): The input.

    Returns:
        Optional[Chem.Mol]: The molecule, or None.
    """
    if Chem is None or obj is None:
        return None
    if isinstance(obj, Chem.Mol):
        return obj
    smiles = obj if isinstance(obj, str) else getattr(obj, "smiles", None)
    if not isinstance(smiles, str) or not smiles:
        return None
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:  # pragma: no cover - defensive
        return None


def _quiet():
    """
    Returns a context manager silencing RDKit's logger for its duration.

    Returns:
        A context manager.
    """
    if rdBase is None:  # pragma: no cover
        import contextlib
        return contextlib.nullcontext()
    return rdBase.BlockLogs()


# --------------------------------------------------------------------------
# Alignment and scoring
# --------------------------------------------------------------------------

def align_pair(probe: Any, ref: Any, probe_conf: int, ref_conf: int) -> bool:
    """
    Aligns one probe conformer onto one reference conformer, in place.

    Open3DAlign with MMFF atom types is tried first; ``GetCrippenO3A``, which
    needs only Crippen logP/MR contributions, is the fallback for molecules
    MMFF cannot type -- the boron- and arsenic-containing products this
    package's graph operators build.

    **The probe is modified.** Pass a copy; see
    :meth:`~pepflex.molecule.conformers.ConformerEnsemble.copy`.

    Args:
        probe (Chem.Mol): The molecule that is moved.
        ref (Chem.Mol): The molecule that stays put.
        probe_conf (int): Conformer id on the probe.
        ref_conf (int): Conformer id on the reference.

    Returns:
        bool: True when an alignment was applied, False when both O3A variants
            failed -- in which case the probe is left untouched.
    """
    if rdMolAlign is None or probe is None or ref is None:
        return False
    with _quiet():
        for getter in (rdMolAlign.GetO3A, rdMolAlign.GetCrippenO3A):
            try:
                o3a = getter(probe, ref, prbCid=int(probe_conf),
                             refCid=int(ref_conf))
                o3a.Align()
                return True
            except Exception:
                continue
    logger.debug("Both O3A variants failed on this pair; no alignment applied.")
    return False


def _raw_shape(probe: Any, ref: Any, probe_conf: int, ref_conf: int,
               metric: str, grid_spacing: float, vdw_scale: float) -> float:
    """
    Scores the shape overlap of two conformers as they currently sit.

    Args:
        probe (Chem.Mol): Probe molecule.
        ref (Chem.Mol): Reference molecule.
        probe_conf (int): Probe conformer id.
        ref_conf (int): Reference conformer id.
        metric (str): ``"tanimoto"`` or ``"protrude"``. The protrude variant
            is computed with ``allowReordering=False``, so it stays asymmetric.
        grid_spacing (float): Grid spacing in angstrom.
        vdw_scale (float): Scale applied to van der Waals radii.

    Returns:
        float: Similarity in ``[0, 1]``, 0.0 on failure.
    """
    if rdShapeHelpers is None:
        return 0.0
    try:
        with _quiet():
            if metric == "tanimoto":
                dist = rdShapeHelpers.ShapeTanimotoDist(
                    probe, ref, confId1=int(probe_conf),
                    confId2=int(ref_conf), gridSpacing=float(grid_spacing),
                    vdwScale=float(vdw_scale))
            else:
                # allowReordering defaults to True, which silently swaps the
                # two molecules so the larger becomes the reference -- making
                # RDKit's protrude distance symmetric and destroying the one
                # property it is wanted for. It is turned off here, and
                # symmetry is reinstated, where asked for, by scoring both
                # directions in _compare.
                dist = rdShapeHelpers.ShapeProtrudeDist(
                    probe, ref, confId1=int(probe_conf),
                    confId2=int(ref_conf), gridSpacing=float(grid_spacing),
                    vdwScale=float(vdw_scale), allowReordering=False)
        return max(0.0, min(1.0, 1.0 - float(dist)))
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Shape scoring failed: %s", exc)
        return 0.0


def _ensemble_for(obj: Any, rng: Optional[np.random.Generator],
                  conformer_params: Optional[ConformerParams],
                  conformer_overrides: dict) -> ConformerEnsemble:
    """
    Resolves an argument to a conformer ensemble, accepting one directly.

    Args:
        obj (Any): A ``ConformerEnsemble``, SMILES string, ``Mol`` or
            ``Molecule``.
        rng (Optional[numpy.random.Generator]): Seed source for embedding.
        conformer_params (Optional[ConformerParams]): Embedding parameters.
        conformer_overrides (dict): Per-call embedding overrides.

    Returns:
        ConformerEnsemble: The ensemble, possibly empty.
    """
    if isinstance(obj, ConformerEnsemble):
        return obj
    return conformer_ensemble(obj, conformer_params, rng,
                              **conformer_overrides)


def _compare(probe_obj: Any, ref_obj: Any, shape_weight: float,
             metric: str, tolerance: float,
             families: Sequence[str], grid_spacing: float, vdw_scale: float,
             symmetric: bool, align: bool,
             rng: Optional[np.random.Generator],
             conformer_params: Optional[ConformerParams],
             conformer_overrides: dict) -> ShapeResult:
    """
    Scores every conformer pair of two ensembles and keeps the best overlay.

    Args:
        probe_obj (Any): Probe, as an ensemble or anything embeddable.
        ref_obj (Any): Reference, likewise.
        shape_weight (float): Weight of the shape term.
        metric (str): ``"tanimoto"`` or ``"protrude"``.
        tolerance (float): Pharmacophore match tolerance in angstrom.
        families (Sequence[str]): Feature families to score.
        grid_spacing (float): Shape grid spacing.
        vdw_scale (float): Shape van der Waals scale.
        symmetric (bool): Also score with the roles reversed and keep the
            better overlay, which makes the result symmetric by construction.
        align (bool): Align before scoring. False measures the raw overlap of
            the stored coordinates, which is what the "alignment improves the
            score" test compares against.
        rng (Optional[numpy.random.Generator]): Seed source for embedding.
        conformer_params (Optional[ConformerParams]): Embedding parameters.
        conformer_overrides (dict): Per-call embedding overrides.

    Returns:
        ShapeResult: The best overlay found, or an unaligned zero result.
    """
    a = _ensemble_for(probe_obj, rng, conformer_params, conformer_overrides)
    b = _ensemble_for(ref_obj, rng, conformer_params, conformer_overrides)
    if not a or not b:
        logger.debug("Cannot compare: at least one ensemble is empty.")
        return ShapeResult(shape_weight=shape_weight)

    directions = [(a, b, False)]
    if symmetric:
        directions.append((b, a, True))

    best = ShapeResult(shape_weight=shape_weight)
    n_alignments = 0
    for probe_ens, ref_ens, flipped in directions:
        # Align mutates the probe, so never touch the shared cached object.
        probe_mol = Chem.Mol(probe_ens.mol)
        ref_mol = ref_ens.mol
        for p_cid in probe_ens.conf_ids:
            for r_cid in ref_ens.conf_ids:
                n_alignments += 1
                aligned = align_pair(probe_mol, ref_mol, p_cid,
                                     r_cid) if align else True
                shape = _raw_shape(probe_mol, ref_mol, p_cid, r_cid, metric,
                                   grid_spacing, vdw_scale)
                if shape_weight >= 1.0:
                    pharm = 0.0
                else:
                    pharm = _feature_match_score(
                        pharmacophore_features(probe_mol, p_cid, families),
                        pharmacophore_features(ref_mol, r_cid, families),
                        tolerance)
                combined = shape_weight * shape + (1.0 - shape_weight) * pharm
                if combined > best.combined or not best.aligned:
                    best = ShapeResult(
                        shape=shape, pharmacophore=pharm, combined=combined,
                        shape_weight=shape_weight,
                        probe_conf=r_cid if flipped else p_cid,
                        ref_conf=p_cid if flipped else r_cid,
                        n_alignments=n_alignments, aligned=bool(aligned))
    return ShapeResult(shape=best.shape, pharmacophore=best.pharmacophore,
                       combined=best.combined, shape_weight=shape_weight,
                       probe_conf=best.probe_conf, ref_conf=best.ref_conf,
                       n_alignments=n_alignments, aligned=best.aligned)


def _check_on_failure(on_failure: str) -> str:
    """
    Validates the ``on_failure`` mode, before anything expensive happens.

    Args:
        on_failure (str): The mode to check.

    Returns:
        str: ``on_failure``, unchanged.

    Raises:
        ValueError: If it is not one of :data:`ON_FAILURE_MODES`.
    """
    if on_failure not in ON_FAILURE_MODES:
        raise ValueError(
            f"on_failure must be one of {list(ON_FAILURE_MODES)}; got "
            f"{on_failure!r}."
        )
    return on_failure


def _scalar(result: "ShapeResult", attribute: str, on_failure: str) -> float:
    """
    Projects a :class:`ShapeResult` onto one scalar, honouring ``on_failure``.

    This is the single place where "could not be measured" is turned into a
    number, so the three public similarity functions cannot drift apart.

    Args:
        result (ShapeResult): The comparison outcome.
        attribute (str): Which field to read: ``"shape"``,
            ``"pharmacophore"`` or ``"combined"``.
        on_failure (str): One of :data:`ON_FAILURE_MODES`. ``"nan"`` returns
            ``float("nan")`` when ``result.aligned`` is False; ``"zero"``
            returns the stored 0.0, which is the pre-1.0 behaviour.

    Returns:
        float: The scalar score.

    Raises:
        ValueError: If ``on_failure`` is not one of :data:`ON_FAILURE_MODES`.
    """
    _check_on_failure(on_failure)
    if not result.aligned and on_failure == "nan":
        return float("nan")
    return float(getattr(result, attribute))


def shape_similarity(a: Any, b: Any, rng: Optional[np.random.Generator] = None,
                     metric: str = "tanimoto", align: bool = True,
                     symmetric: bool = True, grid_spacing: float = 0.5,
                     vdw_scale: float = 0.8,
                     conformer_params: Optional[ConformerParams] = None,
                     full: bool = False, on_failure: str = DEFAULT_ON_FAILURE,
                     **conformer_overrides):
    """
    Returns the 3D shape similarity of two structures, aligning them first.

    Every conformer of one against every conformer of the other is aligned with
    Open3DAlign and scored; the best overlay wins. With ``symmetric=True``
    (the default) both role assignments are tried, which removes the directional
    bias of the alignment and the small grid asymmetry of the shape score.

    Args:
        a (Any): A ``ConformerEnsemble``, SMILES string, ``Mol`` or
            ``Molecule``. Given anything but an ensemble, one is fetched from
            the cache in :mod:`pepflex.molecule.conformers`.
        b (Any): The other structure, likewise.
        rng (Optional[numpy.random.Generator]): Seed source for any embedding
            this call triggers.
        metric (str): ``"tanimoto"`` for symmetric shape overlap, or
            ``"protrude"`` for the **asymmetric** "does the probe fit inside
            the reference" measure. RDKit's own ``allowReordering`` default,
            which quietly makes protrude symmetric by swapping the arguments,
            is turned off; so ``symmetric=False`` gives a genuinely directional
            score, and ``symmetric=True`` reports the better of the two
            directions, which is rarely what a protrude question wants.
        align (bool): Align before scoring. False scores the stored coordinates
            as they sit.
        symmetric (bool): Score both directions and keep the better overlay.
        grid_spacing (float): Shape grid spacing in angstrom.
        vdw_scale (float): Scale applied to van der Waals radii.
        conformer_params (Optional[ConformerParams]): Embedding parameters.
        full (bool): Return the whole :class:`ShapeResult` instead of a float.
        on_failure (str): What the scalar return is when the comparison could
            not be made -- see :data:`DEFAULT_ON_FAILURE`. ``"nan"`` (the
            default) returns ``float("nan")``; ``"zero"`` returns ``0.0``, the
            behaviour of this function before that default changed. Ignored
            when ``full`` is set, since a :class:`ShapeResult` already carries
            :attr:`~ShapeResult.aligned`.
        **conformer_overrides: Any ``ConformerParams`` field, e.g.
            ``num_confs=3``.

    Returns:
        Union[float, ShapeResult]: The shape similarity in ``[0, 1]``, or the
            full result when ``full`` is set. **NaN** when either structure
            cannot be embedded or no alignment succeeded -- that is a failure
            to measure, not a measurement of 0.0; pass ``on_failure="zero"``
            for the old value.

    Raises:
        ValueError: If ``metric`` is not ``"tanimoto"`` or ``"protrude"``, or
            ``on_failure`` is not one of :data:`ON_FAILURE_MODES`.
    """
    if metric not in ("tanimoto", "protrude"):
        raise ValueError(
            f"metric must be 'tanimoto' or 'protrude'; got {metric!r}.")
    _check_on_failure(on_failure)
    result = _compare(a, b, 1.0, metric, DEFAULT_FEATURE_TOLERANCE,
                      DEFAULT_PHARMACOPHORE_FAMILIES, grid_spacing, vdw_scale,
                      symmetric, align, rng, conformer_params,
                      conformer_overrides)
    return result if full else _scalar(result, "shape", on_failure)


def pharmacophore_similarity(
        a: Any, b: Any, rng: Optional[np.random.Generator] = None,
        tolerance: float = DEFAULT_FEATURE_TOLERANCE,
        families: Sequence[str] = DEFAULT_PHARMACOPHORE_FAMILIES,
        align: bool = True, symmetric: bool = True,
        conformer_params: Optional[ConformerParams] = None,
        full: bool = False, on_failure: str = DEFAULT_ON_FAILURE,
        **conformer_overrides):
    """
    Returns the 3D pharmacophore-feature similarity of two structures.

    Features are perceived with RDKit's shipped ``BaseFeatures.fdef``, reduced
    to centroids, and matched family by family within ``tolerance`` angstrom
    **after alignment** -- the question being whether the two molecules put the
    same features in the same places, not whether they contain the same
    features.

    Shape alone is not a fourth-degree hop and neither is this alone; see
    :func:`combined_similarity`, which is what :func:`topology_hop` uses.

    Args:
        a (Any): A ``ConformerEnsemble``, SMILES string, ``Mol`` or
            ``Molecule``.
        b (Any): The other structure.
        rng (Optional[numpy.random.Generator]): Seed source for embedding.
        tolerance (float): Match distance in angstrom.
        families (Sequence[str]): Feature families to score.
        align (bool): Align before matching. With False the two molecules sit
            in whatever frames they were embedded in and the score is close to
            meaningless; it exists for the test that alignment matters.
        symmetric (bool): Score both directions and keep the better overlay.
        conformer_params (Optional[ConformerParams]): Embedding parameters.
        full (bool): Return the whole :class:`ShapeResult`.
        on_failure (str): What the scalar return is when the comparison could
            not be made -- see :data:`DEFAULT_ON_FAILURE`. ``"nan"`` (the
            default) returns ``float("nan")``; ``"zero"`` returns ``0.0``.
        **conformer_overrides: Any ``ConformerParams`` field.

    Returns:
        Union[float, ShapeResult]: Dice-style feature agreement in ``[0, 1]``,
            or the full result when ``full`` is set. **NaN** when neither
            structure could be embedded or no alignment succeeded; see
            :data:`DEFAULT_ON_FAILURE` for why that is not 0.0.

    Raises:
        ValueError: If ``on_failure`` is not one of :data:`ON_FAILURE_MODES`.
    """
    _check_on_failure(on_failure)
    result = _compare(a, b, 0.0, "tanimoto", tolerance, families, 0.5, 0.8,
                      symmetric, align, rng, conformer_params,
                      conformer_overrides)
    return result if full else _scalar(result, "pharmacophore", on_failure)


def combined_similarity(
        a: Any, b: Any, rng: Optional[np.random.Generator] = None,
        shape_weight: float = DEFAULT_SHAPE_WEIGHT,
        tolerance: float = DEFAULT_FEATURE_TOLERANCE,
        families: Sequence[str] = DEFAULT_PHARMACOPHORE_FAMILIES,
        metric: str = "tanimoto", align: bool = True, symmetric: bool = True,
        grid_spacing: float = 0.5, vdw_scale: float = 0.8,
        conformer_params: Optional[ConformerParams] = None,
        full: bool = False, on_failure: str = DEFAULT_ON_FAILURE,
        **conformer_overrides):
    """
    Returns the weighted shape-plus-pharmacophore similarity of two structures.

    The combination is a plain convex blend,
    ``shape_weight * shape + (1 - shape_weight) * pharmacophore``, and the
    overlay returned is the one that **maximises that blend** rather than shape
    alone -- which matters, because the geometrically best shape overlay is not
    always the one that puts the donors on top of each other.

    Setting ``shape_weight`` to 1.0 or 0.0 reduces this to shape or
    pharmacophore alone, so the two components are usable individually without
    a second entry point.

    Args:
        a (Any): A ``ConformerEnsemble``, SMILES string, ``Mol`` or
            ``Molecule``.
        b (Any): The other structure.
        rng (Optional[numpy.random.Generator]): Seed source for embedding.
        shape_weight (float): Weight of the shape term, in ``[0, 1]``.
        tolerance (float): Pharmacophore match distance in angstrom.
        families (Sequence[str]): Feature families to score.
        metric (str): ``"tanimoto"`` or ``"protrude"``.
        align (bool): Align before scoring.
        symmetric (bool): Score both directions and keep the better overlay.
        grid_spacing (float): Shape grid spacing in angstrom.
        vdw_scale (float): van der Waals scale for the shape grid.
        conformer_params (Optional[ConformerParams]): Embedding parameters.
        full (bool): Return the whole :class:`ShapeResult`.
        on_failure (str): What the scalar return is when the comparison could
            not be made -- see :data:`DEFAULT_ON_FAILURE`. ``"nan"`` (the
            default) returns ``float("nan")``; ``"zero"`` returns ``0.0``, the
            behaviour of this function before that default changed.
        **conformer_overrides: Any ``ConformerParams`` field.

    Returns:
        Union[float, ShapeResult]: The combined similarity in ``[0, 1]``, or
            the full result when ``full`` is set. **NaN** when either structure
            cannot be embedded or no alignment succeeded. That case used to be
            reported as 0.0, indistinguishably from "these two molecules do not
            resemble each other"; :data:`DEFAULT_ON_FAILURE` explains why the
            distinction matters and how to get the old value back.

    Raises:
        ValueError: If ``shape_weight`` is outside ``[0, 1]``, ``metric`` is
            unrecognised, or ``on_failure`` is not one of
            :data:`ON_FAILURE_MODES`.
    """
    if not 0.0 <= shape_weight <= 1.0:
        raise ValueError(
            f"shape_weight must be in [0, 1]; got {shape_weight!r}.")
    if metric not in ("tanimoto", "protrude"):
        raise ValueError(
            f"metric must be 'tanimoto' or 'protrude'; got {metric!r}.")
    _check_on_failure(on_failure)
    result = _compare(a, b, float(shape_weight), metric, tolerance, families,
                      grid_spacing, vdw_scale, symmetric, align, rng,
                      conformer_params, conformer_overrides)
    return result if full else _scalar(result, "combined", on_failure)


# --------------------------------------------------------------------------
# Candidate generation for the fourth-degree operator
# --------------------------------------------------------------------------

def _selfies_generator(smiles: str, rng: np.random.Generator,
                       n_products: int = 1) -> List[str]:
    """
    Adapts :func:`pepflex.molecule.selfies_ops.selfies_point_mutation`.

    That function names its count ``n_children`` rather than ``n_products``, and
    the dependency is optional, so the adapter exists to keep the generator
    table uniform.

    Args:
        smiles (str): Parent SMILES.
        rng (numpy.random.Generator): Generator for the mutation choice.
        n_products (int): Number of children to request.

    Returns:
        List[str]: Products, empty when ``selfies`` is not installed.
    """
    try:
        from .selfies_ops import selfies_available, selfies_point_mutation
    except Exception:  # pragma: no cover - defensive
        return []
    if not selfies_available():
        return []
    return selfies_point_mutation(smiles, rng, n_children=int(n_products))


def _default_generators() -> Tuple[Callable[..., List[str]], ...]:
    """
    Builds the default candidate-generator table.

    Imported inside a function so that this module can be imported without
    pulling in every operator family at import time.

    Returns:
        Tuple[Callable, ...]: ``(smiles, rng, n_products=...) -> List[str]``
            callables.
    """
    from . import graph_ops, scaffold_ops
    return (
        scaffold_ops.heterocycle_swap,
        scaffold_ops.ring_open,
        scaffold_ops.ring_close,
        scaffold_ops.ring_system_swap_2d,
        scaffold_ops.peptidomimetic_swap,
        graph_ops.graph_mutate,
        _selfies_generator,
    )


#: The candidate generators :func:`topology_hop` walks over, **documented and
#: user-overridable**, like every other rule table in this package. Each entry
#: is a ``(smiles, rng, n_products=int) -> List[str]`` callable. Populated
#: lazily on first use; assign to it, or pass ``generators=`` per call, to
#: change what the operator can reach -- which is the same thing as changing
#: what it can discover, since it discovers nothing its generators cannot
#: propose.
TOPOLOGY_CANDIDATE_GENERATORS: List[Callable[..., List[str]]] = []


def topology_candidates(smiles: str, rng: np.random.Generator,
                        walk_steps: int = 3, breadth: int = 4,
                        n_per_generator: int = 1,
                        generators: Optional[Sequence[Callable]] = None
                        ) -> List[str]:
    """
    Enumerates the 2D neighbourhood :func:`topology_hop` re-scores in 3D.

    A single application of a first- or second-degree operator leaves a product
    that is still a close 2D analogue of its parent, which by definition cannot
    be a topology hop. This therefore walks: at each of ``walk_steps`` rounds
    every surviving structure is handed to every generator, the new products
    join the pool, and ``breadth`` of them are carried forward as the next
    round's frontier. Composing two or three transformations is what pushes the
    fingerprint similarity below the threshold.

    Exposed publicly because it is the honest answer to "what can this
    operator find?" -- the answer is "whatever is in this list, and nothing
    else".

    Args:
        smiles (str): The parent SMILES.
        rng (numpy.random.Generator): Generator for every random choice,
            including the frontier sampling.
        walk_steps (int): Rounds of composition. 1 reduces this to a single
            operator application and will mostly produce close analogues.
        breadth (int): Structures carried into the next round.
        n_per_generator (int): Products requested per generator per structure.
        generators (Optional[Sequence[Callable]]): Override the generator
            table for this call.

    Returns:
        List[str]: Canonical SMILES of distinct candidates, never containing
            the parent. Possibly empty.
    """
    if generators is not None:
        table = list(generators)
    else:
        if not TOPOLOGY_CANDIDATE_GENERATORS:
            TOPOLOGY_CANDIDATE_GENERATORS.extend(_default_generators())
        table = list(TOPOLOGY_CANDIDATE_GENERATORS)
    parent = canonical_smiles(smiles)
    if not parent:
        return []

    pool: Dict[str, int] = {}
    frontier = [parent]
    for depth in range(max(1, int(walk_steps))):
        produced: List[str] = []
        for state in frontier:
            for generator in table:
                try:
                    products = generator(state, rng,
                                         n_products=int(n_per_generator))
                except KeyError:
                    raise
                except Exception as exc:
                    logger.debug("Candidate generator %s failed: %s",
                                 getattr(generator, "__name__", generator), exc)
                    continue
                for product in products or ():
                    product = canonical_smiles(product)
                    if not product or product == parent or product in pool:
                        continue
                    pool[product] = depth + 1
                    produced.append(product)
        if not produced:
            break
        rng.shuffle(produced)
        frontier = produced[:max(1, int(breadth))]
    return list(pool)


def topology_hop(smiles: str, rng: np.random.Generator, **params) -> List[str]:
    """
    **Fourth-degree operator: a topology hop, verified in 3D.**

    Returns structures whose aligned 3D shape and pharmacophore match the
    parent while their 2D connectivity genuinely differs. Both conditions are
    *enforced*, not hoped for:

    * combined 3D similarity >= ``min_3d_similarity``
      (default :data:`DEFAULT_MIN_3D_SIMILARITY`), measured by O3A alignment
      plus shape Tanimoto and pharmacophore-centroid matching;
    * Morgan fingerprint Tanimoto <= ``max_2d_similarity``
      (default :data:`DEFAULT_MAX_2D_SIMILARITY`), so a close analogue cannot
      be returned under a fourth-degree name. **This check cannot be disabled**;
      raising the threshold above 1.0 is rejected.

    Products are returned **best 3D score first**, so a caller taking only the
    first product gets the best-overlapping topology hop rather than an
    arbitrary one.

    What it searches
    ----------------

    A 2D neighbourhood, re-scored in 3D. Candidates come from
    :func:`topology_candidates`, which composes the already-registered
    first-, second- and third-degree scaffold operators, the 2D ring-system
    surrogate table, the Graph-GA mutations and the SELFIES point mutation.
    **It cannot discover a core that those generators cannot reach**: nothing
    here proposes atoms from a shape, so a topology absent from the rule tables
    and more than a few graph edits away will never be scored, however well it
    would have scored. See the module docstring for the full statement.

    Args:
        smiles (str): The parent molecule's SMILES.
        rng (numpy.random.Generator): Generator for every random choice,
            including the ETKDG seeds, so a fixed seed reproduces a call
            exactly.
        **params: Optional keyword parameters:

            * ``n_products`` (int): Maximum products to return. Default 1.
            * ``min_3d_similarity`` (float): 3D acceptance threshold.
            * ``max_2d_similarity`` (float): 2D rejection threshold.
            * ``shape_weight`` (float): Shape/pharmacophore blend. 1.0 scores
              shape alone, 0.0 the pharmacophore alone.
            * ``max_heavy_atom_change`` (float): Maximum fractional change in
              heavy-atom count, default
              :data:`DEFAULT_MAX_HEAVY_ATOM_CHANGE`. Keeps a *fragment* of the
              parent, which scores deceptively well, from being returned as a
              hop. Set to a large value to disable, knowingly.
            * ``max_candidates`` (int): Candidates embedded and scored, taken
              in order of increasing 2D similarity so the most topologically
              distant are examined first. Default 24; this is the main cost
              knob.
            * ``walk_steps``, ``breadth``, ``n_per_generator``,
              ``generators``: forwarded to :func:`topology_candidates`.
            * ``num_confs`` and any other ``ConformerParams`` field: forwarded
              to the embedder. Default 3 conformers, which is deliberately
              frugal.
            * ``return_scores`` (bool): Return ``(smiles, ShapeResult, t2d)``
              tuples instead of bare SMILES, for inspection and testing.

    Returns:
        List[str]: Canonical SMILES of the hops, best first, possibly empty.
            An empty list is an ordinary outcome: most parents have no
            reachable candidate that is both 3D-similar and 2D-distant.

    Raises:
        ValueError: If ``max_2d_similarity`` is not below 1.0, or a similarity
            threshold is outside ``[0, 1]``. Disabling the 2D guard is a
            configuration error, not an option.
        KeyError: If a forwarded ``rule_names`` names an absent rule.
    """
    n_products = int(params.pop("n_products", 1))
    min_3d = float(params.pop("min_3d_similarity", DEFAULT_MIN_3D_SIMILARITY))
    max_2d = float(params.pop("max_2d_similarity", DEFAULT_MAX_2D_SIMILARITY))
    shape_weight = float(params.pop("shape_weight", DEFAULT_SHAPE_WEIGHT))
    max_candidates = int(params.pop("max_candidates", 24))
    walk_steps = int(params.pop("walk_steps", 3))
    breadth = int(params.pop("breadth", 4))
    n_per_generator = int(params.pop("n_per_generator", 1))
    generators = params.pop("generators", None)
    return_scores = bool(params.pop("return_scores", False))
    max_size_change = float(params.pop("max_heavy_atom_change",
                                       DEFAULT_MAX_HEAVY_ATOM_CHANGE))
    tolerance = float(params.pop("tolerance", DEFAULT_FEATURE_TOLERANCE))
    families = params.pop("families", DEFAULT_PHARMACOPHORE_FAMILIES)
    params.setdefault("num_confs", 3)

    if not 0.0 <= min_3d <= 1.0:
        raise ValueError(
            f"min_3d_similarity must be in [0, 1]; got {min_3d!r}.")
    if not 0.0 <= max_2d < 1.0:
        raise ValueError(
            f"max_2d_similarity must be in [0, 1): a topology hop is defined "
            f"by 2D dissimilarity, so the guard cannot be disabled. "
            f"Got {max_2d!r}."
        )

    parent = canonical_smiles(smiles)
    if not parent or Chem is None:
        return []

    parent_ensemble = conformer_ensemble(parent, rng=rng, **params)
    if not parent_ensemble:
        logger.debug("Parent %s could not be embedded; no hop is possible.",
                     parent)
        return []

    candidates = topology_candidates(parent, rng, walk_steps=walk_steps,
                                     breadth=breadth,
                                     n_per_generator=n_per_generator,
                                     generators=generators)
    if not candidates:
        return []

    parent_heavy = Chem.MolFromSmiles(parent).GetNumHeavyAtoms()
    low = parent_heavy * (1.0 - max_size_change)
    high = parent_heavy * (1.0 + max_size_change)

    def _size_ok(candidate: str) -> bool:
        """
        Returns whether a candidate is within the parent's size band.

        Args:
            candidate (str): Candidate SMILES.

        Returns:
            bool: True when its heavy-atom count is inside the band.
        """
        mol = Chem.MolFromSmiles(candidate)
        return mol is not None and low <= mol.GetNumHeavyAtoms() <= high

    sized = [c for c in candidates if _size_ok(c)]
    scored_2d = [(fingerprint_similarity_2d(parent, c), c) for c in sized]
    distant = sorted((pair for pair in scored_2d if pair[0] <= max_2d),
                     key=lambda pair: pair[0])[:max_candidates]
    if not distant:
        logger.debug("No candidate of %d cleared the size and 2D guards "
                     "(2D threshold %.2f).", len(candidates), max_2d)
        return []

    hits: List[Tuple[float, str, ShapeResult, float]] = []
    for t2d, candidate in distant:
        ensemble = conformer_ensemble(candidate, rng=rng, **params)
        if not ensemble:
            continue
        result = combined_similarity(parent_ensemble, ensemble,
                                     shape_weight=shape_weight,
                                     tolerance=tolerance, families=families,
                                     full=True)
        if not result.aligned:
            # Nothing could be overlaid, so there is no measurement to accept
            # or reject. Dropping the candidate is the only safe reading: a
            # failure to measure must never be read as a score, least of all
            # as a good one. (The ``>= min_3d`` test below would also drop it,
            # since the stored score is 0.0 -- this is explicit so that it
            # stays dropped if that representation ever changes.)
            logger.debug("Candidate %s could not be overlaid on the parent; "
                         "dropped rather than scored.", candidate)
            continue
        if result.combined >= min_3d:
            hits.append((result.combined, candidate, result, t2d))

    hits.sort(key=lambda item: item[0], reverse=True)
    chosen = hits[:max(0, n_products)]
    logger.debug("topology_hop: %d candidates, %d within the size band, "
                 "%d cleared 2D, %d cleared 3D.",
                 len(candidates), len(sized), len(distant), len(hits))
    if return_scores:
        return [(smi, result, t2d) for _, smi, result, t2d in chosen]
    return [smi for _, smi, _, _ in chosen]


# --------------------------------------------------------------------------
# Registration
# --------------------------------------------------------------------------

def _child_molecule(smiles: str, parent: Molecule, operator_name: str,
                    params: dict) -> Molecule:
    """
    Wraps a product SMILES into a ``Molecule`` with its lineage recorded.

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


class TopologyHop(Mutator):
    """
    Fourth-degree operator: ``Mutator`` wrapper around :func:`topology_hop`.

    Registered as ``"topology_hop"`` in
    :data:`~pepflex.core.operators.OPERATOR_REGISTRY`, alongside the four
    other molecule families, with ``individual_cls = Molecule`` so the round
    processor can rebuild a parent from a bare SMILES state.

    **This operator is expensive.** Every call embeds the parent and up to
    ``max_candidates`` children. Give it a small weight in a mutation schedule,
    or call it on a shortlist rather than on every individual.

    Attributes:
        state_function (Callable): :func:`topology_hop`.

    Class Attributes:
        individual_cls (type): ``Molecule``.
    """

    name = "topology_hop"
    state_function = staticmethod(topology_hop)
    individual_cls = Molecule

    def __call__(self, individual: Molecule, rng: np.random.Generator,
                 **params) -> List[Molecule]:
        """
        Applies the fourth-degree hop to one molecule.

        Args:
            individual (Molecule): The parent, treated as read-only.
            rng (numpy.random.Generator): Generator for every random choice.
            **params: Forwarded verbatim to :func:`topology_hop`.

        Returns:
            List[Molecule]: The children, possibly empty. Every one of them has
                passed both the 3D-similarity and the 2D-dissimilarity test.

        Raises:
            ValueError: If the 2D guard is configured away.
        """
        params.pop("return_scores", None)
        smiles_list = type(self).state_function(individual.get_state(), rng,
                                                **params)
        return [_child_molecule(s, individual, self.name, params)
                for s in smiles_list]


#: The registry keys under which this module's operators are published.
SHAPE_OPERATOR_NAMES: Tuple[str, ...] = ("topology_hop",)


def _register(operator) -> None:
    """
    Registers an operator instance, tolerating a repeated module import.

    Args:
        operator (Operator): The operator instance to register under its name.

    Raises:
        KeyError: If the name is already taken by a different operator.
    """
    OPERATOR_REGISTRY.register_idempotent(operator.name, operator)


_register(TopologyHop())
