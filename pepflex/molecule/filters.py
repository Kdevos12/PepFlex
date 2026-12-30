# -*- coding: utf-8 -*-

"""
Guard rails for molecular evolution: validity, size, properties, alerts, novelty.

A molecular genetic algorithm left unconstrained reliably drifts toward large,
greasy, unsynthesizable structures: every operator that can add an atom will,
and nothing in a fitness function based on a single property pushes back. This
module is the counterweight.

Two layers, one chemistry:

1. **Predicates** -- ``smiles_or_molecule -> bool`` functions, cheap enough to
   call inside an operator loop, before a child is ever wrapped in a
   :class:`~pepflex.molecule.molecule.Molecule`.
2. **Pipeline steps** -- ``DataFrame -> DataFrame`` functions built from those
   same predicates. Per section 3.4 of the design note, this is the key
   observation of the whole module: an :class:`~pepflex.core.evaluator.Evaluator`
   step *is* a ``DataFrame -> DataFrame`` callable, so a filter is already a
   valid pipeline step and **no parallel filtering machinery is needed**. Every
   step logs how many rows it dropped, because a GA that suddenly produces
   nothing is otherwise impossible to debug.

The property bounds live in an overridable :class:`PropertyProfile` rather than
as magic numbers inline, so a campaign targeting fragments and a campaign
targeting lead-like matter differ by one argument.

Three kinds of structural rejection, not one, and they answer different
questions. PAINS asks "will this interfere with an assay"; BRENK asks "would a
screening-library curator keep this"; :data:`UNSTABLE_GROUP_RULES` asks "is this
a compound at all" -- a peroxide, an acyl chloride, an aminal, a gem-diol.
Neither of the first two expresses the third, and the measured consequence of
having only the first two is recorded on :data:`UNSTABLE_GROUP_RULES`: twelve
implausible molecules on a 47-member Pareto front, not one of them rejected by
PAINS, by the property envelope or by the SA score. That table is therefore part
of :func:`default_filter_steps`, with the asymmetry that justifies its being on
by default spelled out in that function's note.

Notes on the structural-alert catalogs: PAINS and BRENK come from RDKit's own
``FilterCatalog``, so no substructure SMARTS are vendored here. BRENK is
deliberately *not* part of the default alert set: it is a screening-library
cleanliness filter, and it flags approved drugs -- aspirin (``phenol_ester``)
and paracetamol (``hydroquinone``) both fail it. Turn it on when you are
building a screening deck, leave it off when you are optimizing a known drug.

References:
    Ertl, P.; Schuffenhauer, A. Estimation of synthetic accessibility score of
    drug-like molecules based on molecular complexity and fragment
    contributions. *J. Cheminform.* 2009, 1, 8. DOI: 10.1186/1758-2946-1-8
    -- the SA score implemented in ``rdkit/Contrib/SA_Score`` (RDKit, BSD-3,
    MIT-compatible), reached here through ``RDConfig.RDContribDir``.

    Baell, J. B.; Holloway, G. A. New substructure filters for removal of pan
    assay interference compounds (PAINS). *J. Med. Chem.* 2010, 53, 2719.

    Brenk, R. et al. Lessons learnt from assembling screening libraries for
    drug discovery for neglected diseases. *ChemMedChem* 2008, 3, 435.

    Lipinski, C. A. et al. Experimental and computational approaches to
    estimate solubility and permeability. *Adv. Drug Deliv. Rev.* 1997, 23, 3.
"""

import logging
import os
import sys
import warnings
from dataclasses import dataclass, replace
from typing import (Any, Callable, ClassVar, Dict, Iterable, List, Optional,
                    Sequence, Tuple)

import pandas as pd

try:
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, RDConfig, rdMolDescriptors
    from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
except ImportError:  # pragma: no cover - exercised only without RDKit
    Chem = None
    Crippen = Descriptors = RDConfig = rdMolDescriptors = None
    FilterCatalog = FilterCatalogParams = None

logger = logging.getLogger(__name__)

__all__ = [
    "PropertyProfile",
    "DEFAULT_PROFILE",
    "FRAGMENT_PROFILE",
    "LEAD_LIKE_PROFILE",
    "DEFAULT_MIN_HEAVY_ATOMS",
    "DEFAULT_MAX_HEAVY_ATOMS",
    "DEFAULT_MAX_SA_SCORE",
    "sa_score_available",
    "to_mol",
    "compute_properties",
    "sa_score",
    "is_valid",
    "is_single_fragment",
    "in_heavy_atom_range",
    "passes_property_profile",
    "passes_sa_score",
    "structural_alerts",
    "passes_structural_alerts",
    "UnstableGroupRule",
    "UNSTABLE_GROUP_RULES",
    "UNSTABLE_GROUP_RULES_BY_NAME",
    "UNSTABLE_GROUP_NAMES",
    "unstable_groups",
    "is_chemically_plausible",
    "unstable_group_audit",
    "inchikey_of",
    "FilterPipeline",
    "UniquenessFilter",
    "default_filter_pipeline",
    "make_dataframe_step",
    "validity_step",
    "heavy_atom_step",
    "property_step",
    "sa_score_step",
    "structural_alert_step",
    "unstable_group_step",
    "uniqueness_step",
    "default_filter_steps",
]

#: Default heavy-atom window. The design note asks for "a few aromatic rings at
#: most"; 8 heavy atoms is roughly a substituted benzene and 40 is roughly four
#: fused/linked rings with decoration.
DEFAULT_MIN_HEAVY_ATOMS: int = 8
DEFAULT_MAX_HEAVY_ATOMS: int = 40

#: Default upper bound on the Ertl-Schuffenhauer SA score (1 = easy to make,
#: 10 = hopeless). 6.0 is the threshold commonly used in de novo design papers.
DEFAULT_MAX_SA_SCORE: float = 6.0


# --------------------------------------------------------------------------
# Synthetic accessibility: RDKit Contrib is not a normal importable module
# --------------------------------------------------------------------------

_SASCORER: Any = None
_SASCORER_TRIED: bool = False


def _load_sascorer() -> Any:
    """
    Loads RDKit's Contrib SA_Score module, once, defensively.

    ``sascorer`` ships inside the RDKit *Contrib* tree rather than the installed
    package namespace, so it cannot be imported normally: the directory has to
    be put on ``sys.path`` first. Some RDKit builds (notably slim conda and
    wheel variants) omit the Contrib tree entirely, so every failure mode here
    is non-fatal and simply disables the SA filter.

    Returns:
        Any: The ``sascorer`` module, or None if it is unavailable.
    """
    global _SASCORER, _SASCORER_TRIED
    if _SASCORER_TRIED:
        return _SASCORER
    _SASCORER_TRIED = True
    if RDConfig is None:
        return None
    try:
        contrib_dir = os.path.join(RDConfig.RDContribDir, "SA_Score")
        if not os.path.isdir(contrib_dir):
            raise ImportError(f"RDKit Contrib SA_Score directory not found at {contrib_dir}")
        if contrib_dir not in sys.path:
            sys.path.append(contrib_dir)
        import sascorer  # type: ignore

        _SASCORER = sascorer
        logger.debug("Loaded RDKit Contrib SA_Score from %s", contrib_dir)
    except Exception as exc:  # pragma: no cover - depends on the RDKit build
        warnings.warn(
            "Synthetic accessibility (SA) score is unavailable: "
            f"{exc}. SA filtering will be skipped (every molecule passes). "
            "Install a full RDKit distribution to enable it.",
            RuntimeWarning,
            stacklevel=2,
        )
        _SASCORER = None
    return _SASCORER


def sa_score_available() -> bool:
    """
    Reports whether the SA score can be computed in this environment.

    Returns:
        bool: True if RDKit's Contrib SA_Score module could be loaded.
    """
    return _load_sascorer() is not None


# --------------------------------------------------------------------------
# Property profile
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class PropertyProfile:
    """
    An overridable set of physicochemical bounds.

    Every bound is an inclusive ``(low, high)`` pair, and ``None`` on either
    side disables that side. The defaults are a Lipinski/Veber-style drug-like
    envelope, slightly relaxed because a GA needs room to move before the
    filters bite.

    Attributes:
        molecular_weight (Tuple[Optional[float], Optional[float]]): Bounds on
            the average molecular weight in Da.
        clogp (Tuple[Optional[float], Optional[float]]): Bounds on the Crippen
            cLogP. The lower bound matters: it is what stops a GA optimizing a
            solubility-flavoured oracle into a sugar. It is set at -2.0 rather
            than Lipinski's implicit 0, because real polar drugs sit below -1
            (caffeine is -1.03) and a bound that rejects caffeine is too tight
            to be a default.
        hbd (Tuple[Optional[int], Optional[int]]): Bounds on the number of
            hydrogen-bond donors.
        hba (Tuple[Optional[int], Optional[int]]): Bounds on the number of
            hydrogen-bond acceptors.
        tpsa (Tuple[Optional[float], Optional[float]]): Bounds on the
            topological polar surface area in A^2 (Veber: <= 140).
        rotatable_bonds (Tuple[Optional[int], Optional[int]]): Bounds on the
            number of rotatable bonds (Veber: <= 10).
        name (str): A label, used in log messages and filter reports.
    """

    molecular_weight: Tuple[Optional[float], Optional[float]] = (100.0, 500.0)
    clogp: Tuple[Optional[float], Optional[float]] = (-2.0, 5.0)
    hbd: Tuple[Optional[int], Optional[int]] = (0, 5)
    hba: Tuple[Optional[int], Optional[int]] = (0, 10)
    tpsa: Tuple[Optional[float], Optional[float]] = (0.0, 140.0)
    rotatable_bonds: Tuple[Optional[int], Optional[int]] = (0, 10)
    name: str = "default"

    #: The bounded fields, in the order they are checked. Each name is also a
    #: key of the dictionary :func:`compute_properties` returns.
    PROPERTY_FIELDS: ClassVar[Tuple[str, ...]] = (
        "molecular_weight", "clogp", "hbd", "hba", "tpsa", "rotatable_bonds",
    )

    def bounds(self) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
        """
        Returns the bounds keyed by property name.

        Returns:
            Dict[str, Tuple[Optional[float], Optional[float]]]: One entry per
                bounded property, in the order they are checked.
        """
        return {key: getattr(self, key) for key in self.PROPERTY_FIELDS}

    def with_bounds(self, **overrides) -> "PropertyProfile":
        """
        Returns a copy of this profile with some bounds replaced.

        This is the supported way to adjust a profile, since instances are
        frozen so that a profile shared across a pipeline cannot be mutated
        half-way through a run.

        Args:
            **overrides: Field names of this dataclass mapped to new values,
                for example ``molecular_weight=(150.0, 350.0)``.

        Returns:
            PropertyProfile: A new profile.

        Raises:
            TypeError: If an unknown field name is given.
        """
        unknown = set(overrides) - set(self.PROPERTY_FIELDS) - {"name"}
        if unknown:
            raise TypeError(
                f"Unknown PropertyProfile field(s): {sorted(unknown)}. "
                f"Known: {sorted(self.PROPERTY_FIELDS) + ['name']}"
            )
        return replace(self, **overrides)

    def violations(self, properties: Dict[str, float]) -> List[str]:
        """
        Lists the bounds a property dictionary violates.

        Args:
            properties (Dict[str, float]): Properties as returned by
                :func:`compute_properties`. Missing keys are ignored, so a
                partially populated frame does not raise.

        Returns:
            List[str]: One human-readable message per violated bound, empty if
                the molecule is inside the envelope.
        """
        messages: List[str] = []
        for key, (low, high) in self.bounds().items():
            value = properties.get(key)
            if value is None:
                continue
            if low is not None and value < low:
                messages.append(f"{key}={value:.4g} < {low:.4g}")
            if high is not None and value > high:
                messages.append(f"{key}={value:.4g} > {high:.4g}")
        return messages


#: Drug-like envelope, the default for an unconfigured pipeline.
DEFAULT_PROFILE = PropertyProfile()

#: "Rule of three" fragment envelope (Congreve et al., Drug Discov. Today 2003).
FRAGMENT_PROFILE = PropertyProfile(
    molecular_weight=(100.0, 300.0),
    clogp=(-1.0, 3.0),
    hbd=(0, 3),
    hba=(0, 3),
    tpsa=(0.0, 60.0),
    rotatable_bonds=(0, 3),
    name="fragment",
)

#: Lead-like envelope, tighter than drug-like to leave room for optimization
#: to add mass later (Teague et al., Angew. Chem. 1999).
LEAD_LIKE_PROFILE = PropertyProfile(
    molecular_weight=(200.0, 350.0),
    clogp=(-1.0, 3.5),
    hbd=(0, 3),
    hba=(0, 6),
    tpsa=(0.0, 120.0),
    rotatable_bonds=(0, 7),
    name="lead-like",
)


# --------------------------------------------------------------------------
# Coercion and descriptors
# --------------------------------------------------------------------------

def to_mol(obj: Any) -> Optional["Chem.Mol"]:
    """
    Coerces a SMILES string, a ``Molecule`` or an RDKit ``Mol`` into a ``Mol``.

    Every predicate in this module accepts all three, so the same function can
    be called on a raw operator product (a string) and on a pool member (a
    ``Molecule``) without the caller converting anything.

    Args:
        obj (Any): A SMILES string, a
            :class:`~pepflex.molecule.molecule.Molecule`, an RDKit ``Mol``, or
            anything exposing a ``.smiles`` attribute.

    Returns:
        Optional[Chem.Mol]: The parsed molecule, or None if it is unparseable,
            empty, or RDKit is unavailable.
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
    except Exception:
        return None


def compute_properties(obj: Any) -> Dict[str, float]:
    """
    Computes the descriptors the property filter is defined on.

    Args:
        obj (Any): A SMILES string, ``Molecule`` or RDKit ``Mol``.

    Returns:
        Dict[str, float]: ``molecular_weight``, ``clogp``, ``hbd``, ``hba``,
            ``tpsa``, ``rotatable_bonds``, ``num_heavy_atoms`` and
            ``num_fragments``. Empty if the structure cannot be parsed.
    """
    mol = to_mol(obj)
    if mol is None:
        return {}
    return {
        "molecular_weight": float(Descriptors.MolWt(mol)),
        "clogp": float(Crippen.MolLogP(mol)),
        "hbd": float(rdMolDescriptors.CalcNumHBD(mol)),
        "hba": float(rdMolDescriptors.CalcNumHBA(mol)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
        "rotatable_bonds": float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "num_heavy_atoms": float(mol.GetNumHeavyAtoms()),
        "num_fragments": float(len(Chem.GetMolFrags(mol))),
    }


def sa_score(obj: Any) -> Optional[float]:
    """
    Computes the Ertl-Schuffenhauer synthetic accessibility score.

    The score runs from 1 (trivially accessible) to 10 (not realistically
    makeable); it is a fragment-contribution heuristic calibrated on PubChem,
    not a retrosynthesis engine, so treat it as a coarse guard rail.

    Args:
        obj (Any): A SMILES string, ``Molecule`` or RDKit ``Mol``.

    Returns:
        Optional[float]: The score, or None if the structure is invalid or the
            Contrib module is unavailable in this RDKit build.

    References:
        Ertl, P.; Schuffenhauer, A. *J. Cheminform.* 2009, 1, 8.
    """
    scorer = _load_sascorer()
    mol = to_mol(obj)
    if scorer is None or mol is None:
        return None
    try:
        return float(scorer.calculateScore(mol))
    except Exception as exc:
        logger.debug("SA score computation failed: %s", exc)
        return None


def inchikey_of(obj: Any) -> str:
    """
    Returns the InChIKey used as the deduplication key.

    ``Molecule.inchikey`` exists for exactly this purpose and is cached, so a
    ``Molecule`` argument short-circuits to the cached value.

    Args:
        obj (Any): A SMILES string, ``Molecule`` or RDKit ``Mol``.

    Returns:
        str: The InChIKey, or an empty string if unavailable.
    """
    cached = getattr(obj, "inchikey", None)
    if isinstance(cached, str) and cached:
        return cached
    mol = to_mol(obj)
    if mol is None:
        return ""
    try:
        return Chem.MolToInchiKey(mol)
    except Exception:
        return ""


# --------------------------------------------------------------------------
# Predicates
# --------------------------------------------------------------------------

def is_valid(obj: Any) -> bool:
    """
    Returns whether RDKit can parse and sanitize the structure.

    Args:
        obj (Any): A SMILES string, ``Molecule`` or RDKit ``Mol``.

    Returns:
        bool: True if the structure is a valid molecule.
    """
    return to_mol(obj) is not None


def is_single_fragment(obj: Any) -> bool:
    """
    Returns whether the structure is one connected component.

    This rejects salts, co-crystals and mixtures: anything whose SMILES carries
    a ``.``. A GA must not be allowed to evolve the counter-ion, and a docking
    or ADMET oracle given a two-component SMILES usually scores only the first
    fragment, silently.

    Args:
        obj (Any): A SMILES string, ``Molecule`` or RDKit ``Mol``.

    Returns:
        bool: True if the molecule is valid and has exactly one fragment.
    """
    mol = to_mol(obj)
    if mol is None:
        return False
    return len(Chem.GetMolFrags(mol)) == 1


def in_heavy_atom_range(obj: Any,
                        min_heavy_atoms: int = DEFAULT_MIN_HEAVY_ATOMS,
                        max_heavy_atoms: int = DEFAULT_MAX_HEAVY_ATOMS) -> bool:
    """
    Returns whether the heavy-atom count is inside the allowed window.

    Args:
        obj (Any): A SMILES string, ``Molecule`` or RDKit ``Mol``.
        min_heavy_atoms (int): Inclusive lower bound. Defaults to 8.
        max_heavy_atoms (int): Inclusive upper bound. Defaults to 40.

    Returns:
        bool: True if the molecule is valid and within bounds.
    """
    mol = to_mol(obj)
    if mol is None:
        return False
    return min_heavy_atoms <= mol.GetNumHeavyAtoms() <= max_heavy_atoms


def passes_property_profile(obj: Any,
                            profile: PropertyProfile = DEFAULT_PROFILE) -> bool:
    """
    Returns whether every bounded property is inside the profile.

    Args:
        obj (Any): A SMILES string, ``Molecule`` or RDKit ``Mol``.
        profile (PropertyProfile): The bounds to apply. Defaults to
            :data:`DEFAULT_PROFILE`.

    Returns:
        bool: True if the molecule is valid and violates no bound.
    """
    properties = compute_properties(obj)
    if not properties:
        return False
    return not profile.violations(properties)


def passes_sa_score(obj: Any, max_sa_score: float = DEFAULT_MAX_SA_SCORE) -> bool:
    """
    Returns whether the SA score is at or below the threshold.

    **Degrades gracefully**: if RDKit's Contrib tree is missing, the score
    cannot be computed and the molecule passes, so a missing optional component
    never silently empties a population.

    Args:
        obj (Any): A SMILES string, ``Molecule`` or RDKit ``Mol``.
        max_sa_score (float): Inclusive upper bound. Defaults to 6.0.

    Returns:
        bool: True if the molecule is valid and accessible enough, or if the
            score is unavailable.
    """
    if to_mol(obj) is None:
        return False
    score = sa_score(obj)
    if score is None:
        return True
    return score <= max_sa_score


# --- Structural alerts ------------------------------------------------------

#: Catalog names accepted by the alert functions, mapped lazily to RDKit enums.
_CATALOG_NAMES = ("PAINS", "PAINS_A", "PAINS_B", "PAINS_C", "BRENK", "NIH", "ZINC")

#: Default alert catalogs. PAINS only -- see the module docstring for why BRENK
#: is opt-in.
DEFAULT_ALERT_CATALOGS: Tuple[str, ...] = ("PAINS",)

_CATALOG_CACHE: Dict[Tuple[str, ...], Any] = {}


def _get_catalog(catalogs: Sequence[str]) -> Optional[Any]:
    """
    Builds (and caches) an RDKit ``FilterCatalog`` for the named catalogs.

    Catalog construction compiles a few hundred SMARTS patterns, which is far
    too slow to repeat inside a GA loop, hence the cache keyed on the catalog
    tuple.

    Args:
        catalogs (Sequence[str]): Catalog names, such as ``("PAINS", "BRENK")``.

    Returns:
        Optional[Any]: The catalog, or None if RDKit is unavailable.

    Raises:
        ValueError: If a catalog name is not one RDKit provides.
    """
    if FilterCatalogParams is None:
        return None
    key = tuple(sorted(str(c).upper() for c in catalogs))
    if key in _CATALOG_CACHE:
        return _CATALOG_CACHE[key]
    params = FilterCatalogParams()
    for name in key:
        enum_value = getattr(FilterCatalogParams.FilterCatalogs, name, None)
        if enum_value is None:
            raise ValueError(
                f"Unknown RDKit filter catalog {name!r}. Known names include: "
                f"{list(_CATALOG_NAMES)}"
            )
        params.AddCatalog(enum_value)
    catalog = FilterCatalog(params)
    _CATALOG_CACHE[key] = catalog
    return catalog


def structural_alerts(obj: Any,
                      catalogs: Sequence[str] = DEFAULT_ALERT_CATALOGS) -> List[str]:
    """
    Lists the structural alerts a molecule matches.

    Args:
        obj (Any): A SMILES string, ``Molecule`` or RDKit ``Mol``.
        catalogs (Sequence[str]): RDKit catalog names. Defaults to
            ``("PAINS",)``.

    Returns:
        List[str]: The description of every matching alert, for example
            ``["quinone_A(370)"]``. Empty for a clean or unparseable molecule.
    """
    mol = to_mol(obj)
    catalog = _get_catalog(catalogs)
    if mol is None or catalog is None:
        return []
    try:
        return [entry.GetDescription() for entry in catalog.GetMatches(mol)]
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Structural alert matching failed: %s", exc)
        return []


def passes_structural_alerts(obj: Any,
                             catalogs: Sequence[str] = DEFAULT_ALERT_CATALOGS) -> bool:
    """
    Returns whether a molecule is free of the given structural alerts.

    Args:
        obj (Any): A SMILES string, ``Molecule`` or RDKit ``Mol``.
        catalogs (Sequence[str]): RDKit catalog names. Defaults to
            ``("PAINS",)``.

    Returns:
        bool: True if the molecule is valid and matches no alert.
    """
    if to_mol(obj) is None:
        return False
    return not structural_alerts(obj, catalogs)


# --- Unstable and implausible functional groups ----------------------------

@dataclass(frozen=True)
class UnstableGroupRule:
    """
    One named unstable or chemically implausible functional group.

    Attributes:
        name (str): Stable identifier, usable in the ``rule_names`` argument of
            :func:`unstable_groups` and reported by it.
        smarts (str): The SMARTS the group is recognised by. Written to be
            *specific*: a stable motif that a naive pattern would also match is
            excluded in the pattern itself, with the reason in ``note``.
        note (str): Why the group is rejected, and which look-alike motifs the
            pattern deliberately spares. This is user-facing prose: a filter
            that drops a molecule without saying why is unusable.
    """

    name: str
    smarts: str
    note: str


#: **Unstable and implausible functional groups, as a reject table.**
#:
#: The gap this closes, measured. A molecular GA run with PAINS, a
#: physicochemical envelope and an SA-score ceiling in front of it put **12
#: implausible molecules on a 47-member Pareto front**: 6 peroxides, 5
#: aminals/hemiaminals, a hydrazine, a thiocarbonyl, an N-O single bond and a
#: free thiol -- and **not one of the three filters rejected any of them**. They
#: could not: PAINS is an assay-interference catalogue, the property envelope
#: only measures size and polarity, and the SA score measures synthetic
#: *complexity*, not chemical *stability*. A peroxide is small, polar and
#: trivially easy to draw a synthesis for, so it scores *well* on all three.
#: Two later runs with this table in front of them put **0 of 46** and **0 of
#: 47** on their fronts.
#:
#: **Every entry is a hard reject, and belongs in the cheap 2D stage**, before
#: any conformer embedding or docking, so an implausible structure never costs
#: 3D time.
#:
#: **Specificity is the whole design problem.** A filter that rejects a user's
#: legitimate boronic acid is its own defect, so every pattern here excludes
#: the stable look-alikes explicitly and the exclusions are pinned by a
#: two-directional test (``tests/test_filters.py``): no marketed drug or stable
#: reference motif is flagged, and every motif that motivated the table is
#: caught. The motifs deliberately spared, each because it is stable,
#: isolable and common in real drugs: vinylogous acids (an enol conjugated to a
#: carbonyl -- tetronic and tetramic acids, ascorbic acid), the
#: charge-separated nitro group and aromatic N-oxide, amidines and guanidines,
#: acyl- and sulfonylhydrazides, hydrazones and oximes, boronic acids,
#: phosphates and phosphonates, plain CF3 and the OCF3/OCHF2 ethers, ring
#: imines, phenols, and non-geminal diols.
#:
#: Override it per call with ``rules=``, or drop a rule by name with
#: ``rule_names=``; nothing here is a law of chemistry and a campaign whose
#: designed warhead *is* an epoxide should say so rather than fight the filter.
UNSTABLE_GROUP_RULES: Tuple[UnstableGroupRule, ...] = (
    UnstableGroupRule(
        "peroxide_OO", "[OX2]-[OX2]",
        "Any O-O single bond: peroxide, hydroperoxide, peroxyacid, peroxyester. "
        "Thermally and photochemically labile, radical-generating, not made as "
        "a drug. The single largest defect of the run that motivated this "
        "table: 6 of its 12 flagged front members, and every one of its best "
        "molecules on one axis."),
    UnstableGroupRule(
        "disulfide_SS", "[SX2]-[SX2]",
        "S-S bond: reduced by intracellular glutathione, so not a stable "
        "pharmacophore element."),
    UnstableGroupRule(
        "thiol_free", "[SX2H1]",
        "Free thiol: air-oxidised to the disulfide, Michael-reactive, binds "
        "metals. Tolerable only where it is the designed warhead."),
    UnstableGroupRule(
        "thiocarbonyl", "[CX3]=[SX1]",
        "C=S: thioketone, thioamide, thiourea, thioester. Reached by a C=O -> "
        "C=S atom swap, which is a single graph edit; metabolically "
        "bioactivated and, for thioketones, simply not isolable."),
    UnstableGroupRule(
        "hydrazine_NN",
        "[NX3;!$([NX3]C=O);!$([NX3]S(=O)=O)]-[NX3;!$([NX3]C=O);!$([NX3]S(=O)=O)]",
        "N-N single bond between two basic nitrogens: hydrazine. Genotoxic and "
        "oxidatively labile. Acylhydrazides and sulfonylhydrazides are excluded "
        "by the recursive SMARTS, because an N-N flanked by an acyl or sulfonyl "
        "group is a different, far less basic and far more common motif."),
    UnstableGroupRule(
        "azo_NN_double", "[NX2]=[NX2]",
        "Azo: azoreductase substrate, photolabile, and a classic colourant "
        "liability."),
    UnstableGroupRule(
        "azide", "[NX2-,NX2]=[NX2+]=[NX1-,NX1]",
        "Organic azide: explosive hazard and a Staudinger/click handle, not a "
        "drug motif."),
    UnstableGroupRule(
        "diazo_diazonium", "[CX3]=[NX2+]=[NX1-]",
        "Diazo / diazonium: alkylating and thermally unstable."),
    UnstableGroupRule(
        "N_O_single_bond", "[NX3;!$([NX3+]);!$([NX3]=O)]-[OX2;!$([OX2-])]",
        "N-O single bond: hydroxylamine, N-alkoxyamine, oxime ether at the N. "
        "A weak bond, reduced in vivo, and a bioactivation route to a nitroso "
        "species. Written to EXCLUDE the charge-separated nitro group and the "
        "aromatic N-oxide, which are stable and common."),
    UnstableGroupRule(
        "nitroso", "[NX2]=[OX1]",
        "Nitroso: a potent electrophile and a known genotoxic impurity class."),
    UnstableGroupRule(
        "aminal",
        "[NX3;!$(N=*)]-[CX4;!$([CX4]([NX3])([NX3])[NX3])](-[NX3;!$(N=*)])",
        "Aminal: an sp3 carbon bearing two amine nitrogens. Hydrolyses back to "
        "the aldehyde plus two amines in water -- a masked carbonyl, not a "
        "stable group. Five of these reached the front that motivated this "
        "table. Guanidine-type carbons (three nitrogens) are excluded: those "
        "are sp2 and stable."),
    UnstableGroupRule(
        "hemiaminal", "[NX3;!$(N=*)]-[CX4]-[OX2H1]",
        "Hemiaminal: the hydrated imine. Collapses to the carbonyl plus the "
        "amine. Stable when locked in certain fused rings, which this pattern "
        "does not attempt to distinguish -- a deliberately conservative "
        "over-rejection."),
    UnstableGroupRule(
        "hemiketal_hemiacetal", "[OX2H1]-[CX4](-[OX2;!$([OX2H1])])",
        "Hemiketal / hemiacetal: equilibrates with the open-chain carbonyl. A "
        "pyranose is the legitimate exception; drop this rule by name for a "
        "carbohydrate campaign."),
    UnstableGroupRule(
        "gem_diol", "[OX2H1]-[CX4]-[OX2H1]",
        "gem-Diol: the carbonyl hydrate. A minor equilibrium species except "
        "for strongly activated ketones. Non-geminal diols -- glycerol, any "
        "1,2- or 1,3-diol -- are not matched."),
    UnstableGroupRule(
        "orthoester", "[CX4](-[OX2])(-[OX2])-[OX2]",
        "Orthoester: hydrolyses rapidly at any acidic pH."),
    UnstableGroupRule(
        "anhydride", "[CX3](=[OX1])-[OX2]-[CX3]=[OX1]",
        "Carboxylic anhydride: an acylating agent; hydrolyses on contact with "
        "water."),
    UnstableGroupRule(
        "acyl_halide", "[CX3](=[OX1])-[F,Cl,Br,I]",
        "Acyl halide: a reagent, not a compound."),
    UnstableGroupRule(
        "sulfonyl_halide", "[SX4](=[OX1])(=[OX1])-[F,Cl,Br,I]",
        "Sulfonyl halide: a sulfonylating reagent."),
    UnstableGroupRule(
        "isocyanate_isothiocyanate", "[NX2]=[CX2]=[OX1,SX1]",
        "Isocyanate / isothiocyanate: a covalent protein modifier."),
    UnstableGroupRule(
        "ketene", "[CX3]=[CX2]=[OX1]", "Ketene: not isolable."),
    UnstableGroupRule(
        "enol_isolated",
        "[OX2H1]-[CX3;!$([CX3]~[CX3]=[OX1]);!$([CX3]~[CX3]~[CX3]=[OX1])]"
        "=[CX3;!$([CX3]=[OX1])]",
        "Isolated enol: tautomerises to the carbonyl. The recursive exclusions "
        "spare the stable VINYLOGOUS ACIDS -- an enol conjugated to a carbonyl, "
        "as in tetronic and tetramic acids and in ascorbic acid -- which are "
        "isolable, strongly acidic and perfectly legitimate. Aromatic phenols "
        "are not matched at all, their carbons being aromatic."),
    UnstableGroupRule(
        "imine_acyclic",
        "[CX3;!R;!$([CX3]-[#7]);!$([CX3]-[#8]);!$([CX3]-[#16])]"
        "(=[NX2;!R;!$([NX2]-[#7]);!$([NX2]-[OX2])])",
        "Acyclic Schiff base: hydrolyses to the carbonyl and the amine. Ring "
        "imines are spared -- they are the backbone of countless stable "
        "heterocycles -- as are hydrazones and oximes, whose N-heteroatom "
        "substituent stabilises the C=N. Amidines, guanidines and imidates are "
        "spared by excluding an N, O or S substituent on the imine CARBON: "
        "those are conjugated, strongly basic and entirely ordinary drug "
        "motifs."),
    UnstableGroupRule(
        "epoxide_aziridine", "[OX2,NX3]1[CX4][CX4]1",
        "Epoxide / aziridine: strained and alkylating. A real bioactivation "
        "liability, and a motif a graph operator reaches by a trivial ring "
        "closure."),
    UnstableGroupRule(
        "allene", "[CX3]=[CX2]=[CX3]",
        "Allene: strained, isomerises, and essentially unknown in drugs."),
    UnstableGroupRule(
        "alpha_halo_ketone", "[CX3](=[OX1])-[CX4]-[F,Cl,Br,I]",
        "alpha-Halo carbonyl: an alkylating agent and a frequent assay "
        "artefact."),
    UnstableGroupRule(
        "geminal_polyhalide_sp3_O_N",
        "[CX4](-[Cl,Br,I])(-[F,Cl,Br,I])-[OX2,NX3]",
        "Halogenated acetal/aminal carbon: hydrolytically labile, releasing the "
        "carbonyl. Written NOT to catch a plain CF3 on carbon, which is stable "
        "and ubiquitous; and at least one halogen must be Cl, Br or I, which "
        "spares the OCF3 and OCHF2 ethers -- strong C-F bonds make those "
        "hydrolytically robust and they appear in marketed drugs (riluzole, "
        "pantoprazole)."),
    UnstableGroupRule(
        "carbamic_acid", "[NX3]-[CX3](=[OX1])-[OX2H1]",
        "Carbamic acid: decarboxylates to the amine and CO2."),
    UnstableGroupRule(
        "silicon_boron_phosphorus_odd",
        "[SiX4,BX3;!$(B(-[OX2])-[OX2]),PX3;!$(P(=O));!$(P(-[OX2])(-[OX2])-[OX2])]",
        "Tetravalent Si, trivalent B or trivalent P: organosilanes, boranes and "
        "phosphines are air- and water-sensitive. Boronic acids and "
        "phosphates/phosphonates are excluded by the recursive exclusions on B "
        "and P."),
    UnstableGroupRule(
        "nitrite_ester", "[OX2]-[NX2]=[OX1]",
        "Nitrite ester: NO-releasing and thermally sensitive."),
    UnstableGroupRule(
        "sulfenamide_SN", "[SX2]-[NX3]",
        "S-N single bond (sulfenamide): a reactive thiol-exchange partner."),
    UnstableGroupRule(
        "sulfenate_SO", "[SX2]-[OX2]",
        "S-O single bond (sulfenate ester): hydrolytically and redox labile."),
    UnstableGroupRule(
        "alpha_halo_ether", "[OX2]-[CX4;!$([CX4](-[F,Cl,Br,I])-[F,Cl,Br,I])]"
                            "-[Cl,Br,I]",
        "alpha-Halo ether (a chloromethyl ether and its homologues): the oxygen "
        "lone pair expels the halide to give an oxocarbenium, which makes this "
        "one of the most reactive alkylating motifs in organic chemistry -- "
        "chloromethyl methyl ether is a named human carcinogen. It is NOT a "
        "stability liability of the hydrolytic kind the rest of this table "
        "catches, which is why it needs its own entry: an unflagged, "
        "property-clean alpha-chloro ether reached a reported front. Fluorine "
        "is excluded (an alpha-fluoro ether does not ionise comparably) and so "
        "is a geminal dihalide, which "
        "``geminal_polyhalide_sp3_O_N`` already covers."),
    UnstableGroupRule(
        "arene_in_three_membered_ring", "[a;r3]",
        "An aromatic atom inside a three-membered ring: cyclopropa-fused arene. "
        "RDKit sanitises it, so it passes every validity check, but the ring "
        "strain of fusing a cyclopropane across an aromatic bond puts it among "
        "the laboratory curiosities rather than the makeable compounds. Graph "
        "operators reach it by one ring closure, and four of them reached one "
        "reported front."),
)


#: ``UNSTABLE_GROUP_RULES`` keyed by name, for ``rule_names`` lookups.
UNSTABLE_GROUP_RULES_BY_NAME: Dict[str, UnstableGroupRule] = {
    rule.name: rule for rule in UNSTABLE_GROUP_RULES
}

#: The rule names, in table order.
UNSTABLE_GROUP_NAMES: Tuple[str, ...] = tuple(
    rule.name for rule in UNSTABLE_GROUP_RULES)

_UNSTABLE_PATTERN_CACHE: Dict[str, Any] = {}


def _unstable_patterns(rules: Sequence[UnstableGroupRule]
                       ) -> List[Tuple[str, Any]]:
    """
    Compiles (and caches) the SMARTS of a rule table.

    Compilation is cached per rule *name*, since the table is a module constant
    and a GA calls this once per candidate.

    Args:
        rules (Sequence[UnstableGroupRule]): The rules to compile.

    Returns:
        List[Tuple[str, Any]]: ``(name, pattern)`` pairs, skipping any rule
            whose SMARTS does not compile, which is logged once.
    """
    if Chem is None:
        return []
    out: List[Tuple[str, Any]] = []
    for rule in rules:
        pattern = _UNSTABLE_PATTERN_CACHE.get(rule.name)
        if pattern is None:
            pattern = Chem.MolFromSmarts(rule.smarts)
            if pattern is None:  # pragma: no cover - a table typo
                logger.error("Unstable-group rule %r has invalid SMARTS %r; "
                             "it is being skipped.", rule.name, rule.smarts)
                continue
            _UNSTABLE_PATTERN_CACHE[rule.name] = pattern
        out.append((rule.name, pattern))
    return out


def _resolve_unstable_rules(rules: Optional[Sequence[UnstableGroupRule]],
                            rule_names: Optional[Sequence[str]]
                            ) -> Tuple[UnstableGroupRule, ...]:
    """
    Resolves the ``rules``/``rule_names`` pair to one rule table.

    Args:
        rules (Optional[Sequence[UnstableGroupRule]]): A user table replacing
            :data:`UNSTABLE_GROUP_RULES` entirely.
        rule_names (Optional[Sequence[str]]): A subset of that table, by name.

    Returns:
        Tuple[UnstableGroupRule, ...]: The rules to apply.

    Raises:
        KeyError: If a name is not in the table, listing the valid names.
    """
    table = tuple(rules) if rules is not None else UNSTABLE_GROUP_RULES
    if rule_names is None:
        return table
    by_name = {rule.name: rule for rule in table}
    chosen = []
    for name in rule_names:
        if name not in by_name:
            raise KeyError(
                f"Unknown unstable-group rule {name!r}. Valid names: "
                f"{sorted(by_name)}."
            )
        chosen.append(by_name[name])
    return tuple(chosen)


def unstable_groups(obj: Any,
                    rules: Optional[Sequence[UnstableGroupRule]] = None,
                    rule_names: Optional[Sequence[str]] = None) -> List[str]:
    """
    Names every unstable or implausible functional group a molecule carries.

    The reporting counterpart of :func:`is_chemically_plausible`: a filter that
    silently drops a structure is impossible to debug, and the matched names
    index straight into :data:`UNSTABLE_GROUP_RULES_BY_NAME` for the reason.

    Args:
        obj (Any): A SMILES string, ``Molecule`` or RDKit ``Mol``.
        rules (Optional[Sequence[UnstableGroupRule]]): A table replacing
            :data:`UNSTABLE_GROUP_RULES`.
        rule_names (Optional[Sequence[str]]): Apply only these rules, by name.

    Returns:
        List[str]: Matching rule names in table order; empty for a clean
            molecule. An unparseable structure returns ``["unparseable"]``,
            which is not a rule name and is deliberately distinct from both
            "clean" and any real group -- a caller counting groups should not
            silently fold invalid input into "no groups found".

    Raises:
        KeyError: If ``rule_names`` names a rule that is not in the table.
    """
    table = _resolve_unstable_rules(rules, rule_names)
    mol = to_mol(obj)
    if mol is None:
        return ["unparseable"]
    hits: List[str] = []
    for name, pattern in _unstable_patterns(table):
        try:
            if mol.HasSubstructMatch(pattern):
                hits.append(name)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("Unstable-group rule %r failed to match: %s", name, exc)
    return hits


def is_chemically_plausible(obj: Any,
                            rules: Optional[Sequence[UnstableGroupRule]] = None,
                            rule_names: Optional[Sequence[str]] = None) -> bool:
    """
    Returns whether a molecule is free of every unstable group in the table.

    Args:
        obj (Any): A SMILES string, ``Molecule`` or RDKit ``Mol``.
        rules (Optional[Sequence[UnstableGroupRule]]): A replacement table.
        rule_names (Optional[Sequence[str]]): Apply only these rules.

    Returns:
        bool: True when the molecule parses and matches no rule. An
            unparseable structure is False, consistently with
            :func:`passes_structural_alerts`.

    Raises:
        KeyError: If ``rule_names`` names a rule that is not in the table.
    """
    return not unstable_groups(obj, rules=rules, rule_names=rule_names)


def unstable_group_audit(smiles_list: Sequence[str],
                         rules: Optional[Sequence[UnstableGroupRule]] = None,
                         rule_names: Optional[Sequence[str]] = None
                         ) -> Dict[str, Any]:
    """
    Counts every unstable group over a set of structures.

    This is the measurement that makes the filter's effect reportable: run it
    on a Pareto front and the result is directly comparable between runs,
    because every rule appears in ``counts`` including the zeros.

    Args:
        smiles_list (Sequence[str]): The structures to audit.
        rules (Optional[Sequence[UnstableGroupRule]]): A replacement table.
        rule_names (Optional[Sequence[str]]): Apply only these rules.

    Returns:
        Dict[str, Any]: ``counts`` per rule name (every rule, zeros included),
            ``n_total``, ``n_flagged``, and ``flagged`` -- a list of
            ``{"smiles", "groups"}`` for the offenders.

    Raises:
        KeyError: If ``rule_names`` names a rule that is not in the table.
    """
    table = _resolve_unstable_rules(rules, rule_names)
    counts = {rule.name: 0 for rule in table}
    flagged: List[Dict[str, Any]] = []
    for smiles in smiles_list:
        hits = unstable_groups(smiles, rules=table)
        if hits:
            flagged.append({"smiles": smiles, "groups": hits})
            for hit in hits:
                if hit in counts:
                    counts[hit] += 1
    return {"counts": counts, "n_total": len(smiles_list),
            "n_flagged": len(flagged), "flagged": flagged}


class UniquenessFilter:
    """
    A stateful predicate that accepts each InChIKey only once.

    A GA regenerates identical structures constantly -- a mutation that deletes
    an atom another mutation just added gives the parent back -- so
    deduplication is both a correctness and a performance measure. This is the
    predicate form, for use inside an operator loop; the pipeline-step form is
    :func:`uniqueness_step`.

    Attributes:
        seen (set): The InChIKeys accepted so far.
    """

    def __init__(self, seen: Optional[Iterable[str]] = None):
        """
        Initializes the filter.

        Args:
            seen (Optional[Iterable[str]]): InChIKeys to treat as already
                present, typically those of the current pool.
        """
        self.seen = set(seen or ())

    def __call__(self, obj: Any) -> bool:
        """
        Returns whether this structure has not been seen before, and records it.

        Args:
            obj (Any): A SMILES string, ``Molecule`` or RDKit ``Mol``.

        Returns:
            bool: True the first time a given InChIKey is offered, False after.
                An unparseable structure is always rejected.
        """
        key = inchikey_of(obj)
        if not key or key in self.seen:
            return False
        self.seen.add(key)
        return True

    def reset(self) -> None:
        """Forgets every InChIKey seen so far."""
        self.seen.clear()

    def __repr__(self) -> str:
        return f"UniquenessFilter(n_seen={len(self.seen)})"


# --------------------------------------------------------------------------
# Composable predicate pipeline
# --------------------------------------------------------------------------

class FilterPipeline:
    """
    An ordered chain of named predicates that counts what each one rejects.

    When a genetic algorithm produces nothing, the only question that matters
    is *which* filter ate the population, so this class keeps a per-filter
    rejection tally rather than a single pass/fail. Evaluation short-circuits:
    the first failing predicate is the one credited with the rejection, so the
    counts read as "this filter was the reason", not "this filter would also
    have failed".

    Attributes:
        filters (List[Tuple[str, Callable]]): The ``(name, predicate)`` chain.
        rejection_counts (Dict[str, int]): Rejections credited to each filter.
        n_seen (int): How many molecules have been offered.
        n_passed (int): How many passed every filter.
    """

    def __init__(self, filters: Optional[Sequence[Tuple[str, Callable[[Any], bool]]]] = None):
        """
        Initializes the pipeline.

        Args:
            filters (Optional[Sequence[Tuple[str, Callable]]]): Initial
                ``(name, predicate)`` pairs, applied in order.
        """
        self.filters: List[Tuple[str, Callable[[Any], bool]]] = list(filters or [])
        self.rejection_counts: Dict[str, int] = {name: 0 for name, _ in self.filters}
        self.n_seen = 0
        self.n_passed = 0

    def add(self, name: str, predicate: Callable[[Any], bool]) -> "FilterPipeline":
        """
        Appends a predicate to the chain.

        Args:
            name (str): The label this filter is reported under.
            predicate (Callable[[Any], bool]): A callable returning True to
                keep the molecule.

        Returns:
            FilterPipeline: ``self``, so calls can be chained.

        Raises:
            TypeError: If the predicate is not callable.
            KeyError: If the name is already used in this pipeline.
        """
        if not callable(predicate):
            raise TypeError(f"Filter '{name}' must be callable.")
        if name in self.rejection_counts:
            raise KeyError(f"Filter '{name}' is already in this pipeline.")
        self.filters.append((name, predicate))
        self.rejection_counts[name] = 0
        return self

    def __call__(self, obj: Any) -> bool:
        """
        Applies every filter in order, stopping at the first rejection.

        Args:
            obj (Any): A SMILES string, ``Molecule`` or RDKit ``Mol``.

        Returns:
            bool: True if every filter accepted the molecule.
        """
        self.n_seen += 1
        for name, predicate in self.filters:
            try:
                keep = bool(predicate(obj))
            except Exception as exc:
                logger.debug("Filter '%s' raised on %r: %s", name, obj, exc)
                keep = False
            if not keep:
                self.rejection_counts[name] += 1
                return False
        self.n_passed += 1
        return True

    def filter(self, objects: Iterable[Any]) -> List[Any]:
        """
        Returns the members of an iterable that pass every filter.

        Args:
            objects (Iterable[Any]): SMILES strings, ``Molecule`` objects or
                RDKit ``Mol`` objects.

        Returns:
            List[Any]: The surviving objects, in input order.
        """
        return [obj for obj in objects if self(obj)]

    def reset_counts(self) -> None:
        """Zeroes every counter, including any stateful uniqueness filter."""
        for name in self.rejection_counts:
            self.rejection_counts[name] = 0
        self.n_seen = 0
        self.n_passed = 0
        for _, predicate in self.filters:
            if isinstance(predicate, UniquenessFilter):
                predicate.reset()

    def report(self) -> str:
        """
        Returns a human-readable breakdown of what each filter rejected.

        Returns:
            str: A multi-line report naming every filter, its rejection count
                and its share of the molecules offered.
        """
        lines = [f"FilterPipeline: {self.n_passed}/{self.n_seen} passed"]
        for name, _ in self.filters:
            count = self.rejection_counts[name]
            share = (100.0 * count / self.n_seen) if self.n_seen else 0.0
            lines.append(f"  rejected by {name}: {count} ({share:.1f}%)")
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self.filters)

    def __repr__(self) -> str:
        return f"FilterPipeline(filters={[n for n, _ in self.filters]})"


def default_filter_pipeline(profile: PropertyProfile = DEFAULT_PROFILE,
                            min_heavy_atoms: int = DEFAULT_MIN_HEAVY_ATOMS,
                            max_heavy_atoms: int = DEFAULT_MAX_HEAVY_ATOMS,
                            max_sa_score: float = DEFAULT_MAX_SA_SCORE,
                            alert_catalogs: Sequence[str] = DEFAULT_ALERT_CATALOGS,
                            unique: bool = True,
                            seen_inchikeys: Optional[Iterable[str]] = None
                            ) -> FilterPipeline:
    """
    Builds the recommended guard-rail chain, cheapest filter first.

    The order is deliberate: parsing is cheaper than descriptors, descriptors
    are cheaper than the SA score, and the SMARTS catalogs are the most
    expensive of all, so a greasy monster is dropped before anyone pays to
    match 400 PAINS patterns against it.

    Args:
        profile (PropertyProfile): Physicochemical bounds.
        min_heavy_atoms (int): Inclusive heavy-atom lower bound.
        max_heavy_atoms (int): Inclusive heavy-atom upper bound.
        max_sa_score (float): Inclusive SA-score upper bound. Pass None to skip
            the SA filter entirely.
        alert_catalogs (Sequence[str]): RDKit alert catalogs. Pass an empty
            sequence to skip structural alerts.
        unique (bool): Whether to append an InChIKey uniqueness filter. Note
            that this makes the pipeline stateful.
        seen_inchikeys (Optional[Iterable[str]]): InChIKeys already in the
            pool, forwarded to :class:`UniquenessFilter`.

    Returns:
        FilterPipeline: The assembled pipeline.
    """
    pipeline = FilterPipeline()
    pipeline.add("validity", is_valid)
    pipeline.add("single_fragment", is_single_fragment)
    pipeline.add(
        "heavy_atoms",
        lambda obj: in_heavy_atom_range(obj, min_heavy_atoms, max_heavy_atoms),
    )
    pipeline.add("properties", lambda obj: passes_property_profile(obj, profile))
    if max_sa_score is not None:
        pipeline.add("sa_score", lambda obj: passes_sa_score(obj, max_sa_score))
    if alert_catalogs:
        pipeline.add(
            "structural_alerts",
            lambda obj: passes_structural_alerts(obj, alert_catalogs),
        )
    if unique:
        pipeline.add("uniqueness", UniquenessFilter(seen_inchikeys))
    return pipeline


# --------------------------------------------------------------------------
# Evaluator pipeline steps: DataFrame -> DataFrame
# --------------------------------------------------------------------------

DEFAULT_SMILES_COLUMN = "smiles"


def make_dataframe_step(predicate: Callable[..., bool],
                        step_name: str,
                        smiles_column: str = DEFAULT_SMILES_COLUMN,
                        **predicate_kwargs) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """
    Turns a single-molecule predicate into an ``Evaluator`` pipeline step.

    This is the whole bridge described in section 3.4 of the design note: an
    ``Evaluator`` step is just a ``DataFrame -> DataFrame`` callable, so a
    filter needs no framework of its own. The returned function carries a
    ``__name__`` equal to ``step_name``, which is what ``Evaluator`` uses to
    label the step in its logs and intermediate files.

    Args:
        predicate (Callable[..., bool]): A predicate from this module.
        step_name (str): The name the step reports itself under.
        smiles_column (str): The column holding the SMILES string. Defaults to
            ``"smiles"``, the column ``Molecule._state_dict`` produces.
        **predicate_kwargs: Extra keyword arguments bound to the predicate, for
            example ``profile=FRAGMENT_PROFILE``.

    Returns:
        Callable[[pd.DataFrame], pd.DataFrame]: The pipeline step. It keeps the
            frame's index-free row order, resets the index, and logs the number
            of rows dropped.
    """
    def step(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return df
        if smiles_column not in df.columns:
            raise KeyError(
                f"Filter step '{step_name}' needs column '{smiles_column}'; "
                f"frame has {list(df.columns)}."
            )
        mask = df[smiles_column].apply(lambda s: bool(predicate(s, **predicate_kwargs)))
        kept = df[mask].reset_index(drop=True)
        dropped = len(df) - len(kept)
        if dropped:
            logger.info("Filter step '%s' dropped %d/%d rows.",
                        step_name, dropped, len(df))
        else:
            logger.debug("Filter step '%s' dropped no rows (%d in).", step_name, len(df))
        return kept

    step.__name__ = step_name
    step.__qualname__ = step_name
    step.__doc__ = (
        f"Evaluator step '{step_name}': keeps rows whose "
        f"'{smiles_column}' passes {getattr(predicate, '__name__', predicate)!r}."
    )
    return step


def validity_step(smiles_column: str = DEFAULT_SMILES_COLUMN,
                  require_single_fragment: bool = True
                  ) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """
    Returns a step dropping unparseable and, by default, multi-fragment rows.

    Args:
        smiles_column (str): The SMILES column name.
        require_single_fragment (bool): If True (the default) salts and
            mixtures are dropped as well as invalid structures.

    Returns:
        Callable[[pd.DataFrame], pd.DataFrame]: The pipeline step.
    """
    predicate = is_single_fragment if require_single_fragment else is_valid
    name = "filter_validity_single_fragment" if require_single_fragment else "filter_validity"
    return make_dataframe_step(predicate, name, smiles_column)


def heavy_atom_step(min_heavy_atoms: int = DEFAULT_MIN_HEAVY_ATOMS,
                    max_heavy_atoms: int = DEFAULT_MAX_HEAVY_ATOMS,
                    smiles_column: str = DEFAULT_SMILES_COLUMN
                    ) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """
    Returns a step enforcing the heavy-atom window.

    Args:
        min_heavy_atoms (int): Inclusive lower bound. Defaults to 8.
        max_heavy_atoms (int): Inclusive upper bound. Defaults to 40.
        smiles_column (str): The SMILES column name.

    Returns:
        Callable[[pd.DataFrame], pd.DataFrame]: The pipeline step.
    """
    return make_dataframe_step(
        in_heavy_atom_range, "filter_heavy_atoms", smiles_column,
        min_heavy_atoms=min_heavy_atoms, max_heavy_atoms=max_heavy_atoms,
    )


def property_step(profile: PropertyProfile = DEFAULT_PROFILE,
                  smiles_column: str = DEFAULT_SMILES_COLUMN
                  ) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """
    Returns a step enforcing a physicochemical profile.

    Args:
        profile (PropertyProfile): The bounds to apply.
        smiles_column (str): The SMILES column name.

    Returns:
        Callable[[pd.DataFrame], pd.DataFrame]: The pipeline step.
    """
    return make_dataframe_step(
        passes_property_profile, f"filter_properties_{profile.name}",
        smiles_column, profile=profile,
    )


def sa_score_step(max_sa_score: float = DEFAULT_MAX_SA_SCORE,
                  smiles_column: str = DEFAULT_SMILES_COLUMN
                  ) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """
    Returns a step enforcing an SA-score ceiling.

    If RDKit's Contrib tree is unavailable the step warns once and keeps every
    valid row, rather than emptying the population.

    Args:
        max_sa_score (float): Inclusive upper bound. Defaults to 6.0.
        smiles_column (str): The SMILES column name.

    Returns:
        Callable[[pd.DataFrame], pd.DataFrame]: The pipeline step.
    """
    if not sa_score_available():
        logger.warning("SA score unavailable; 'filter_sa_score' will keep every valid row.")
    return make_dataframe_step(
        passes_sa_score, "filter_sa_score", smiles_column, max_sa_score=max_sa_score,
    )


def structural_alert_step(catalogs: Sequence[str] = DEFAULT_ALERT_CATALOGS,
                          smiles_column: str = DEFAULT_SMILES_COLUMN
                          ) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """
    Returns a step dropping rows matching RDKit structural-alert catalogs.

    Args:
        catalogs (Sequence[str]): Catalog names, for example
            ``("PAINS", "BRENK")``. Defaults to ``("PAINS",)``.
        smiles_column (str): The SMILES column name.

    Returns:
        Callable[[pd.DataFrame], pd.DataFrame]: The pipeline step.
    """
    label = "_".join(sorted(c.upper() for c in catalogs)) or "none"
    return make_dataframe_step(
        passes_structural_alerts, f"filter_alerts_{label}",
        smiles_column, catalogs=tuple(catalogs),
    )


def unstable_group_step(rules: Optional[Sequence[UnstableGroupRule]] = None,
                        rule_names: Optional[Sequence[str]] = None,
                        smiles_column: str = DEFAULT_SMILES_COLUMN
                        ) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """
    Returns a step dropping rows carrying an unstable functional group.

    Place it in the **cheap 2D stage**, before any conformer embedding, oracle
    call or docking: everything it rejects is rejected on a substructure match,
    and nothing it rejects is worth a second of 3D time. It is part of
    :func:`default_filter_steps` for that reason; see that function for the
    argument that turns it off.

    Args:
        rules (Optional[Sequence[UnstableGroupRule]]): A table replacing
            :data:`UNSTABLE_GROUP_RULES`.
        rule_names (Optional[Sequence[str]]): Apply only these rules, by name.
        smiles_column (str): The SMILES column name.

    Returns:
        Callable[[pandas.DataFrame], pandas.DataFrame]: The pipeline step.

    Raises:
        KeyError: If ``rule_names`` names a rule that is not in the table.
    """
    table = _resolve_unstable_rules(rules, rule_names)
    return make_dataframe_step(
        is_chemically_plausible, "filter_unstable_groups", smiles_column,
        rules=table,
    )


def uniqueness_step(smiles_column: str = DEFAULT_SMILES_COLUMN,
                    inchikey_column: Optional[str] = "inchikey",
                    keep: str = "first",
                    seen_inchikeys: Optional[Iterable[str]] = None
                    ) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """
    Returns a step deduplicating rows by InChIKey.

    ``Molecule._state_dict`` already exports an ``inchikey`` column, so the
    step uses it when present and recomputes it from SMILES otherwise.

    Args:
        smiles_column (str): The SMILES column, used as the fallback source.
        inchikey_column (Optional[str]): The InChIKey column to use when it is
            present in the frame. Pass None to always recompute.
        keep (str): Which duplicate to keep, ``"first"`` or ``"last"``, as in
            ``DataFrame.drop_duplicates``.
        seen_inchikeys (Optional[Iterable[str]]): Keys considered already
            present, for example those of the surviving pool; rows matching
            them are dropped even if they are unique within the frame.

    Returns:
        Callable[[pd.DataFrame], pd.DataFrame]: The pipeline step. Rows with no
            computable InChIKey are dropped, since they cannot be deduplicated
            and are invalid anyway.
    """
    already_seen = set(seen_inchikeys or ())

    def filter_uniqueness(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return df
        if inchikey_column and inchikey_column in df.columns:
            keys = df[inchikey_column].astype(object)
            missing = keys.isna() | (keys.astype(str).str.len() == 0)
            if missing.any():
                keys = keys.where(~missing, df.loc[:, smiles_column].apply(inchikey_of))
        elif smiles_column in df.columns:
            keys = df[smiles_column].apply(inchikey_of)
        else:
            raise KeyError(
                "Filter step 'filter_uniqueness' needs either column "
                f"'{inchikey_column}' or '{smiles_column}'; frame has {list(df.columns)}."
            )
        keys = keys.astype(str)
        mask = (keys.str.len() > 0) & (~keys.isin(already_seen))
        kept = df[mask].copy()
        kept_keys = keys[mask]
        kept = kept[~kept_keys.duplicated(keep=keep)].reset_index(drop=True)
        already_seen.update(keys[mask].tolist())
        dropped = len(df) - len(kept)
        if dropped:
            logger.info("Filter step 'filter_uniqueness' dropped %d/%d rows.",
                        dropped, len(df))
        return kept

    filter_uniqueness.__name__ = "filter_uniqueness"
    return filter_uniqueness


def default_filter_steps(profile: PropertyProfile = DEFAULT_PROFILE,
                         min_heavy_atoms: int = DEFAULT_MIN_HEAVY_ATOMS,
                         max_heavy_atoms: int = DEFAULT_MAX_HEAVY_ATOMS,
                         max_sa_score: Optional[float] = DEFAULT_MAX_SA_SCORE,
                         alert_catalogs: Sequence[str] = DEFAULT_ALERT_CATALOGS,
                         reject_unstable_groups: bool = True,
                         unique: bool = True,
                         smiles_column: str = DEFAULT_SMILES_COLUMN
                         ) -> List[Callable[[pd.DataFrame], pd.DataFrame]]:
    """
    Builds the guard-rail steps in the order an ``Evaluator`` should run them.

    Splice the result into an ``Evaluator`` pipeline in front of the expensive
    scoring steps::

        from pepflex.core.evaluator import Evaluator
        from pepflex.molecule.filters import default_filter_steps

        evaluator = Evaluator(
            evaluation_pipeline=default_filter_steps() + [score_with_oracle],
            ranker_function=rank_by_score,
        )

    Args:
        profile (PropertyProfile): Physicochemical bounds.
        min_heavy_atoms (int): Inclusive heavy-atom lower bound.
        max_heavy_atoms (int): Inclusive heavy-atom upper bound.
        max_sa_score (Optional[float]): SA-score ceiling, or None to skip it.
        alert_catalogs (Sequence[str]): Alert catalogs, or an empty sequence to
            skip them.
        reject_unstable_groups (bool): Whether to apply
            :data:`UNSTABLE_GROUP_RULES`. **Defaults to True**, which is a
            change of behaviour and is argued for in the note below; pass False
            to restore the previous default set, and ``unstable_group_step``
            with ``rule_names=`` to keep most of it.
        unique (bool): Whether to append InChIKey deduplication.
        smiles_column (str): The SMILES column name.

    Returns:
        List[Callable[[pd.DataFrame], pd.DataFrame]]: The ordered steps.

    Note:
        **Why the unstable-group filter is on by default, and BRENK is not.**
        The two look like the same kind of opt-in judgement and are not. BRENK
        is a *screening-library cleanliness* heuristic that flags aspirin and
        paracetamol: switching it on changes what counts as a good molecule, so
        the user has to choose. :data:`UNSTABLE_GROUP_RULES` rejects structures
        that are not molecules anyone could work with -- a peroxide, an acyl
        chloride, a gem-diol -- and it is pinned by a test asserting that it
        flags no marketed drug and no stable reference motif. The asymmetry
        that settles it is the failure mode: a BRENK false positive costs a
        molecule the user can see is good, while an unstable-group *false
        negative* is silent, arrives on a Pareto front looking like a result,
        and is not caught by PAINS, by the property envelope or by the SA score
        -- all three of which passed 12 implausible molecules onto a 47-member
        front. A filter whose omission is invisible belongs on by default. The
        cost of the choice is stated plainly: a campaign whose designed warhead
        is an epoxide, an acrylamide-adjacent electrophile or a disulfide must
        pass ``reject_unstable_groups=False`` or name a subset with
        ``rule_names=``, and will otherwise watch its chemistry disappear. That
        is one argument in a signature, against a defect that is otherwise only
        found by reading the front by hand.
    """
    steps: List[Callable[[pd.DataFrame], pd.DataFrame]] = [
        validity_step(smiles_column),
        heavy_atom_step(min_heavy_atoms, max_heavy_atoms, smiles_column),
        property_step(profile, smiles_column),
    ]
    if max_sa_score is not None:
        steps.append(sa_score_step(max_sa_score, smiles_column))
    if alert_catalogs:
        steps.append(structural_alert_step(alert_catalogs, smiles_column))
    if reject_unstable_groups:
        steps.append(unstable_group_step(smiles_column=smiles_column))
    if unique:
        steps.append(uniqueness_step(smiles_column))
    return steps
