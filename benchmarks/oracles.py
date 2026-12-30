# -*- coding: utf-8 -*-

"""
The oracles a benchmark optimises, and what each one may honestly be called.

Two families live here, and **the distinction between them is the whole point
of this module**:

``source="guacamol"`` -- the reference oracles
    Built by calling GuacaMol's own
    :func:`guacamol.benchmark_suites.goal_directed_benchmark_suite`, which
    returns the twenty goal-directed v2 tasks with the target structures,
    fingerprint types, thresholds, score modifiers and geometric means written
    by its authors. **No parameter is chosen here and no scoring code is
    reimplemented**; this module only looks the task up by name and hands back
    ``benchmark.objective.score``. A score from one of these is a GuacaMol
    score, in the sense that the oracle is GuacaMol's -- subject to the caveats
    about budget, starting population and seed count that belong to the *run*,
    not to the oracle, and that the harness records with every result.

    Requires the optional ``guacamol`` package; see :mod:`benchmarks._compat`
    for why it needs ``--no-deps`` and for the one-alias shim that makes it
    importable. Needs no ChEMBL dataset and no trained model: the goal-directed
    scoring functions are RDKit descriptor and fingerprint arithmetic.

``source="local"`` -- not GuacaMol, and never described as such
    Two small oracles defined *here*, with RDKit only, so that the test suite
    and a first smoke run work on a clean install with no optional package at
    all. They are deliberately given names no GuacaMol task has
    (``qed_local``, ``aspirin_tanimoto_local``), they are documented below with
    every parameter spelled out, and **a number from them must never be placed
    in a sentence containing the word GuacaMol**. They exist to prove the
    harness runs, not to produce a comparable figure.

References:
    Brown, N.; Fiscato, M.; Segler, M. H. S.; Vaucher, A. C. GuacaMol:
    Benchmarking Models for De Novo Molecular Design. *J. Chem. Inf. Model.*
    2019, 59, 1096-1108. DOI: 10.1021/acs.jcim.8b00839. MIT licensed.

    Bickerton, G. R.; Paolini, G. V.; Besnard, J.; Muresan, S.; Hopkins, A. L.
    Quantifying the chemical beauty of drugs. *Nat. Chem.* 2012, 4, 90-98.
    DOI: 10.1038/nchem.1243 -- the QED behind ``qed_local``.

    Rogers, D.; Hahn, M. Extended-connectivity fingerprints. *J. Chem. Inf.
    Model.* 2010, 50, 742-754. DOI: 10.1021/ci100050t -- the ECFP4 behind
    ``aspirin_tanimoto_local``.
"""

import logging
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from ._compat import (GUACAMOL_INSTALL_HINT, ensure_guacamol_importable,
                      guacamol_available, guacamol_unavailable_reason)

logger = logging.getLogger(__name__)

__all__ = [
    "GUACAMOL_CORRUPT_SCORE",
    "OracleSpec",
    "ORACLES",
    "oracle_names",
    "get_oracle_spec",
    "build_oracle",
    "guacamol_available",
    "guacamol_unavailable_reason",
    "GUACAMOL_INSTALL_HINT",
]


#: The sentinel GuacaMol returns for a structure RDKit cannot parse.
#:
#: ``guacamol.scoring_function.ScoringFunction`` carries a ``corrupt_score``
#: attribute defaulting to **-1.0** and returns it instead of raising when
#: ``smiles_to_rdkit_mol`` fails. Measured, not assumed: every v2 goal-directed
#: task returns exactly -1.0 for ``"not a molecule"``.
#:
#: This is outside the [0, 1] interval that every metric in
#: :mod:`benchmarks.metrics` is defined on, so :func:`build_oracle` maps it to
#: 0.0 -- the worst attainable score -- and says so here rather than letting a
#: negative number reach an AUC. Three things make that safe rather than a
#: quiet alteration of a reference implementation:
#:
#: * It fires **only** for input RDKit cannot parse at all, never for a parsable
#:   molecule, so no chemistry score is touched.
#: * PepFlex's own filter pipeline drops unparseable structures before the
#:   scoring step, so in a real run the sentinel is not reached; the mapping is
#:   robustness for direct calls and for the tests.
#: * 0.0 is what the local oracles already return for the same input, so the
#:   two families agree on what "cannot be scored" means.
GUACAMOL_CORRUPT_SCORE = -1.0


# ---------------------------------------------------------------------------
# The specification record
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OracleSpec:
    """
    Everything needed to build one oracle, and to describe it truthfully.

    Attributes:
        key (str): The slug a configuration or the CLI names.
        guacamol_name (Optional[str]): The exact ``benchmark.name`` in
            GuacaMol's v2 goal-directed suite, or None for a local oracle. This
            is the join key -- it is not a label this module invents.
        kind (str): Which family of task this is, in GuacaMol's own taxonomy:
            ``rediscovery``, ``similarity``, ``isomer``, ``mpo``, ``median``,
            ``smarts``, ``hop``, or ``local`` for the two defined here. The
            families stress different things, which is why a benchmark set must
            span several of them: an operator set can pass one and fail another.
        source (str): ``"guacamol"`` (reference implementation, unmodified) or
            ``"local"`` (defined in this file, **not** a GuacaMol oracle).
        description (str): One line, for the results file.
        reference_smiles (Optional[str]): A structure whose score is known a
            priori, used by the tests as a correctness anchor.
        reference_score (Optional[float]): What ``reference_smiles`` must score.
        reference_tolerance (float): Absolute tolerance on that score.
    """

    key: str
    kind: str
    source: str
    description: str
    guacamol_name: Optional[str] = None
    reference_smiles: Optional[str] = None
    reference_score: Optional[float] = None
    reference_tolerance: float = 1e-6

    @property
    def is_guacamol(self) -> bool:
        """
        Reports whether this oracle is GuacaMol's own implementation.

        Returns:
            bool: True only for ``source == "guacamol"``.
        """
        return self.source == "guacamol"

    def as_dict(self) -> Dict[str, object]:
        """
        Serializes the spec for the provenance record written beside results.

        Returns:
            Dict[str, object]: Every field, JSON-ready.
        """
        return {
            "key": self.key,
            "kind": self.kind,
            "source": self.source,
            "description": self.description,
            "guacamol_name": self.guacamol_name,
        }


# ---------------------------------------------------------------------------
# Local oracles -- NOT GuacaMol
# ---------------------------------------------------------------------------

#: Aspirin, the target of ``aspirin_tanimoto_local``. Canonical RDKit SMILES.
_ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"


def _qed_local(smiles: str) -> float:
    """
    Scores a molecule by RDKit's QED, unmodified.

    **This is not a GuacaMol oracle.** GuacaMol does ship a QED benchmark, but
    it is not part of the v2 goal-directed suite and this function does not
    reproduce it; it is plain ``rdkit.Chem.QED.qed``, whose range is already
    [0, 1] by construction.

    Every parameter: none. QED is called with its default ADS weights
    (``QED.WEIGHT_MEAN``), which is what ``QED.qed`` uses.

    Args:
        smiles (str): The structure to score.

    Returns:
        float: QED in [0, 1]; 0.0 for anything RDKit cannot parse, so that an
            unparseable structure is the worst possible candidate rather than
            an exception inside a GA round.
    """
    from rdkit import Chem
    from rdkit.Chem import QED

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0.0
    try:
        return float(QED.qed(mol))
    except Exception:  # pragma: no cover - RDKit raises on exotic valences
        return 0.0


def _build_aspirin_tanimoto_local() -> Callable[[str], float]:
    """
    Builds an oracle scoring raw ECFP4 Tanimoto similarity to aspirin.

    **This is not a GuacaMol oracle and must not be compared with one.**
    GuacaMol's rediscovery tasks apply a score modifier on top of the raw
    similarity and target other molecules; this is the bare Tanimoto
    coefficient, which is why it is named ``*_local``. It is here because it is
    the cheapest possible oracle with a *known* reference value -- aspirin
    scores exactly 1.0 against itself -- which makes it the right anchor for a
    harness test.

    Every parameter chosen here, none inherited from any paper:

    * target: aspirin, ``CC(=O)Oc1ccccc1C(=O)O``
    * fingerprint: Morgan, radius 2, 2048 bits (the usual reading of "ECFP4")
    * no feature invariants, no chirality
    * metric: Tanimoto, used raw with **no score modifier**

    The generator and the target fingerprint are built once per *run* rather
    than once per *call*: a 10,000-call benchmark would otherwise re-parse
    aspirin ten thousand times.

    Returns:
        Callable[[str], float]: ``(smiles) -> Tanimoto in [0, 1]``; 0.0 for an
            unparseable structure, so a bad structure is the worst candidate
            rather than an exception inside a GA round.
    """
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    target_fp = generator.GetFingerprint(Chem.MolFromSmiles(_ASPIRIN))

    def oracle(smiles: str) -> float:
        """Raw ECFP4 Tanimoto to aspirin; see ``_aspirin_tanimoto_local``."""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return 0.0
        return float(DataStructs.TanimotoSimilarity(
            target_fp, generator.GetFingerprint(mol)))

    oracle.__name__ = "aspirin_tanimoto_local"
    return oracle


def _build_qed_local() -> Callable[[str], float]:
    """
    Builds the QED oracle.

    Returns:
        Callable[[str], float]: :func:`_qed_local` itself, which is already
            stateless and needs nothing cached.
    """
    return _qed_local


_LOCAL_BUILDERS: Dict[str, Callable[[], Callable[[str], float]]] = {
    "qed_local": _build_qed_local,
    "aspirin_tanimoto_local": _build_aspirin_tanimoto_local,
}


# ---------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------

#: Every oracle this package can run, keyed by slug.
#:
#: The GuacaMol entries are the complete v2 goal-directed suite -- the same
#: twenty tasks as the published table -- so that a user with their own
#: hardware can run any of them without editing this file. The four marked in
#: :data:`benchmarks.configs.REQUIRED_FAMILIES` are the ones this project
#: actually measured, chosen to span four different task families.
ORACLES: Dict[str, OracleSpec] = {}


def _register(spec: OracleSpec) -> None:
    """
    Adds a spec to :data:`ORACLES`, rejecting a duplicate key.

    Args:
        spec (OracleSpec): The specification to register.

    Raises:
        ValueError: If the key is already taken.
    """
    if spec.key in ORACLES:
        raise ValueError(f"duplicate oracle key {spec.key!r}")
    ORACLES[spec.key] = spec


# -- the reference suite ----------------------------------------------------
# (key, guacamol name, kind, description, reference smiles, reference score)
_GUACAMOL_V2: List[tuple] = [
    ("celecoxib_rediscovery", "Celecoxib rediscovery", "rediscovery",
     "ECFP4 Tanimoto to celecoxib; 1.0 only on celecoxib itself.",
     "CC1=CC=C(C=C1)C1=CC(=NN1C1=CC=C(C=C1)S(N)(=O)=O)C(F)(F)F", 1.0),
    ("troglitazone_rediscovery", "Troglitazone rediscovery", "rediscovery",
     "ECFP4 Tanimoto to troglitazone.",
     "Cc1c(C)c2OC(C)(COc3ccc(CC4SC(=O)NC4=O)cc3)CCc2c(C)c1O", 1.0),
    ("thiothixene_rediscovery", "Thiothixene rediscovery", "rediscovery",
     "ECFP4 Tanimoto to thiothixene.",
     "CN(C)S(=O)(=O)c1ccc2Sc3ccccc3C(=CCCN4CCN(C)CC4)c2c1", 1.0),
    ("aripiprazole_similarity", "Aripiprazole similarity", "similarity",
     "ECFP4 Tanimoto to aripiprazole, thresholded at 0.75.",
     "Clc4cccc(N3CCN(CCCCOc2ccc1c(NC(=O)CC1)c2)CC3)c4Cl", 1.0),
    ("albuterol_similarity", "Albuterol similarity", "similarity",
     "FCFP4 Tanimoto to albuterol, thresholded at 0.75.",
     "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1", 1.0),
    ("mestranol_similarity", "Mestranol similarity", "similarity",
     "AP Tanimoto to mestranol, thresholded at 0.75.",
     "COc1ccc2[C@H]3CC[C@@]4(C)[C@@H](CC[C@@]4(O)C#C)[C@@H]3CCc2c1", 1.0),
    ("isomers_c11h24", "C11H24", "isomer",
     "Hit the molecular formula C11H24 exactly.",
     "CCCCCCCCCCC", 1.0),
    ("isomers_c9h10n2o2pf2cl", "C9H10N2O2PF2Cl", "isomer",
     "Hit the molecular formula C9H10N2O2PF2Cl exactly.", None, None),
    ("median1", "Median molecules 1", "median",
     "Geometric mean of similarity to camphor and to menthol.", None, None),
    ("median2", "Median molecules 2", "median",
     "Geometric mean of similarity to tadalafil and to sildenafil.", None, None),
    ("osimertinib_mpo", "Osimertinib MPO", "mpo",
     "Osimertinib similarity traded against TPSA and cLogP.", None, None),
    ("fexofenadine_mpo", "Fexofenadine MPO", "mpo",
     "Fexofenadine similarity traded against TPSA and cLogP.", None, None),
    ("ranolazine_mpo", "Ranolazine MPO", "mpo",
     "Ranolazine similarity traded against cLogP, TPSA and fluorine count.",
     None, None),
    ("perindopril_mpo", "Perindopril MPO", "mpo",
     "Perindopril similarity traded against aromatic ring count.", None, None),
    ("amlodipine_mpo", "Amlodipine MPO", "mpo",
     "Amlodipine similarity traded against ring count.", None, None),
    ("sitagliptin_mpo", "Sitagliptin MPO", "mpo",
     "Sitagliptin-like with a different formula, cLogP and TPSA.", None, None),
    ("zaleplon_mpo", "Zaleplon MPO", "mpo",
     "Zaleplon similarity with the formula C19H17N3O2.", None, None),
    ("valsartan_smarts", "Valsartan SMARTS", "smarts",
     "Contain the valsartan SMARTS while matching sitagliptin physchem.",
     None, None),
    ("deco_hop", "Deco Hop", "hop",
     "Keep a pharmacophore, change the decoration.", None, None),
    ("scaffold_hop", "Scaffold Hop", "hop",
     "Keep the decoration, change the scaffold.", None, None),
]

for _key, _name, _kind, _desc, _ref_smiles, _ref_score in _GUACAMOL_V2:
    _register(OracleSpec(
        key=_key, kind=_kind, source="guacamol", description=_desc,
        guacamol_name=_name, reference_smiles=_ref_smiles,
        reference_score=_ref_score,
        # GuacaMol's rediscovery and similarity modifiers are piecewise-linear
        # in the raw Tanimoto; a self-comparison lands on 1.0 analytically, but
        # a loose tolerance costs nothing and survives a fingerprint change.
        reference_tolerance=1e-9))

_register(OracleSpec(
    key="qed_local", kind="local", source="local",
    description="RDKit QED. NOT a GuacaMol oracle; see benchmarks.oracles.",
    reference_smiles=None, reference_score=None))

_register(OracleSpec(
    key="aspirin_tanimoto_local", kind="local", source="local",
    description=("Raw ECFP4 Tanimoto to aspirin. NOT a GuacaMol oracle; see "
                 "benchmarks.oracles."),
    reference_smiles=_ASPIRIN, reference_score=1.0,
    reference_tolerance=1e-9))


def oracle_names(source: Optional[str] = None) -> List[str]:
    """
    Lists the registered oracle slugs.

    Args:
        source (Optional[str]): Restrict to ``"guacamol"`` or ``"local"``.
            Defaults to None, meaning every oracle.

    Returns:
        List[str]: The slugs, in registration order.
    """
    return [key for key, spec in ORACLES.items()
            if source is None or spec.source == source]


def get_oracle_spec(key: str) -> OracleSpec:
    """
    Looks a specification up by slug.

    Args:
        key (str): The oracle slug.

    Returns:
        OracleSpec: The specification.

    Raises:
        KeyError: If no such oracle is registered, with the available slugs in
            the message.
    """
    try:
        return ORACLES[key]
    except KeyError:
        raise KeyError(
            f"unknown oracle {key!r}. Registered: {sorted(ORACLES)}") from None


def build_oracle(key: str) -> Callable[[str], float]:
    """
    Builds a callable oracle from its slug.

    For a GuacaMol oracle this imports the reference package, builds the v2
    goal-directed suite, finds the task by its exact published name and returns
    that task's own scoring function. Nothing about the scoring is reimplemented
    or reparameterised here.

    Args:
        key (str): The oracle slug, from :func:`oracle_names`.

    Returns:
        Callable[[str], float]: ``(smiles) -> score``, bounded in [0, 1] for
            every oracle in this registry.

    Raises:
        KeyError: If the slug is unknown.
        ImportError: If a GuacaMol oracle is asked for and ``guacamol`` cannot
            be imported. The message carries the install hint.
    """
    spec = get_oracle_spec(key)

    if spec.source == "local":
        return _LOCAL_BUILDERS[key]()

    if not guacamol_available():
        raise ImportError(
            f"oracle {key!r} is GuacaMol's own implementation and guacamol is "
            f"not importable: {guacamol_unavailable_reason()}")

    ensure_guacamol_importable()
    from guacamol.benchmark_suites import goal_directed_benchmark_suite

    suite = goal_directed_benchmark_suite("v2")
    by_name = {benchmark.name: benchmark for benchmark in suite}
    try:
        benchmark = by_name[spec.guacamol_name]
    except KeyError:  # pragma: no cover - guards a guacamol rename
        raise KeyError(
            f"GuacaMol no longer publishes a v2 goal-directed task named "
            f"{spec.guacamol_name!r}; it offers {sorted(by_name)}. The "
            f"registry entry for {key!r} is stale.") from None

    objective = benchmark.objective

    def oracle(smiles: str) -> float:
        """
        GuacaMol's own scoring function for this task.

        The returned value is GuacaMol's, with one documented exception: its
        ``corrupt_score`` sentinel for an unparseable structure is mapped to
        0.0, for the reasons set out at :data:`GUACAMOL_CORRUPT_SCORE`.
        """
        score = float(objective.score(smiles))
        if score < 0.0:
            logger.debug(
                "benchmarks: oracle %s returned the corrupt-structure sentinel "
                "%.1f for %r; reporting 0.0.", key, score, smiles)
            return 0.0
        return score

    oracle.__name__ = key
    return oracle
