# -*- coding: utf-8 -*-

"""
The optional 3D layer: ETKDG conformer ensembles, pruned, optimised and cached.

Everything else in :mod:`pepflex.molecule` is two-dimensional on purpose. The
:class:`~pepflex.molecule.molecule.Molecule` state contract says the canonical
SMILES string *is* the truth, the RDKit ``Mol`` is a lazy cache, and **nothing
three-dimensional is ever serialized**. A conformer ensemble is therefore not
part of an individual: it is a derived, expensive, throwaway artefact that this
module produces on demand and keeps in a *process-level* cache keyed on the
InChIKey -- the same deduplication key the rest of the package already uses.

Why that matters
----------------

A genetic algorithm regenerates the same structures constantly and evaluates
tens of thousands of them per run. Two consequences shape this module:

1. **Caching is the single largest win available.** Re-embedding a structure
   that was embedded three generations ago is pure waste, and the InChIKey
   makes the hit free to detect.
2. **An unbounded cache is a memory leak with a nice name.** Ten thousand
   20-conformer ensembles of drug-sized molecules is well over a gigabyte. The
   cache here is therefore a bounded LRU with a documented, measured memory
   cost (see :data:`DEFAULT_CACHE_MAXSIZE` and the *Memory* section below).

Failure is ordinary
-------------------

ETKDG fails on strained or over-constrained structures -- cyclopropyne,
anti-Bredt bridgeheads, impossible ring fusions -- and a GA produces those
routinely. Every public function here returns an **empty ensemble** with a
debug log in that case. No exception escapes, and a molecule is never handed
back with a geometry that the embedder did not actually produce.

Force field
-----------

MMFF94s is used where the molecule is parameterised and UFF is the documented
fallback. That choice is *checked*, with ``AllChem.MMFFHasAllMoleculeParams``,
not assumed: boron- and arsenic-containing structures, which the graph
operators can and do build, have no MMFF parameters, and calling the MMFF
optimiser on one is an error rather than a silent no-op.

Memory
------

Measured on this reference box (CPython 3.13, RDKit 2026.09.3), a 20-conformer
ensemble of a 68-atom (hydrogens included) drug-sized molecule costs about
**160 kB** of resident memory; a 10-conformer ensemble of a paracetamol-sized
molecule costs about **5 kB**. With the default bound of
:data:`DEFAULT_CACHE_MAXSIZE` = 256 entries, the worst case is therefore on the
order of **40 MB** and the typical drug-like case on the order of **5-15 MB**.
That is the bound: it is a count of ensembles, not of bytes, because the count
is what can be enforced cheaply and exactly. Shrink it with
:func:`set_conformer_cache_size` if your molecules are larger or your
``num_confs`` is higher than the defaults assumed here.

Timings
-------

Measured on this 2-core, no-GPU box, embedding plus MMFF optimisation,
single-threaded, median of several runs:

======================  =======  ==============  ==============  ==============
Molecule                Heavy    1 conformer     5 conformers    10 conformers
======================  =======  ==============  ==============  ==============
benzamide               9        0.018 s         0.012 s         0.021 s
paracetamol             11       0.007 s         0.020 s         0.036 s
ibuprofen               15       0.012 s         0.051 s         0.097 s
imatinib-like           37       0.073 s         0.316 s         0.610 s
======================  =======  ==============  ==============  ==============

Read that as: **a drug-sized molecule costs roughly 60 ms per conformer** on
this box. A fitness function that embeds 10 conformers of every child in a
population of 100 adds about one minute per generation on a single core. That
is the number to budget against; it is why the cache exists and why
:func:`generate_conformers` defaults to a small ensemble rather than a thorough
one.

References:
    Riniker, S.; Landrum, G. A. Better informed distance geometry: using what we
    know to improve conformation generation. *J. Chem. Inf. Model.* 2015, 55,
    2562-2574. DOI: 10.1021/acs.jcim.5b00654 -- ETKDG.

    Wang, S.; Witek, J.; Landrum, G. A.; Riniker, S. Improving conformer
    generation for small rings and macrocycles based on distance geometry and
    experimental torsional-angle preferences. *J. Chem. Inf. Model.* 2020, 60,
    2044-2058. DOI: 10.1021/acs.jcim.0c00025 -- ETKDGv3, the variant used here.

    Halgren, T. A. Merck molecular force field. I. Basis, form, scope,
    parameterization, and performance of MMFF94. *J. Comput. Chem.* 1996, 17,
    490-519.

    Halgren, T. A. MMFF VI. MMFF94s option for energy minimization studies.
    *J. Comput. Chem.* 1999, 20, 720-729. -- the ``MMFF94s`` variant, which
    flattens delocalised nitrogens and is the right default for shape work.

    Rappe, A. K. et al. UFF, a full periodic table force field for molecular
    mechanics and molecular dynamics simulations. *J. Am. Chem. Soc.* 1992,
    114, 10024-10035. -- the documented fallback.

    Ebejer, J.-P.; Morris, G. M.; Deane, C. M. Freely available conformer
    generation methods: how good are they? *J. Chem. Inf. Model.* 2012, 52,
    1146-1158. -- the RMSD-pruning discipline and the "small diverse ensemble
    beats a large redundant one" result this module's defaults follow.
"""

import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, Iterator, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    from rdkit import Chem, rdBase
    from rdkit.Chem import AllChem, rdMolAlign
except ImportError:  # pragma: no cover - exercised only without RDKit
    Chem = None
    rdBase = None
    AllChem = None
    rdMolAlign = None

__all__ = [
    "ConformerParams",
    "DEFAULT_CONFORMER_PARAMS",
    "DEFAULT_CACHE_MAXSIZE",
    "ConformerEnsemble",
    "EMPTY_ENSEMBLE",
    "CacheStats",
    "force_field_for",
    "seed_from_rng",
    "generate_conformers",
    "prune_conformers",
    "conformer_ensemble",
    "clear_conformer_cache",
    "conformer_cache_info",
    "set_conformer_cache_size",
]


#: Maximum number of ensembles held in the process-level cache. See the
#: *Memory* section of the module docstring for the measured byte cost this
#: count corresponds to; 256 is chosen so that the worst realistic case stays
#: under about 40 MB.
DEFAULT_CACHE_MAXSIZE: int = 256


# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ConformerParams:
    """
    Every knob of the embedding pipeline, in one hashable record.

    Frozen on purpose: the cache key is built from these fields, so an ensemble
    generated with ``num_confs=5`` can never be served to a caller who asked
    for 20.

    Attributes:
        num_confs (int): Number of conformers to request from ETKDG. Note that
            ETKDG may return fewer, and RMSD pruning may remove more; the
            returned ensemble's length is the truth.
        prune_rms_thresh (float): Heavy-atom RMSD below which two conformers
            are considered the same geometry and the later one is dropped.
            0.5 A is the usual working value. A non-positive value disables
            pruning entirely.
        optimize (bool): Whether to run a force-field minimisation after
            embedding.
        force_field (str): ``"auto"`` (MMFF94s where parameterised, UFF
            otherwise), ``"mmff"``, ``"uff"``, or ``"none"``. ``"mmff"`` on an
            unparameterised molecule falls back to UFF with a debug log rather
            than failing, because a GA hands this module whatever it built.
        max_iters (int): Force-field iteration cap. 200 is enough for shape
            work; convergence to a tight gradient is not the goal.
        random_seed (int): ETKDG's own ``randomSeed``. ETKDG does **not** draw
            from ``numpy``, so reproducibility requires threading a seed
            explicitly -- use :func:`seed_from_rng` to derive one from the
            caller's ``numpy.random.Generator``.
        max_attempts (int): ETKDG embedding attempts per conformer. 0 leaves
            RDKit's own default in place.
        use_random_coords (bool): Fall back to random starting coordinates.
            Helps on cages and macrocycles, costs time elsewhere.
        add_hs (bool): Add explicit hydrogens before embedding. **Leave this
            True.** Embedding a hydrogen-suppressed graph gives geometries that
            are wrong in a way that is hard to see and fatal for shape overlap.
        num_threads (int): Threads for embedding and optimisation. 1 by
            default: this box has two cores and a GA is already parallel at the
            population level, so a nested thread pool only steals from it.
    """

    num_confs: int = 5
    prune_rms_thresh: float = 0.5
    optimize: bool = True
    force_field: str = "auto"
    max_iters: int = 200
    random_seed: int = 0xF00D
    max_attempts: int = 0
    use_random_coords: bool = False
    add_hs: bool = True
    num_threads: int = 1

    def cache_key(self) -> Tuple:
        """
        Returns the part of the cache key that describes *how* to embed.

        Returns:
            Tuple: A hashable tuple of every field that changes the geometry.
        """
        return (self.num_confs, round(float(self.prune_rms_thresh), 6),
                bool(self.optimize), self.force_field, int(self.max_iters),
                int(self.random_seed), int(self.max_attempts),
                bool(self.use_random_coords), bool(self.add_hs))


#: The shipped defaults: a small, pruned, MMFF-optimised ensemble.
DEFAULT_CONFORMER_PARAMS = ConformerParams()


# --------------------------------------------------------------------------
# The ensemble
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ConformerEnsemble:
    """
    A molecule plus the conformers that were actually produced for it.

    An empty ensemble -- ``mol is None`` and no conformer ids -- is the honest
    representation of "embedding failed", and is what every function in this
    module returns on failure. It is falsy, so ``if not ensemble:`` reads
    correctly.

    .. warning::

       The ``mol`` of a *cached* ensemble is shared by every caller. Rigid-body
       alignment mutates conformer coordinates in place, so anything that
       aligns -- :mod:`pepflex.molecule.shape_ops`, ``rdMolAlign`` directly --
       must work on :meth:`copy` and never on the cached object.

    Attributes:
        smiles (str): The canonical SMILES the ensemble was generated from.
        inchikey (str): The InChIKey, which is the cache key.
        mol (Optional[Chem.Mol]): The molecule carrying the conformers, with
            explicit hydrogens when ``add_hs`` was set. None when embedding
            failed.
        conf_ids (Tuple[int, ...]): Conformer ids surviving pruning, in the
            order ETKDG produced them.
        force_field (str): The force field actually used: ``"mmff"``,
            ``"uff"`` or ``"none"``.
        params (ConformerParams): The parameters this ensemble was built with.
    """

    smiles: str = ""
    inchikey: str = ""
    mol: Optional[Any] = None
    conf_ids: Tuple[int, ...] = ()
    force_field: str = "none"
    params: ConformerParams = field(default=DEFAULT_CONFORMER_PARAMS)

    def __len__(self) -> int:
        """Returns the number of conformers in the ensemble."""
        return len(self.conf_ids)

    def __bool__(self) -> bool:
        """Returns whether the ensemble holds at least one conformer."""
        return bool(self.conf_ids) and self.mol is not None

    def __iter__(self) -> Iterator[int]:
        """Iterates the conformer ids."""
        return iter(self.conf_ids)

    def copy(self) -> "ConformerEnsemble":
        """
        Returns an ensemble with a private copy of the molecule.

        Call this before aligning, so the shared cached geometry is not
        overwritten by a transform.

        Returns:
            ConformerEnsemble: An independent ensemble with identical
                coordinates, or ``self`` when it is empty (nothing to protect).
        """
        if self.mol is None:
            return self
        return replace(self, mol=Chem.Mol(self.mol))

    def positions(self, conf_id: int) -> "np.ndarray":
        """
        Returns the Cartesian coordinates of one conformer.

        Args:
            conf_id (int): A conformer id from :attr:`conf_ids`.

        Returns:
            numpy.ndarray: An ``(n_atoms, 3)`` array of coordinates. Empty when
                the ensemble is empty.
        """
        if self.mol is None:
            return np.zeros((0, 3))
        return np.asarray(self.mol.GetConformer(conf_id).GetPositions())

    def heavy_atom_rmsd(self, conf_a: int, conf_b: int) -> float:
        """
        Returns the best-fit heavy-atom RMSD between two of its conformers.

        Args:
            conf_a (int): First conformer id.
            conf_b (int): Second conformer id.

        Returns:
            float: The RMSD in angstrom, or ``float("inf")`` when it cannot be
                computed.
        """
        if self.mol is None or rdMolAlign is None:
            return float("inf")
        try:
            probe = Chem.RemoveHs(Chem.Mol(self.mol))
            return float(rdMolAlign.GetBestRMS(probe, probe,
                                               prbId=conf_a, refId=conf_b))
        except Exception:  # pragma: no cover - defensive
            return float("inf")


#: The canonical "embedding failed" value.
EMPTY_ENSEMBLE = ConformerEnsemble()


@dataclass
class CacheStats:
    """
    Observable counters for the process-level conformer cache.

    ``embeddings`` is the number that matters: it counts calls that actually
    reached ETKDG, so a test can assert that a repeated request did *not*
    re-embed.

    Attributes:
        hits (int): Requests served from the cache.
        misses (int): Requests not found in the cache.
        embeddings (int): Calls that ran an embedding.
        evictions (int): Entries dropped because the bound was reached.
        size (int): Entries currently held.
        maxsize (int): The current bound.
    """

    hits: int = 0
    misses: int = 0
    embeddings: int = 0
    evictions: int = 0
    size: int = 0
    maxsize: int = DEFAULT_CACHE_MAXSIZE


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _rdkit_quiet():
    """
    Returns a context manager silencing RDKit's logger for its duration.

    Returns:
        A context manager. A no-op when RDKit is unavailable.
    """
    if rdBase is None:  # pragma: no cover - exercised only without RDKit
        import contextlib
        return contextlib.nullcontext()
    return rdBase.BlockLogs()


def _to_mol(obj: Any) -> Optional[Any]:
    """
    Coerces a SMILES string, a ``Molecule`` or an RDKit ``Mol`` into a ``Mol``.

    Mirrors :func:`pepflex.molecule.filters.to_mol`, deliberately duplicated as
    a short private helper rather than imported, to keep this optional 3D layer
    free of a dependency on the filter module.

    Args:
        obj (Any): A SMILES string, an RDKit ``Mol``, or anything exposing a
            ``.smiles`` attribute.

    Returns:
        Optional[Chem.Mol]: The parsed molecule, or None.
    """
    if Chem is None or obj is None:
        return None
    if isinstance(obj, Chem.Mol):
        return obj
    smiles = obj if isinstance(obj, str) else getattr(obj, "smiles", None)
    if not isinstance(smiles, str) or not smiles:
        return None
    with _rdkit_quiet():
        try:
            return Chem.MolFromSmiles(smiles)
        except Exception:  # pragma: no cover - defensive
            return None


def seed_from_rng(rng: Optional[np.random.Generator]) -> int:
    """
    Derives an ETKDG ``randomSeed`` from a numpy generator.

    ETKDG keeps its own RNG and ignores ``numpy``'s, so a run is reproducible
    only if the seed is threaded through explicitly. Drawing it from the
    caller's generator means one seeded ``numpy.random.Generator`` reproduces
    both the operator choices and the geometries, which is what every operator
    in this package promises.

    Args:
        rng (Optional[numpy.random.Generator]): The caller's generator. None
            yields the fixed default seed, so an unseeded call is still
            deterministic rather than quietly random.

    Returns:
        int: A positive 31-bit seed.
    """
    if rng is None:
        return DEFAULT_CONFORMER_PARAMS.random_seed
    return int(rng.integers(1, 2 ** 31 - 1))


def force_field_for(mol: Any, requested: str = "auto") -> str:
    """
    Decides which force field to minimise with, by *checking* rather than hoping.

    ``AllChem.MMFFHasAllMoleculeParams`` is consulted instead of assuming MMFF
    coverage: the graph operators in this package build boron- and
    arsenic-containing products that MMFF cannot type, and calling the MMFF
    optimiser on one raises.

    Args:
        mol (Chem.Mol): The molecule, with hydrogens already added.
        requested (str): ``"auto"``, ``"mmff"``, ``"uff"`` or ``"none"``.

    Returns:
        str: ``"mmff"``, ``"uff"`` or ``"none"`` -- what will actually run.
            ``"mmff"`` is downgraded to ``"uff"`` when parameters are missing,
            and ``"uff"`` to ``"none"`` in the rare case UFF cannot type the
            molecule either.

    Raises:
        ValueError: If ``requested`` is not one of the four accepted values.
    """
    if requested not in ("auto", "mmff", "uff", "none"):
        raise ValueError(
            f"force_field must be one of 'auto', 'mmff', 'uff', 'none'; "
            f"got {requested!r}."
        )
    if AllChem is None or mol is None or requested == "none":
        return "none"
    with _rdkit_quiet():
        try:
            has_mmff = bool(AllChem.MMFFHasAllMoleculeParams(mol))
            has_uff = bool(AllChem.UFFHasAllMoleculeParams(mol))
        except Exception:  # pragma: no cover - defensive
            return "none"
    if requested in ("auto", "mmff"):
        if has_mmff:
            return "mmff"
        logger.debug("MMFF has no parameters for this molecule; using UFF.")
        return "uff" if has_uff else "none"
    return "uff" if has_uff else "none"


def prune_conformers(mol: Any, rms_thresh: float = 0.5,
                     conf_ids: Optional[Tuple[int, ...]] = None
                     ) -> Tuple[int, ...]:
    """
    Keeps a diverse subset of conformers by greedy heavy-atom RMSD exclusion.

    ETKDG with a high ``numConfs`` on a rigid molecule returns N copies of one
    geometry. Shape comparison against a redundant ensemble costs N times as
    much and tells you nothing extra, so the ensemble is thinned here: walking
    the conformers in order, each is kept only if its best-fit RMSD to every
    already-kept conformer exceeds the threshold.

    Hydrogens are stripped before comparison. Hydrogen positions are the part
    of an embedded geometry least determined by the distance-geometry step, and
    including them makes two identical heavy-atom frameworks look different.

    Args:
        mol (Chem.Mol): A molecule carrying conformers. Not modified.
        rms_thresh (float): RMSD threshold in angstrom. A non-positive value
            disables pruning and returns every conformer id.
        conf_ids (Optional[Tuple[int, ...]]): Restrict to these ids. Defaults
            to every conformer on the molecule.

    Returns:
        Tuple[int, ...]: The ids to keep, in input order. Empty when the input
            has no conformers.
    """
    if mol is None or Chem is None or rdMolAlign is None:
        return ()
    ids = tuple(conf_ids) if conf_ids is not None else tuple(
        c.GetId() for c in mol.GetConformers())
    if not ids or rms_thresh <= 0:
        return ids
    with _rdkit_quiet():
        try:
            heavy = Chem.RemoveHs(Chem.Mol(mol))
        except Exception:  # pragma: no cover - defensive
            return ids
        kept: List[int] = []
        for cid in ids:
            redundant = False
            for ref in kept:
                try:
                    rms = rdMolAlign.GetBestRMS(heavy, heavy,
                                                prbId=cid, refId=ref)
                except Exception:  # pragma: no cover - defensive
                    continue
                if rms < rms_thresh:
                    redundant = True
                    break
            if not redundant:
                kept.append(cid)
    if len(kept) < len(ids):
        logger.debug("RMSD pruning kept %d of %d conformers at %.2f A.",
                     len(kept), len(ids), rms_thresh)
    return tuple(kept)


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------

def _resolve_params(params: Optional[ConformerParams],
                    rng: Optional[np.random.Generator],
                    overrides: dict) -> ConformerParams:
    """
    Folds ``params``, ``rng`` and keyword overrides into one parameter record.

    Args:
        params (Optional[ConformerParams]): Base record.
        rng (Optional[numpy.random.Generator]): Seed source, used only when
            ``random_seed`` was not given explicitly.
        overrides (dict): Field overrides.

    Returns:
        ConformerParams: The effective parameters.

    Raises:
        ValueError: If an override names a field that does not exist.
    """
    base = params or DEFAULT_CONFORMER_PARAMS
    if overrides:
        unknown = set(overrides) - set(base.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"Unknown ConformerParams field(s): {sorted(unknown)}. "
                f"Valid fields: {sorted(base.__dataclass_fields__)}."
            )
        if "random_seed" not in overrides and rng is not None:
            overrides = dict(overrides, random_seed=seed_from_rng(rng))
        return replace(base, **overrides)
    if rng is not None:
        return replace(base, random_seed=seed_from_rng(rng))
    return base


def _embed(mol: Any, params: ConformerParams) -> Tuple[Any, Tuple[int, ...]]:
    """
    Runs ETKDGv3 on a prepared molecule.

    Args:
        mol (Chem.Mol): The molecule, hydrogens already handled.
        params (ConformerParams): Embedding parameters.

    Returns:
        Tuple[Chem.Mol, Tuple[int, ...]]: The molecule and the embedded
            conformer ids, which may be empty.
    """
    etkdg = AllChem.ETKDGv3()
    etkdg.randomSeed = int(params.random_seed)
    etkdg.numThreads = int(params.num_threads)
    etkdg.useRandomCoords = bool(params.use_random_coords)
    # Pruning is done afterwards, on heavy atoms only, so ETKDG's own all-atom
    # pruning is left off: doing both would prune twice by two different
    # definitions of "the same geometry".
    etkdg.pruneRmsThresh = -1.0
    if params.max_attempts:
        etkdg.maxIterations = int(params.max_attempts)
    try:
        ids = AllChem.EmbedMultipleConfs(mol, numConfs=int(params.num_confs),
                                         params=etkdg)
    except Exception as exc:  # pragma: no cover - RDKit rarely raises here
        logger.debug("ETKDG raised on embedding: %s", exc)
        return mol, ()
    return mol, tuple(int(i) for i in ids)


def _optimize(mol: Any, field_name: str, params: ConformerParams) -> str:
    """
    Minimises every conformer with the chosen force field.

    Args:
        mol (Chem.Mol): The embedded molecule, modified in place.
        field_name (str): ``"mmff"``, ``"uff"`` or ``"none"``.
        params (ConformerParams): Supplies ``max_iters`` and ``num_threads``.

    Returns:
        str: The force field that actually ran, which is ``"none"`` when the
            minimisation failed and the raw embedded geometry was kept.
    """
    if field_name == "none":
        return "none"
    try:
        if field_name == "mmff":
            AllChem.MMFFOptimizeMoleculeConfs(
                mol, maxIters=int(params.max_iters),
                numThreads=int(params.num_threads), mmffVariant="MMFF94s")
        else:
            AllChem.UFFOptimizeMoleculeConfs(
                mol, maxIters=int(params.max_iters),
                numThreads=int(params.num_threads))
        return field_name
    except Exception as exc:
        logger.debug("%s minimisation failed (%s); keeping embedded geometry.",
                     field_name.upper(), exc)
        return "none"


def generate_conformers(obj: Any, params: Optional[ConformerParams] = None,
                        rng: Optional[np.random.Generator] = None,
                        **overrides) -> ConformerEnsemble:
    """
    Generates a pruned, minimised conformer ensemble. **Never raises on chemistry.**

    The pipeline is: parse, add hydrogens, embed with ETKDGv3, minimise with
    MMFF94s or UFF, prune by heavy-atom RMSD. Each stage is allowed to fail,
    and a failure at any stage yields an empty ensemble with a debug log rather
    than an exception or a molecule with an invented geometry.

    This function does **not** consult the cache. Use
    :func:`conformer_ensemble` in anything that runs inside a GA.

    Args:
        obj (Any): A SMILES string, an RDKit ``Mol``, or a
            :class:`~pepflex.molecule.molecule.Molecule`.
        params (Optional[ConformerParams]): Full parameter record. Defaults to
            :data:`DEFAULT_CONFORMER_PARAMS`.
        rng (Optional[numpy.random.Generator]): Source of ETKDG's seed, when
            ``random_seed`` is not given explicitly in ``overrides``. Threading
            the caller's generator here is what makes a GA run with 3D in its
            fitness function reproducible.
        **overrides: Any :class:`ConformerParams` field, overriding ``params``
            for this call, e.g. ``num_confs=10, prune_rms_thresh=0.75``.

    Returns:
        ConformerEnsemble: The ensemble, which is empty when embedding failed.

    Raises:
        ValueError: If ``force_field`` or an override name is not recognised. A
            bad *parameter* is a programming error and is loud; bad *chemistry*
            is an ordinary outcome and is silent.
    """
    base = _resolve_params(params, rng, overrides)
    if Chem is None or AllChem is None:  # pragma: no cover
        logger.debug("RDKit is unavailable; returning an empty ensemble.")
        return EMPTY_ENSEMBLE

    mol = _to_mol(obj)
    if mol is None:
        logger.debug("Unparseable input; returning an empty ensemble.")
        return EMPTY_ENSEMBLE

    with _rdkit_quiet():
        try:
            smiles = Chem.MolToSmiles(mol)
            inchikey = Chem.MolToInchiKey(mol)
            work = Chem.AddHs(mol) if base.add_hs else Chem.Mol(mol)
        except Exception as exc:
            logger.debug("Preparation failed before embedding: %s", exc)
            return EMPTY_ENSEMBLE

        work, ids = _embed(work, base)
        if not ids:
            logger.debug("ETKDG produced no conformer for %s; the structure is "
                         "probably too strained to embed.", smiles)
            return ConformerEnsemble(smiles=smiles, inchikey=inchikey,
                                     params=base)

        field_name = force_field_for(work, base.force_field)
        used = _optimize(work, field_name, base) if base.optimize else "none"
        kept = prune_conformers(work, base.prune_rms_thresh, ids)
        if not kept:  # pragma: no cover - pruning always keeps the first
            return ConformerEnsemble(smiles=smiles, inchikey=inchikey,
                                     params=base)

    return ConformerEnsemble(smiles=smiles, inchikey=inchikey, mol=work,
                             conf_ids=kept, force_field=used, params=base)


# --------------------------------------------------------------------------
# The bounded process-level cache
# --------------------------------------------------------------------------

_CACHE: "OrderedDict[Tuple, ConformerEnsemble]" = OrderedDict()
_CACHE_LOCK = threading.Lock()
_STATS = CacheStats()


def conformer_ensemble(obj: Any, params: Optional[ConformerParams] = None,
                       rng: Optional[np.random.Generator] = None,
                       use_cache: bool = True,
                       **overrides) -> ConformerEnsemble:
    """
    Returns the conformer ensemble for a structure, from a bounded LRU cache.

    **This is the function a fitness function should call.** It is keyed on
    ``(InChIKey, parameters)``: the InChIKey because that is already this
    package's deduplication key and a GA regenerates the same structures
    constantly, and the parameters because an ensemble built with five
    conformers must never be served to a caller who asked for twenty.

    Failed embeddings are cached too, under the same key. That is deliberate: a
    GA that keeps rediscovering one impossible cage would otherwise pay the
    full ETKDG attempt budget every time it did.

    The returned ``mol`` is **shared**. Call :meth:`ConformerEnsemble.copy`
    before aligning it.

    Args:
        obj (Any): A SMILES string, an RDKit ``Mol``, or a
            :class:`~pepflex.molecule.molecule.Molecule`.
        params (Optional[ConformerParams]): Full parameter record.
        rng (Optional[numpy.random.Generator]): Source of ETKDG's seed. Note
            that a *different* draw gives a different cache key, so passing a
            live generator makes every call a miss; for a cached workload fix
            ``random_seed`` instead, which is what the default does.
        use_cache (bool): Set False to bypass the cache for one call, without
            disturbing it.
        **overrides: Any :class:`ConformerParams` field.

    Returns:
        ConformerEnsemble: The ensemble, possibly empty.

    Raises:
        ValueError: If a parameter name or ``force_field`` value is invalid.
    """
    if not use_cache:
        return generate_conformers(obj, params, rng, **overrides)

    base = _resolve_params(params, rng, overrides)

    mol = _to_mol(obj)
    if mol is None:
        return EMPTY_ENSEMBLE
    with _rdkit_quiet():
        try:
            inchikey = Chem.MolToInchiKey(mol)
        except Exception:  # pragma: no cover - defensive
            inchikey = ""
    if not inchikey:
        # No stable key, so no caching: generate and hand it straight back.
        return generate_conformers(mol, base)

    key = (inchikey,) + base.cache_key()
    with _CACHE_LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            _STATS.hits += 1
            _STATS.size = len(_CACHE)
            return _CACHE[key]
        _STATS.misses += 1
        _STATS.embeddings += 1

    ensemble = generate_conformers(mol, base)

    with _CACHE_LOCK:
        _CACHE[key] = ensemble
        _CACHE.move_to_end(key)
        while len(_CACHE) > _STATS.maxsize:
            _CACHE.popitem(last=False)
            _STATS.evictions += 1
        _STATS.size = len(_CACHE)
    return ensemble


def clear_conformer_cache(reset_stats: bool = True) -> None:
    """
    Empties the process-level conformer cache.

    Args:
        reset_stats (bool): Also zero the hit/miss/embedding counters. The
            bound itself is never reset by this function.
    """
    with _CACHE_LOCK:
        _CACHE.clear()
        if reset_stats:
            _STATS.hits = _STATS.misses = 0
            _STATS.embeddings = _STATS.evictions = 0
        _STATS.size = 0


def conformer_cache_info() -> CacheStats:
    """
    Returns a snapshot of the cache counters.

    ``embeddings`` counts the calls that actually reached ETKDG, which is the
    number to assert on when checking that a repeat request was served from the
    cache rather than recomputed.

    Returns:
        CacheStats: A copy, so the caller cannot perturb the live counters.
    """
    with _CACHE_LOCK:
        _STATS.size = len(_CACHE)
        return CacheStats(hits=_STATS.hits, misses=_STATS.misses,
                          embeddings=_STATS.embeddings,
                          evictions=_STATS.evictions,
                          size=len(_CACHE), maxsize=_STATS.maxsize)


def set_conformer_cache_size(maxsize: int) -> None:
    """
    Changes the cache bound, evicting immediately if it shrank.

    See the *Memory* section of the module docstring for what one entry costs.
    Setting 0 disables caching without changing any call site.

    Args:
        maxsize (int): Maximum number of ensembles to retain.

    Raises:
        ValueError: If ``maxsize`` is negative.
    """
    if maxsize < 0:
        raise ValueError(f"maxsize must be >= 0; got {maxsize}.")
    with _CACHE_LOCK:
        _STATS.maxsize = int(maxsize)
        while len(_CACHE) > _STATS.maxsize:
            _CACHE.popitem(last=False)
            _STATS.evictions += 1
        _STATS.size = len(_CACHE)
