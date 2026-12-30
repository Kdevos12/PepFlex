# -*- coding: utf-8 -*-

"""
Ready-made molecular objectives for Pareto ranking.

:mod:`pepflex.core.pareto` deliberately knows nothing about chemistry: it ranks
an ``(n, m)`` table of numbers. This module is the other half -- it turns a
population of :class:`~pepflex.molecule.molecule.Molecule` objects into that
table, so that a user can ask for "maximise QED, minimise SA score, minimise
molecular weight" without wiring column names by hand::

    from pepflex.core import Evaluator
    from pepflex.molecule import molecular_pareto_evaluation

    steps, ranker = molecular_pareto_evaluation(
        maximize=["qed"], minimize=["sa_score", "molecular_weight"])
    evaluator = Evaluator(evaluation_pipeline=steps, ranker_function=ranker)

**Why this file and not** ``core/pareto.py``: every descriptor here needs RDKit,
and :mod:`pepflex.core` is chemistry-agnostic by contract -- it must import with
no RDKit at all. A QED helper in ``core`` would make the whole core package
depend on a chemistry toolkit for the benefit of one convenience function.
The split is the same one the filters module already makes: the maths and the
pipeline machinery in ``core``, the descriptors in ``molecule``.

**Descriptors are reused, not recomputed.**
:func:`~pepflex.molecule.filters.compute_properties` already computes the eight
property descriptors the property filter is defined on, in a single RDKit parse,
and :func:`~pepflex.molecule.filters.sa_score` already wraps the Ertl-
Schuffenhauer scorer. This module calls those, adds only QED, which the filters
module does not compute, and memoises per SMILES string within one step call --
a genetic algorithm regenerates the same structures constantly, so the cache is
most of the cost.

References:
    Bickerton, G. R.; Paolini, G. V.; Besnard, J.; Muresan, S.; Hopkins, A. L.
    Quantifying the chemical beauty of drugs. *Nat. Chem.* 2012, 4, 90-98.
    DOI: 10.1038/nchem.1243

    Ertl, P.; Schuffenhauer, A. Estimation of synthetic accessibility score of
    drug-like molecules based on molecular complexity and fragment
    contributions. *J. Cheminform.* 2009, 1, 8. DOI: 10.1186/1758-2946-1-8

    Nicolaou, C. A.; Brown, N. Multi-objective optimization methods in drug
    design. *Drug Discov. Today Technol.* 2013, 10, e427-e435.
    DOI: 10.1016/j.ddtec.2013.02.001

    Deb, K.; Pratap, A.; Agarwal, S.; Meyarivan, T. A fast and elitist
    multiobjective genetic algorithm: NSGA-II. *IEEE Trans. Evol. Comput.*
    2002, 6, 182-197. DOI: 10.1109/4235.996017
"""

import logging
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..core.pareto import MAXIMIZE, MINIMIZE, Objective, ParetoRanker
from .filters import compute_properties, sa_score
from .molecule import Molecule

try:
    from rdkit import Chem
    from rdkit.Chem import QED
except ImportError:  # pragma: no cover - exercised only without RDKit
    Chem = None
    QED = None

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_SMILES_COLUMN",
    "PROPERTY_DESCRIPTORS",
    "DESCRIPTOR_NAMES",
    "PREFERRED_DIRECTIONS",
    "DEFAULT_MOLECULAR_OBJECTIVES",
    "qed_score",
    "compute_objective_values",
    "descriptor_step",
    "molecular_objectives",
    "molecular_pareto_ranker",
    "molecular_pareto_evaluation",
]

#: The column ``Molecule._state_dict`` writes its SMILES string to.
DEFAULT_SMILES_COLUMN = "smiles"

#: Descriptor names served by :func:`~pepflex.molecule.filters.compute_properties`
#: in a single RDKit parse.
PROPERTY_DESCRIPTORS: Tuple[str, ...] = (
    "molecular_weight",
    "clogp",
    "hbd",
    "hba",
    "tpsa",
    "rotatable_bonds",
    "num_heavy_atoms",
    "num_fragments",
)

#: Every descriptor this module can produce as an objective column.
DESCRIPTOR_NAMES: Tuple[str, ...] = PROPERTY_DESCRIPTORS + ("sa_score", "qed")

#: The direction each descriptor is *usually* optimised in, used only when the
#: caller names a descriptor without saying which way it goes. These are
#: conventions of medicinal chemistry, not laws: minimising molecular weight
#: suits a lead-optimisation run and is wrong for a fragment-growing one, which
#: is exactly why :func:`molecular_pareto_ranker` takes explicit ``maximize``
#: and ``minimize`` lists and logs a warning whenever it falls back to this map.
PREFERRED_DIRECTIONS: Dict[str, str] = {
    "qed": MAXIMIZE,
    "sa_score": MINIMIZE,
    "molecular_weight": MINIMIZE,
    "clogp": MINIMIZE,
    "hbd": MINIMIZE,
    "hba": MINIMIZE,
    "tpsa": MINIMIZE,
    "rotatable_bonds": MINIMIZE,
    "num_heavy_atoms": MINIMIZE,
    "num_fragments": MINIMIZE,
}

#: The default three-objective molecular set: drug-likeness up, synthetic
#: difficulty down, size down. It is the set the multi-objective molecular
#: design literature reaches for first, and the one
#: :func:`molecular_pareto_evaluation` uses when asked for nothing specific.
DEFAULT_MOLECULAR_OBJECTIVES: Tuple[Tuple[str, str], ...] = (
    ("qed", MAXIMIZE),
    ("sa_score", MINIMIZE),
    ("molecular_weight", MINIMIZE),
)


def qed_score(obj: Any) -> Optional[float]:
    """
    Computes the quantitative estimate of drug-likeness (QED).

    QED is the geometric mean of eight desirability functions fitted to
    marketed oral drugs, and runs from 0 (nothing drug-like about it) to 1. It
    is the one descriptor in :data:`DESCRIPTOR_NAMES` that
    :mod:`~pepflex.molecule.filters` does not already compute, which is why it
    is defined here rather than reused.

    Args:
        obj (Any): A SMILES string, a
            :class:`~pepflex.molecule.molecule.Molecule`, or an RDKit ``Mol``.

    Returns:
        Optional[float]: The QED value, or None if the structure is
            unparseable or RDKit is unavailable.

    References:
        Bickerton, G. R. et al. *Nat. Chem.* 2012, 4, 90-98.
    """
    if QED is None:
        logger.debug("QED requested but RDKit is unavailable.")
        return None
    from .filters import to_mol  # local import: filters owns the coercion

    mol = to_mol(obj)
    if mol is None:
        return None
    try:
        return float(QED.qed(mol))
    except Exception as exc:
        logger.debug("QED computation failed: %s", exc)
        return None


def compute_objective_values(obj: Any,
                             names: Sequence[str] = DESCRIPTOR_NAMES) -> Dict[str, float]:
    """
    Computes the requested descriptors for one structure.

    The eight property descriptors come from
    :func:`~pepflex.molecule.filters.compute_properties` in a single parse and
    are only computed when at least one of them is asked for; ``sa_score`` and
    ``qed`` are computed only when named.

    Args:
        obj (Any): A SMILES string, ``Molecule`` or RDKit ``Mol``.
        names (Sequence[str]): The descriptor names to compute. Defaults to all
            of :data:`DESCRIPTOR_NAMES`.

    Returns:
        Dict[str, float]: One entry per requested name. A descriptor that
            cannot be computed -- an unparseable structure, or an RDKit build
            without the SA-score contrib module -- is ``nan`` rather than
            missing, so that the objective table stays rectangular and
            ``ParetoRanker``'s ``nan_policy`` is what decides its fate.

    Raises:
        ValueError: If a name is not in :data:`DESCRIPTOR_NAMES`.
    """
    unknown = [name for name in names if name not in DESCRIPTOR_NAMES]
    if unknown:
        raise ValueError(
            f"Unknown molecular descriptor(s) {unknown}; available: "
            f"{list(DESCRIPTOR_NAMES)}."
        )

    values: Dict[str, float] = {}
    wanted_properties = [name for name in names if name in PROPERTY_DESCRIPTORS]
    if wanted_properties:
        properties = compute_properties(obj)
        for name in wanted_properties:
            values[name] = float(properties.get(name, np.nan)) if properties else np.nan
    if "sa_score" in names:
        score = sa_score(obj)
        values["sa_score"] = float(score) if score is not None else np.nan
    if "qed" in names:
        score = qed_score(obj)
        values["qed"] = float(score) if score is not None else np.nan
    return values


def descriptor_step(names: Sequence[str] = DESCRIPTOR_NAMES,
                    smiles_column: str = DEFAULT_SMILES_COLUMN,
                    step_name: str = "molecular_descriptors",
                    overwrite: bool = False
                    ) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """
    Builds an ``Evaluator`` pipeline step adding the requested descriptor columns.

    The step is a plain ``DataFrame -> DataFrame`` callable, like every
    ``make_dataframe_step`` product in :mod:`~pepflex.molecule.filters`, and
    carries ``__name__ == step_name`` so the evaluator labels its logs and
    intermediate files with it.

    Values are memoised per SMILES string for the duration of one call: a
    population holding the same structure twice is parsed once.

    Args:
        names (Sequence[str]): Descriptor columns to add, from
            :data:`DESCRIPTOR_NAMES`.
        smiles_column (str): The column holding the SMILES string. Defaults to
            ``"smiles"``.
        step_name (str): The name the step reports itself under.
        overwrite (bool): Whether to recompute a column that is already
            present. Defaults to False, which leaves an existing column alone --
            so a user-supplied oracle column of the same name wins over the
            descriptor.

    Returns:
        Callable[[pandas.DataFrame], pandas.DataFrame]: The pipeline step. It
            returns a new frame and never mutates its input.

    Raises:
        ValueError: If a descriptor name is unknown.
    """
    requested = list(names)
    unknown = [name for name in requested if name not in DESCRIPTOR_NAMES]
    if unknown:
        raise ValueError(
            f"Unknown molecular descriptor(s) {unknown}; available: "
            f"{list(DESCRIPTOR_NAMES)}."
        )

    def step(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or len(df) == 0:
            return df
        if smiles_column not in df.columns:
            raise KeyError(
                f"Descriptor step '{step_name}' needs column '{smiles_column}'; "
                f"frame has {list(df.columns)}."
            )

        to_compute = [name for name in requested
                      if overwrite or name not in df.columns]
        if not to_compute:
            logger.debug("Descriptor step '%s': every requested column is already "
                         "present; nothing to do.", step_name)
            return df

        cache: Dict[str, Dict[str, float]] = {}
        rows: List[Dict[str, float]] = []
        for smiles in df[smiles_column]:
            key = smiles if isinstance(smiles, str) else repr(smiles)
            if key not in cache:
                cache[key] = compute_objective_values(smiles, to_compute)
            rows.append(cache[key])

        result = df.copy()
        for name in to_compute:
            result[name] = [row.get(name, np.nan) for row in rows]

        failures = int(result[to_compute].isna().any(axis=1).sum())
        if failures:
            logger.info("Descriptor step '%s': %d/%d rows have at least one "
                        "uncomputable descriptor (left as NaN).",
                        step_name, failures, len(result))
        else:
            logger.debug("Descriptor step '%s': computed %s for %d rows (%d unique).",
                         step_name, to_compute, len(result), len(cache))
        return result

    step.__name__ = step_name
    step.__qualname__ = step_name
    step.__doc__ = (
        f"Evaluator step '{step_name}': adds {list(requested)} computed from "
        f"column '{smiles_column}'."
    )
    return step


def molecular_objectives(maximize: Iterable[str] = (),
                         minimize: Iterable[str] = (),
                         names: Optional[Iterable[str]] = None) -> List[Objective]:
    """
    Builds the :class:`~pepflex.core.pareto.Objective` list for a molecular run.

    Args:
        maximize (Iterable[str]): Descriptor names to maximise.
        minimize (Iterable[str]): Descriptor names to minimise.
        names (Optional[Iterable[str]]): Descriptor names whose direction is
            taken from :data:`PREFERRED_DIRECTIONS`, for the caller who wants
            the convention rather than a decision. A warning naming the assumed
            direction is logged for each. Defaults to None.

    Returns:
        List[Objective]: The objectives, maximised ones first, then minimised,
            then the convention-directed ones, each in the order given.

    Raises:
        ValueError: If no objective is requested, if a name is unknown, or if
            the same descriptor is asked for in both directions.
    """
    maximize = list(maximize)
    minimize = list(minimize)
    conventional = list(names) if names is not None else []

    unknown = [name for name in maximize + minimize + conventional
               if name not in DESCRIPTOR_NAMES]
    if unknown:
        raise ValueError(
            f"Unknown molecular descriptor(s) {unknown}; available: "
            f"{list(DESCRIPTOR_NAMES)}."
        )
    clash = sorted(set(maximize) & set(minimize))
    if clash:
        raise ValueError(
            f"Descriptor(s) {clash} asked for in both directions at once."
        )

    objectives = [Objective(name, MAXIMIZE) for name in maximize]
    objectives += [Objective(name, MINIMIZE) for name in minimize]
    for name in conventional:
        if name in maximize or name in minimize:
            continue
        direction = PREFERRED_DIRECTIONS[name]
        logger.warning("Objective '%s' given without a direction; assuming '%s' "
                       "by convention. Pass it in maximize= or minimize= to be "
                       "explicit.", name, direction)
        objectives.append(Objective(name, direction))

    if not objectives:
        raise ValueError(
            "No objectives requested; pass maximize=, minimize= or names=, or "
            "use DEFAULT_MOLECULAR_OBJECTIVES."
        )
    return objectives


def molecular_pareto_ranker(maximize: Iterable[str] = (),
                            minimize: Iterable[str] = (),
                            names: Optional[Iterable[str]] = None,
                            n_to_keep: Optional[int] = None,
                            score_mode: str = "fitness",
                            nan_policy: str = "worst",
                            individual_factory: Optional[Callable] = None
                            ) -> ParetoRanker:
    """
    Builds a :class:`~pepflex.core.pareto.ParetoRanker` over molecular descriptors.

    The ranker reads the descriptor *columns*; it does not compute them. Pair it
    with :func:`descriptor_step`, or use
    :func:`molecular_pareto_evaluation`, which wires both at once.

    Args:
        maximize (Iterable[str]): Descriptor names to maximise.
        minimize (Iterable[str]): Descriptor names to minimise.
        names (Optional[Iterable[str]]): Descriptors taking their direction from
            :data:`PREFERRED_DIRECTIONS`.
        n_to_keep (Optional[int]): Truncate the ranked list to this many. None
            returns every individual and leaves culling to the round's
            truncation step.
        score_mode (str): The scalar projection, as documented on
            :class:`~pepflex.core.pareto.ParetoRanker`.
        nan_policy (str): How rows with an uncomputable descriptor are treated.
            Defaults to ``"worst"``: a molecule whose QED could not be computed
            ranks behind every molecule whose could, rather than being dropped
            silently or treated as non-dominated.
        individual_factory (Optional[Callable]): Builds an individual from one
            serialized row. Defaults to ``Molecule.from_dict``.

    Returns:
        ParetoRanker: The configured ranker, callable as an ``Evaluator``
            ``ranker_function``.
    """
    objectives = molecular_objectives(maximize=maximize, minimize=minimize, names=names)
    return ParetoRanker(
        objectives=objectives,
        individual_factory=individual_factory or Molecule.from_dict,
        n_to_keep=n_to_keep,
        score_mode=score_mode,
        nan_policy=nan_policy,
    )


def molecular_pareto_evaluation(maximize: Iterable[str] = (),
                                minimize: Iterable[str] = (),
                                names: Optional[Iterable[str]] = None,
                                extra_steps: Sequence[Callable] = (),
                                smiles_column: str = DEFAULT_SMILES_COLUMN,
                                n_to_keep: Optional[int] = None,
                                score_mode: str = "fitness",
                                nan_policy: str = "worst",
                                individual_factory: Optional[Callable] = None
                                ) -> Tuple[List[Callable], ParetoRanker]:
    """
    Builds the evaluation steps and the Pareto ranker for a molecular run.

    This is the one-call convenience: hand the two return values straight to an
    :class:`~pepflex.core.evaluator.Evaluator`. With no objectives named,
    :data:`DEFAULT_MOLECULAR_OBJECTIVES` is used.

    Args:
        maximize (Iterable[str]): Descriptor names to maximise.
        minimize (Iterable[str]): Descriptor names to minimise.
        names (Optional[Iterable[str]]): Descriptors taking their direction from
            :data:`PREFERRED_DIRECTIONS`.
        extra_steps (Sequence[Callable]): Steps to run *before* the descriptor
            step -- filters from :mod:`~pepflex.molecule.filters`, an oracle
            call, anything. They see the frame first, so a validity filter here
            spares the descriptor step the unparseable rows.
        smiles_column (str): The column holding the SMILES string.
        n_to_keep (Optional[int]): Truncate the ranked list to this many.
        score_mode (str): The scalar projection, as documented on
            :class:`~pepflex.core.pareto.ParetoRanker`.
        nan_policy (str): How rows with an uncomputable descriptor are treated.
        individual_factory (Optional[Callable]): Builds an individual from one
            serialized row. Defaults to ``Molecule.from_dict``.

    Returns:
        Tuple[List[Callable], ParetoRanker]: The ``evaluation_pipeline`` and the
            ``ranker_function`` of an :class:`~pepflex.core.evaluator.Evaluator`.
    """
    if not list(maximize) and not list(minimize) and names is None:
        maximize = [name for name, direction in DEFAULT_MOLECULAR_OBJECTIVES
                    if direction == MAXIMIZE]
        minimize = [name for name, direction in DEFAULT_MOLECULAR_OBJECTIVES
                    if direction == MINIMIZE]
        logger.info("molecular_pareto_evaluation: no objectives named; using the "
                    "default set %s.", list(DEFAULT_MOLECULAR_OBJECTIVES))

    ranker = molecular_pareto_ranker(
        maximize=maximize, minimize=minimize, names=names, n_to_keep=n_to_keep,
        score_mode=score_mode, nan_policy=nan_policy,
        individual_factory=individual_factory,
    )
    steps = list(extra_steps) + [
        descriptor_step(names=ranker.columns, smiles_column=smiles_column)
    ]
    return steps, ranker
