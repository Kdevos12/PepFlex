# -*- coding: utf-8 -*-

"""
Multi-objective ranking: non-dominated sorting, crowding distance, hypervolume.

The :class:`~pepflex.core.evaluator.Evaluator` contract ends in a ranker that
returns ``(ranked_individuals, scores)`` with **one scalar score per
individual**, and :meth:`~pepflex.core.round.RoundProcessor._execute_truncation_step`
keeps the top ``max_size`` by that scalar. Real molecular design is never
single-objective -- potency, selectivity, solubility, synthetic accessibility
and toxicity are optimised together -- and collapsing them into one weighted sum
forces an arbitrary choice of weights and hides the trade-off surface entirely.

This module is the standard answer: Pareto ranking by non-dominated sorting,
with the NSGA-II crowding distance as the within-front tie-break, offered as a
first-class *alternative* to a scalar ranker rather than a replacement for one.

Two layers, deliberately separated
----------------------------------

* **The maths** -- :func:`non_dominated_sort`, :func:`crowding_distance`,
  :func:`pareto_front`, :func:`hypervolume` -- operates on plain ``(n, m)``
  arrays of objective values plus a per-objective direction. It knows nothing
  about individuals, DataFrames or chemistry, and is testable without any of
  them.
* **The framework glue** -- :class:`ParetoRanker` -- reads the objective
  columns out of the evaluator's final frame, rebuilds the individuals, and
  emits the ``(ranked_individuals, scores)`` pair the contract asks for.

The scalar truncation consumes
------------------------------

Truncation is scalar, so a multi-objective order has to be *projected* onto one
number. :class:`ParetoRanker` emits, by default, a **Pareto fitness**::

    score = -front_index + crowding_fraction

where ``crowding_fraction`` is the individual's position within its front when
the front is sorted by ascending crowding distance, divided by the front's
size, hence in ``[0, 1)``. Because the fractional part never reaches 1, sorting
by this score descending reproduces the ranker's own order exactly: front 0
first, and within a front the least crowded (most spread-preserving) first.

**This number is a rank artefact, not a property.** It is dimensionless, it is
bounded above by ``+1`` and below by ``-(number of fronts)``, and it is only
comparable *within one generation* -- a score of ``-0.1`` in generation 5 says
"non-dominated, in a crowded region of the front", not "better than the
``-1.2`` of generation 4". Anyone plotting run progress should plot the
objectives, or the :func:`hypervolume` of front 0, never this score.

NaN
---

A NaN objective is never allowed to compare silently as ``False``, which is how
a failed oracle call quietly turns into a non-dominated individual. The
behaviour is explicit and selected by ``nan_policy``:

``"worst"`` (default)
    A row holding any NaN dominates nothing and is dominated by every fully
    finite row, so such rows land together in one front *after* every finite
    front, and are culled first. Their crowding distance is 0.0: they carry no
    reliable spread information and must not be protected as boundary points.
``"drop"``
    Rows holding any NaN get front index ``-1``, are excluded from the sort
    entirely, and are ranked last by :class:`ParetoRanker`.
``"raise"``
    A ``ValueError`` naming the offending rows.

``+/-inf`` is *not* NaN: it is an ordinary extreme value and compares normally.

References:
    Deb, K.; Pratap, A.; Agarwal, S.; Meyarivan, T. A fast and elitist
    multiobjective genetic algorithm: NSGA-II. *IEEE Trans. Evol. Comput.*
    2002, 6, 182-197. DOI: 10.1109/4235.996017

    Zitzler, E.; Thiele, L. Multiobjective evolutionary algorithms: a
    comparative case study and the strength Pareto approach. *IEEE Trans. Evol.
    Comput.* 1999, 3, 257-271. DOI: 10.1109/4235.797969

    Fonseca, C. M.; Paquete, L.; Lopez-Ibanez, M. An improved dimension-sweep
    algorithm for the hypervolume indicator. *IEEE CEC* 2006, 1157-1163.
    DOI: 10.1109/CEC.2006.1688440

    Nicolaou, C. A.; Brown, N. Multi-objective optimization methods in drug
    design. *Drug Discov. Today Technol.* 2013, 10, e427-e435.
    DOI: 10.1016/j.ddtec.2013.02.001

    van der Horst, E. et al. Multi-objective evolutionary design of adenosine
    receptor ligands. *J. Chem. Inf. Model.* 2012, 52, 1713-1721.
    DOI: 10.1021/ci2005115
"""

import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .individual import Individual

logger = logging.getLogger(__name__)

__all__ = [
    "MAXIMIZE",
    "MINIMIZE",
    "NAN_POLICIES",
    "SCORE_MODES",
    "Objective",
    "normalize_directions",
    "dominates",
    "non_dominated_sort",
    "crowding_distance",
    "pareto_front",
    "pareto_front_indices",
    "hypervolume",
    "HYPERVOLUME_MAX_DIM",
    "ParetoRanker",
]

#: Canonical spelling of the "larger is better" direction.
MAXIMIZE = "max"

#: Canonical spelling of the "smaller is better" direction.
MINIMIZE = "min"

#: Accepted spellings for each direction, including the numeric signs.
_DIRECTION_ALIASES: Dict[Any, str] = {
    "max": MAXIMIZE, "maximize": MAXIMIZE, "maximise": MAXIMIZE,
    "+": MAXIMIZE, 1: MAXIMIZE, 1.0: MAXIMIZE, True: MAXIMIZE,
    "min": MINIMIZE, "minimize": MINIMIZE, "minimise": MINIMIZE,
    "-": MINIMIZE, -1: MINIMIZE, -1.0: MINIMIZE,
}

#: The accepted ``nan_policy`` values.
NAN_POLICIES = ("worst", "drop", "raise")

#: The accepted :class:`ParetoRanker` ``score_mode`` values.
SCORE_MODES = ("fitness", "front", "rank")

#: The largest number of objectives :func:`hypervolume` handles. The exact
#: dimension-sweep implemented here covers 1, 2 and 3 objectives, which is what
#: a molecular design paper reports; a correct general-dimension algorithm
#: (HSO, WFG, or Monte-Carlo estimation) is deliberately out of scope rather
#: than shipped subtly wrong.
HYPERVOLUME_MAX_DIM = 3


@dataclass(frozen=True)
class Objective:
    """
    One objective: a DataFrame column plus the direction it is optimised in.

    Attributes:
        column (str): The column of the evaluator's final frame holding the
            objective's values.
        direction (str): ``"max"`` or ``"min"``, after normalisation.
        label (Optional[str]): A human-readable name used in logs. Defaults to
            the column name.
    """

    column: str
    direction: str = MAXIMIZE
    label: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "direction", normalize_directions(self.direction, 1)[0])
        if self.label is None:
            object.__setattr__(self, "label", self.column)

    @property
    def sign(self) -> float:
        """
        Returns the multiplier turning this objective into a maximisation.

        Returns:
            float: ``+1.0`` for a maximised objective, ``-1.0`` for a minimised
                one.
        """
        return 1.0 if self.direction == MAXIMIZE else -1.0

    def __str__(self) -> str:
        return f"{self.direction}({self.label})"


def normalize_directions(directions: Union[str, int, Sequence[Any]],
                         n_objectives: int) -> List[str]:
    """
    Normalises a direction specification into one canonical string per objective.

    A single value is broadcast over every objective, which is the common case
    of "minimise all of these".

    Args:
        directions (Union[str, int, Sequence[Any]]): Either one direction, or
            one per objective. Accepted spellings per direction: ``"max"``,
            ``"maximize"``, ``"maximise"``, ``"+"``, ``1``; ``"min"``,
            ``"minimize"``, ``"minimise"``, ``"-"``, ``-1``.
        n_objectives (int): The number of objectives to produce directions for.

    Returns:
        List[str]: ``n_objectives`` entries, each ``"max"`` or ``"min"``.

    Raises:
        ValueError: If a direction is unrecognised, or if a sequence of
            directions has the wrong length.
    """
    if not isinstance(directions, (list, tuple, set, np.ndarray, pd.Series)):
        items: List[Any] = [directions] * max(n_objectives, 0)
    else:
        items = list(directions)
        if len(items) != n_objectives:
            raise ValueError(
                f"Got {len(items)} directions for {n_objectives} objectives; "
                "pass one direction per objective, or a single direction to "
                "apply to all of them."
            )

    normalized: List[str] = []
    for item in items:
        key = item.strip().lower() if isinstance(item, str) else item
        try:
            normalized.append(_DIRECTION_ALIASES[key])
        except (KeyError, TypeError):
            raise ValueError(
                f"Unrecognised objective direction {item!r}; use "
                f"{MAXIMIZE!r} or {MINIMIZE!r}."
            ) from None
    return normalized


def _as_matrix(objectives: Any, n_objectives: Optional[int] = None) -> np.ndarray:
    """
    Coerces an objective table into a float ``(n, m)`` array.

    A 1-D input is read as ``n`` rows of a single objective, which is what
    ``non_dominated_sort(values, "max")`` means to the caller.

    Args:
        objectives (Any): Anything array-like, including a DataFrame, a list of
            rows, or a flat list of single-objective values.
        n_objectives (Optional[int]): Expected column count, used to shape an
            empty input. Defaults to 1 column for an empty input.

    Returns:
        numpy.ndarray: A C-contiguous ``(n, m)`` float array.

    Raises:
        ValueError: If the input has more than two dimensions.
    """
    if isinstance(objectives, pd.DataFrame):
        array = objectives.to_numpy(dtype=float)
    else:
        array = np.asarray(objectives, dtype=float)

    if array.size == 0:
        width = n_objectives if n_objectives is not None else (
            array.shape[1] if array.ndim == 2 else 1)
        return np.empty((0, max(int(width), 1)), dtype=float)

    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2:
        raise ValueError(
            f"Objective values must form a 2-D (n, m) table; got shape {array.shape}."
        )
    return np.ascontiguousarray(array, dtype=float)


def _to_maximization(objectives: Any,
                     directions: Union[str, int, Sequence[Any]]) -> np.ndarray:
    """
    Returns the objective table rewritten so that every column is maximised.

    Args:
        objectives (Any): The ``(n, m)`` objective table.
        directions (Union[str, int, Sequence[Any]]): One direction, or one per
            objective.

    Returns:
        numpy.ndarray: The table with every minimised column negated.
    """
    values = _as_matrix(objectives)
    signs = np.array(
        [1.0 if d == MAXIMIZE else -1.0
         for d in normalize_directions(directions, values.shape[1])],
        dtype=float,
    )
    return values * signs


def _nan_mask(values: np.ndarray, nan_policy: str) -> np.ndarray:
    """
    Returns the mask of rows holding at least one NaN, validating the policy.

    Args:
        values (numpy.ndarray): The ``(n, m)`` objective table.
        nan_policy (str): One of :data:`NAN_POLICIES`.

    Returns:
        numpy.ndarray: A boolean mask of length ``n``.

    Raises:
        ValueError: If ``nan_policy`` is unknown, or is ``"raise"`` and the
            table holds a NaN.
    """
    if nan_policy not in NAN_POLICIES:
        raise ValueError(
            f"Unknown nan_policy {nan_policy!r}; expected one of {NAN_POLICIES}."
        )
    mask = np.isnan(values).any(axis=1) if values.size else np.zeros(len(values), dtype=bool)
    if nan_policy == "raise" and mask.any():
        raise ValueError(
            f"Objective table holds NaN in rows {np.flatnonzero(mask).tolist()}; "
            "pass nan_policy='worst' to rank them last or 'drop' to exclude them."
        )
    return mask


def dominates(a: Sequence[float], b: Sequence[float],
              directions: Union[str, int, Sequence[Any]] = MAXIMIZE) -> bool:
    """
    Tests whether objective vector ``a`` Pareto-dominates ``b``.

    Domination is the textbook definition: ``a`` is at least as good as ``b`` in
    every objective and strictly better in at least one.

    A NaN in either vector makes the answer False in both directions, so a NaN
    vector dominates nothing and is dominated by nothing *by this predicate*;
    :func:`non_dominated_sort` is where the asymmetric "NaN is worst" policy is
    applied, because only a full table can place such rows after the finite
    fronts.

    Args:
        a (Sequence[float]): The candidate dominator.
        b (Sequence[float]): The candidate dominated vector.
        directions (Union[str, int, Sequence[Any]]): One direction, or one per
            objective. Defaults to maximising everything.

    Returns:
        bool: True if ``a`` dominates ``b``.
    """
    pair = _to_maximization(np.vstack([np.asarray(a, dtype=float),
                                       np.asarray(b, dtype=float)]), directions)
    first, second = pair[0], pair[1]
    if np.isnan(first).any() or np.isnan(second).any():
        return False
    return bool(np.all(first >= second) and np.any(first > second))


def non_dominated_sort(objectives: Any,
                       directions: Union[str, int, Sequence[Any]] = MAXIMIZE,
                       nan_policy: str = "worst") -> np.ndarray:
    """
    Assigns every row its Pareto front index, front 0 being non-dominated.

    This is the NSGA-II fast non-dominated sort: the domination relation is
    evaluated once as an ``(n, n)`` boolean matrix, then fronts are peeled off
    by repeatedly taking the rows whose remaining domination count is zero. With
    a single objective it degenerates, correctly, to plain sorting: front ``k``
    is the ``k``-th distinct value, and equal values share a front.

    Args:
        objectives (Any): An ``(n, m)`` table of objective values; a flat
            sequence is read as a single objective.
        directions (Union[str, int, Sequence[Any]]): One direction, or one per
            objective. Mixing the two is the normal case -- maximise potency,
            minimise logP -- so a per-objective sequence is first-class.
        nan_policy (str): How rows holding a NaN are treated: ``"worst"``
            (default) puts them in one front after every finite front,
            ``"drop"`` marks them ``-1``, ``"raise"`` refuses. See the module
            docstring.

    Returns:
        numpy.ndarray: An integer array of length ``n``. Front 0 is the
            non-dominated set; ``-1`` marks a row dropped by
            ``nan_policy="drop"``.

    Raises:
        ValueError: If a direction or the policy is unrecognised, or if the
            policy is ``"raise"`` and a NaN is present.
    """
    values = _to_maximization(objectives, directions)
    n_rows = values.shape[0]
    fronts = np.full(n_rows, -1, dtype=int)
    if n_rows == 0:
        return fronts

    nan_rows = _nan_mask(values, nan_policy)
    finite_idx = np.flatnonzero(~nan_rows)

    if finite_idx.size:
        finite = values[finite_idx]
        # ge[i, j] : row i is at least as good as row j in every objective.
        # gt[i, j] : row i is strictly better in at least one objective.
        ge = np.all(finite[:, None, :] >= finite[None, :, :], axis=2)
        gt = np.any(finite[:, None, :] > finite[None, :, :], axis=2)
        dominated_by = ge & gt  # dominated_by[i, j] : i dominates j

        domination_count = dominated_by.sum(axis=0)
        assigned = np.zeros(finite_idx.size, dtype=bool)
        current_front = 0
        remaining = finite_idx.size

        while remaining:
            members = np.flatnonzero((domination_count == 0) & ~assigned)
            if members.size == 0:  # pragma: no cover - impossible for a strict order
                logger.error("Non-dominated sort stalled with %d rows unassigned; "
                             "assigning them to front %d.", remaining, current_front)
                members = np.flatnonzero(~assigned)
            fronts[finite_idx[members]] = current_front
            assigned[members] = True
            remaining -= members.size
            if remaining:
                domination_count = domination_count - dominated_by[members].sum(axis=0)
                domination_count[members] = 1  # keep assigned rows out of the next sweep
            current_front += 1
    else:
        current_front = 0

    if nan_rows.any() and nan_policy == "worst":
        fronts[nan_rows] = current_front
        logger.debug("Non-dominated sort placed %d NaN-bearing rows in last front %d.",
                     int(nan_rows.sum()), current_front)

    return fronts


def crowding_distance(objectives: Any,
                      front_indices: Optional[Any] = None) -> np.ndarray:
    """
    Computes the NSGA-II crowding distance, per front.

    The crowding distance is the density estimator that breaks ties *within* a
    front and is what preserves spread along the trade-off surface: for each
    objective the front is sorted, each interior member is credited the gap
    between its two neighbours divided by that objective's range *within the
    front*, and the two boundary members are credited ``+inf`` so that the
    extremes of the surface are never culled.

    Because of that per-objective normalisation the distance is invariant to any
    positive affine rescaling of an objective (``x -> a*x + b``, ``a > 0``) --
    changing a column from kcal/mol to kJ/mol does not reorder a front. It is
    *not* invariant to a non-linear monotone transform, which genuinely changes
    the spacing the estimator measures; that is the definition, not an
    oversight.

    The distance does not depend on the optimisation directions -- negating a
    column reverses the sort but leaves every neighbour gap unchanged -- so no
    ``directions`` argument is taken.

    Args:
        objectives (Any): An ``(n, m)`` table of objective values; a flat
            sequence is read as a single objective.
        front_indices (Optional[Any]): The front index of each row, as returned
            by :func:`non_dominated_sort`. Defaults to None, which treats every
            row as belonging to one front. Rows marked ``-1`` (dropped) get a
            distance of 0.0.

    Returns:
        numpy.ndarray: A float array of length ``n``. Boundary members of a
            front hold ``inf``; rows holding a NaN objective, and dropped rows,
            hold 0.0.

    Raises:
        ValueError: If ``front_indices`` has a different length than the table.
    """
    values = _as_matrix(objectives)
    n_rows, n_objectives = values.shape
    distances = np.zeros(n_rows, dtype=float)
    if n_rows == 0:
        return distances

    if front_indices is None:
        groups = np.zeros(n_rows, dtype=int)
    else:
        groups = np.asarray(front_indices, dtype=int).reshape(-1)
        if groups.size != n_rows:
            raise ValueError(
                f"Got {groups.size} front indices for {n_rows} rows of objectives."
            )

    nan_rows = np.isnan(values).any(axis=1)

    for front in np.unique(groups):
        if front < 0:
            continue
        members = np.flatnonzero((groups == front) & ~nan_rows)
        if members.size == 0:
            continue
        if members.size <= 2:
            # Every member of a front of one or two is a boundary point.
            distances[members] = np.inf
            continue

        front_values = values[members]
        for objective in range(n_objectives):
            column = front_values[:, objective]
            order = np.argsort(column, kind="stable")
            sorted_column = column[order]
            spread = sorted_column[-1] - sorted_column[0]
            distances[members[order[0]]] = np.inf
            distances[members[order[-1]]] = np.inf
            if not np.isfinite(spread) or spread <= 0.0:
                # A degenerate objective (all-identical, or infinite range)
                # separates nothing: it contributes no distance at all.
                continue
            gaps = (sorted_column[2:] - sorted_column[:-2]) / spread
            interior = members[order[1:-1]]
            finite = np.isfinite(distances[interior])
            distances[interior[finite]] += gaps[finite]

    return distances


def pareto_front_indices(objectives: Any,
                         directions: Union[str, int, Sequence[Any]] = MAXIMIZE,
                         nan_policy: str = "worst") -> np.ndarray:
    """
    Returns the row indices of the non-dominated set.

    Args:
        objectives (Any): An ``(n, m)`` table of objective values.
        directions (Union[str, int, Sequence[Any]]): One direction, or one per
            objective.
        nan_policy (str): As in :func:`non_dominated_sort`.

    Returns:
        numpy.ndarray: The indices of the rows in front 0, in input order.
    """
    fronts = non_dominated_sort(objectives, directions, nan_policy=nan_policy)
    return np.flatnonzero(fronts == 0)


def pareto_front(objectives: Any,
                 directions: Union[str, int, Sequence[Any]] = MAXIMIZE,
                 nan_policy: str = "worst") -> np.ndarray:
    """
    Returns the non-dominated subset of the objective table.

    Convenience wrapper over :func:`non_dominated_sort`; use
    :func:`pareto_front_indices` when the *rows* rather than the values are
    wanted.

    Args:
        objectives (Any): An ``(n, m)`` table of objective values.
        directions (Union[str, int, Sequence[Any]]): One direction, or one per
            objective.
        nan_policy (str): As in :func:`non_dominated_sort`.

    Returns:
        numpy.ndarray: A ``(k, m)`` array holding the rows of front 0, in input
            order.
    """
    values = _as_matrix(objectives)
    return values[pareto_front_indices(values, directions, nan_policy=nan_policy)]


# --------------------------------------------------------------------------
# Hypervolume
# --------------------------------------------------------------------------

def _hypervolume_2d(points: np.ndarray, reference: np.ndarray) -> float:
    """
    Exact 2-D hypervolume of a maximisation front above a reference point.

    Args:
        points (numpy.ndarray): A ``(k, 2)`` array, already converted to
            maximisation and already filtered to points dominating the
            reference.
        reference (numpy.ndarray): The 2-element lower corner.

    Returns:
        float: The area of the union of the boxes ``[reference, point]``.
    """
    if points.shape[0] == 0:
        return 0.0
    order = np.lexsort((-points[:, 1], -points[:, 0]))
    ordered = points[order]
    volume = 0.0
    best_y = reference[1]
    for x, y in ordered:
        if y > best_y:
            volume += (x - reference[0]) * (y - best_y)
            best_y = y
    return float(volume)


def _hypervolume_3d(points: np.ndarray, reference: np.ndarray) -> float:
    """
    Exact 3-D hypervolume by dimension sweep over the third objective.

    The sweep slices the volume along ``z``: between two consecutive distinct
    ``z`` values, the cross-section is the 2-D hypervolume of every point whose
    ``z`` is at or above the upper bound of the slab, so the volume is a sum of
    prisms. This is Fonseca et al.'s dimension-sweep specialised to three
    objectives, and it is exact rather than an estimate.

    Args:
        points (numpy.ndarray): A ``(k, 3)`` array, already converted to
            maximisation and filtered to points dominating the reference.
        reference (numpy.ndarray): The 3-element lower corner.

    Returns:
        float: The volume of the union of the boxes ``[reference, point]``.
    """
    if points.shape[0] == 0:
        return 0.0
    order = np.argsort(-points[:, 2], kind="stable")
    ordered = points[order]
    volume = 0.0
    index = 0
    n_points = ordered.shape[0]
    while index < n_points:
        z_level = ordered[index, 2]
        while index < n_points and ordered[index, 2] == z_level:
            index += 1
        lower_z = ordered[index, 2] if index < n_points else reference[2]
        slab = z_level - lower_z
        if slab > 0.0:
            area = _hypervolume_2d(ordered[:index, :2], reference[:2])
            volume += area * slab
    return float(volume)


def hypervolume(points: Any,
                reference: Any,
                directions: Union[str, int, Sequence[Any]] = MAXIMIZE,
                nan_policy: str = "worst") -> float:
    """
    Hypervolume indicator of a point set with respect to a reference point.

    The hypervolume is the measure of the region dominated by the set and
    bounded by the reference point. It is the standard scalar summary of
    multi-objective run quality precisely because it is strictly monotone in
    Pareto dominance: a set cannot gain hypervolume without genuinely improving
    its front, so a non-decreasing hypervolume across generations is a rigorous
    statement about progress in a way that "the best score went up" is not.

    **Dimension-limited by design.** The implementation is an exact
    dimension-sweep for 1, 2 and 3 objectives
    (:data:`HYPERVOLUME_MAX_DIM`). Four or more objectives raise
    ``NotImplementedError``: a correct general-dimension algorithm (HSO, WFG) is
    a substantial piece of work, and shipping a plausible-looking approximation
    under the name of an exact indicator would quietly corrupt every number a
    user reports.

    Only points that dominate the reference in *every* objective contribute;
    a point equal to the reference in one objective spans zero width there and
    adds nothing, which is why a reference point should be chosen slightly worse
    than the worst value of interest (the "nadir plus a margin" convention).

    Args:
        points (Any): A ``(k, m)`` array of objective vectors, typically
            ``pareto_front(...)``. A flat sequence is read as a single
            objective.
        reference (Any): The ``m``-element reference point, in the same
            objective order and the same raw (un-negated) units as ``points``.
        directions (Union[str, int, Sequence[Any]]): One direction, or one per
            objective.
        nan_policy (str): ``"worst"`` and ``"drop"`` both exclude NaN-bearing
            points from the measure, since a NaN coordinate has no extent;
            ``"raise"`` refuses.

    Returns:
        float: The dominated hypervolume, ``0.0`` if no point dominates the
            reference.

    Raises:
        ValueError: On a dimension mismatch between points and reference, or an
            unrecognised direction or policy.
        NotImplementedError: If more than :data:`HYPERVOLUME_MAX_DIM`
            objectives are given.
    """
    values = _as_matrix(points)
    n_objectives = values.shape[1]

    ref = np.asarray(reference, dtype=float).reshape(-1)
    if ref.size != n_objectives:
        raise ValueError(
            f"Reference point has {ref.size} coordinates for {n_objectives} objectives."
        )
    if n_objectives > HYPERVOLUME_MAX_DIM:
        raise NotImplementedError(
            f"hypervolume is implemented exactly for up to {HYPERVOLUME_MAX_DIM} "
            f"objectives; got {n_objectives}. Use a dedicated indicator package "
            "(or report the per-objective fronts) for higher dimensions rather "
            "than trusting an approximation here."
        )
    if np.isnan(ref).any():
        raise ValueError("Reference point must not contain NaN.")

    signs = np.array(
        [1.0 if d == MAXIMIZE else -1.0
         for d in normalize_directions(directions, n_objectives)],
        dtype=float,
    )
    maximized = values * signs
    ref_max = ref * signs

    _nan_mask(maximized, nan_policy)
    maximized = maximized[~np.isnan(maximized).any(axis=1)]
    if maximized.shape[0] == 0:
        return 0.0

    dominating = maximized[np.all(maximized > ref_max, axis=1)]
    if dominating.shape[0] == 0:
        return 0.0

    if n_objectives == 1:
        return float(np.max(dominating[:, 0]) - ref_max[0])
    if n_objectives == 2:
        return _hypervolume_2d(dominating, ref_max)
    return _hypervolume_3d(dominating, ref_max)


# --------------------------------------------------------------------------
# Framework glue
# --------------------------------------------------------------------------

ObjectiveSpec = Union[Objective, str, Tuple[str, Any], Sequence[Any]]


def _coerce_objectives(objectives: Iterable[ObjectiveSpec]) -> List[Objective]:
    """
    Normalises a loose objective specification into :class:`Objective` instances.

    Accepted per entry: an :class:`Objective`, a ``(column, direction)`` pair, a
    ``(column, direction, label)`` triple, or a ``"column:direction"`` string
    (``"qed:max"``). A bare column name defaults to maximisation, which is
    stated loudly in the log because a silent default direction is a good way
    to optimise the wrong way round.

    Args:
        objectives (Iterable[ObjectiveSpec]): The specification.

    Returns:
        List[Objective]: The normalised objectives.

    Raises:
        ValueError: If the specification is empty or an entry is unreadable.
    """
    coerced: List[Objective] = []
    for spec in objectives:
        if isinstance(spec, Objective):
            coerced.append(spec)
        elif isinstance(spec, str):
            if ":" in spec:
                column, _, direction = spec.partition(":")
                coerced.append(Objective(column.strip(), direction))
            else:
                logger.warning("Objective %r given without a direction; assuming %r.",
                               spec, MAXIMIZE)
                coerced.append(Objective(spec, MAXIMIZE))
        elif isinstance(spec, Sequence) and 2 <= len(spec) <= 3:
            column, direction = spec[0], spec[1]
            label = spec[2] if len(spec) == 3 else None
            coerced.append(Objective(str(column), direction, label))
        else:
            raise ValueError(
                f"Unreadable objective specification {spec!r}; use an Objective, "
                "a (column, direction) pair, or a 'column:direction' string."
            )
    if not coerced:
        raise ValueError("ParetoRanker needs at least one objective.")
    return coerced


class ParetoRanker:
    """
    An :class:`~pepflex.core.evaluator.Evaluator` ranker that sorts by Pareto front.

    Drop-in replacement for a scalar ranker: it is called with the evaluator's
    final DataFrame and returns ``(ranked_individuals, scores)``. The order is
    by front ascending, then by crowding distance descending within a front, so
    front 0's extremes come first and the most crowded member of the worst front
    comes last.

    Chemistry-agnostic: it is handed an ``individual_factory`` -- typically
    ``Molecule.from_dict`` or ``Peptide.from_dict`` -- and never imports a
    chemistry module. The ready-made molecular objective set lives in
    :mod:`pepflex.molecule.objectives`, where RDKit belongs.

    The scalar it emits
    -------------------

    ``score_mode`` selects the projection of the multi-objective order onto the
    one number truncation consumes:

    ``"fitness"`` (default)
        ``-front_index + crowding_fraction``, the fraction being the rank of the
        individual within its front by ascending crowding distance, divided by
        the front size, hence in ``[0, 1)``. Sorting by it descending
        reproduces this ranker's order exactly, so truncation keeps precisely
        the individuals this ranker would have kept.
    ``"front"``
        ``-front_index``, nothing more. Honest about carrying no within-front
        information: truncation then breaks ties by Python's stable sort, which
        is the ranker's order, but any user code grouping by score sees only the
        fronts.
    ``"rank"``
        ``-position`` in the final order, ``0`` for the best. Useful when a
        caller wants a dense, strictly decreasing integer scale.

    In every mode the number is a **rank artefact, not a property**, and is
    comparable only within a single generation; see the module docstring.

    Attributes:
        objectives (List[Objective]): The objectives, in column order.
        n_to_keep (Optional[int]): How many individuals to return, or None for
            all of them.
        score_mode (str): The projection described above.
        nan_policy (str): How NaN objective values are treated.
        last_frame (Optional[pandas.DataFrame]): The annotated frame produced by
            the most recent call, kept for inspection and plotting.
    """

    #: Column holding the Pareto front index in the annotated frame.
    FRONT_COLUMN = "pareto_front"

    #: Column holding the crowding distance in the annotated frame.
    CROWDING_COLUMN = "pareto_crowding"

    #: Column holding the emitted scalar in the annotated frame.
    SCORE_COLUMN = "pareto_fitness"

    def __init__(self,
                 objectives: Iterable[ObjectiveSpec],
                 individual_factory: Callable[[Dict[str, Any]], Individual],
                 n_to_keep: Optional[int] = None,
                 score_mode: str = "fitness",
                 nan_policy: str = "worst",
                 missing_column_policy: str = "raise") -> None:
        """
        Configures the ranker.

        Args:
            objectives (Iterable[ObjectiveSpec]): The objective columns and
                their directions. Each entry may be an :class:`Objective`, a
                ``(column, direction)`` pair, a ``(column, direction, label)``
                triple, or a ``"column:direction"`` string.
            individual_factory (Callable[[Dict[str, Any]], Individual]): Builds
                an individual from one serialized row, normally the
                ``from_dict`` classmethod of the individual class in play.
            n_to_keep (Optional[int]): Truncates the returned list to this many
                individuals. Defaults to None, which returns every row: the
                ranker orders, the round's truncation step culls.
            score_mode (str): One of :data:`SCORE_MODES`. Defaults to
                ``"fitness"``.
            nan_policy (str): One of :data:`NAN_POLICIES`. Defaults to
                ``"worst"``.
            missing_column_policy (str): What to do when an objective column is
                absent from the frame: ``"raise"`` (default) or ``"nan"``,
                which fills the column with NaN and lets ``nan_policy`` decide.

        Raises:
            ValueError: On an empty objective list, an unknown ``score_mode``,
                ``nan_policy`` or ``missing_column_policy``, or an
                unrecognised direction.
            TypeError: If ``individual_factory`` is not callable.
        """
        if not callable(individual_factory):
            raise TypeError("individual_factory must be a callable taking one row dict.")
        if score_mode not in SCORE_MODES:
            raise ValueError(
                f"Unknown score_mode {score_mode!r}; expected one of {SCORE_MODES}."
            )
        if nan_policy not in NAN_POLICIES:
            raise ValueError(
                f"Unknown nan_policy {nan_policy!r}; expected one of {NAN_POLICIES}."
            )
        if missing_column_policy not in ("raise", "nan"):
            raise ValueError(
                f"Unknown missing_column_policy {missing_column_policy!r}; "
                "expected 'raise' or 'nan'."
            )

        self.objectives = _coerce_objectives(objectives)
        self.individual_factory = individual_factory
        self.n_to_keep = n_to_keep
        self.score_mode = score_mode
        self.nan_policy = nan_policy
        self.missing_column_policy = missing_column_policy
        self.last_frame: Optional[pd.DataFrame] = None

    # --- Introspection -------------------------------------------------------

    @property
    def columns(self) -> List[str]:
        """
        Returns the objective column names, in order.

        Returns:
            List[str]: The columns this ranker reads from the frame.
        """
        return [objective.column for objective in self.objectives]

    @property
    def directions(self) -> List[str]:
        """
        Returns the objective directions, in column order.

        Returns:
            List[str]: ``"max"`` or ``"min"`` per objective.
        """
        return [objective.direction for objective in self.objectives]

    def __repr__(self) -> str:
        return (f"ParetoRanker({', '.join(str(o) for o in self.objectives)}, "
                f"score_mode={self.score_mode!r})")

    # --- The maths, applied to a frame ---------------------------------------

    def objective_matrix(self, df: pd.DataFrame) -> np.ndarray:
        """
        Extracts the objective values from a frame as an ``(n, m)`` array.

        Args:
            df (pandas.DataFrame): The evaluator's final frame.

        Returns:
            numpy.ndarray: The objective values, in the configured column order.
                A non-numeric entry becomes NaN and is then handled by
                ``nan_policy``.

        Raises:
            KeyError: If a column is missing and ``missing_column_policy`` is
                ``"raise"``.
        """
        columns: List[np.ndarray] = []
        for objective in self.objectives:
            if objective.column not in df.columns:
                if self.missing_column_policy == "raise":
                    raise KeyError(
                        f"ParetoRanker objective column '{objective.column}' is not in "
                        f"the frame; it has {list(df.columns)}. Add the pipeline step "
                        "that computes it, or pass missing_column_policy='nan'."
                    )
                logger.warning("ParetoRanker: objective column '%s' missing; "
                               "filling it with NaN.", objective.column)
                columns.append(np.full(len(df), np.nan))
            else:
                columns.append(pd.to_numeric(df[objective.column],
                                             errors="coerce").to_numpy(dtype=float))
        return np.column_stack(columns) if columns else np.empty((len(df), 0))

    def rank_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Returns the frame sorted by Pareto rank, with the ranking columns added.

        This is the ranker's whole decision made inspectable: the returned frame
        carries :attr:`FRONT_COLUMN`, :attr:`CROWDING_COLUMN` and
        :attr:`SCORE_COLUMN` alongside the original data, in final ranked order,
        with the index reset. It is the right thing to plot a trade-off surface
        from, and the right thing to assert on in a test.

        Args:
            df (pandas.DataFrame): The evaluator's final frame.

        Returns:
            pandas.DataFrame: A new frame; the input is never modified.
        """
        if df is None or len(df) == 0:
            empty = (df.copy() if df is not None else pd.DataFrame())
            for column in (self.FRONT_COLUMN, self.CROWDING_COLUMN, self.SCORE_COLUMN):
                empty[column] = pd.Series(dtype=float)
            return empty

        values = self.objective_matrix(df)
        fronts = non_dominated_sort(values, self.directions, nan_policy=self.nan_policy)
        crowding = crowding_distance(values, fronts)

        # Dropped rows (nan_policy='drop') rank behind every sorted row.
        sorted_rows = fronts >= 0
        last_front = int(fronts[sorted_rows].max()) if sorted_rows.any() else -1
        effective_front = np.where(sorted_rows, fronts, last_front + 1).astype(float)

        order = np.lexsort((-crowding, effective_front))
        scores = self._project_to_scalar(effective_front, crowding, order)

        annotated = df.copy()
        annotated[self.FRONT_COLUMN] = fronts
        annotated[self.CROWDING_COLUMN] = crowding
        annotated[self.SCORE_COLUMN] = scores
        return annotated.iloc[order].reset_index(drop=True)

    def _project_to_scalar(self, effective_front: np.ndarray, crowding: np.ndarray,
                           order: np.ndarray) -> np.ndarray:
        """
        Projects the multi-objective order onto the scalar truncation consumes.

        Args:
            effective_front (numpy.ndarray): Front index per row, dropped rows
                already pushed behind the last real front.
            crowding (numpy.ndarray): Crowding distance per row.
            order (numpy.ndarray): The final ranked order, as row indices.

        Returns:
            numpy.ndarray: One score per row, in *input* row order.
        """
        n_rows = effective_front.size
        scores = np.empty(n_rows, dtype=float)

        if self.score_mode == "front":
            return -effective_front

        if self.score_mode == "rank":
            scores[order] = -np.arange(n_rows, dtype=float)
            return scores

        # "fitness": -front + (position within front by ascending crowding) / front size.
        # ``order`` is already front-ascending then crowding-descending, so the
        # members of one front are a contiguous run of it.
        scores[:] = -effective_front
        for front in np.unique(effective_front):
            members = [int(row) for row in order if effective_front[row] == front]
            size = len(members)
            for position, row in enumerate(members):
                scores[row] = -float(front) + (size - 1 - position) / float(size)
        return scores

    # --- The ranker contract --------------------------------------------------

    def __call__(self, df: pd.DataFrame) -> Tuple[List[Individual], Optional[List[float]]]:
        """
        Ranks a frame and rebuilds the individuals, as the ranker contract wants.

        Args:
            df (pandas.DataFrame): The evaluator's final frame.

        Returns:
            Tuple[List[Individual], Optional[List[float]]]: The individuals in
                Pareto order, best first, and the aligned scalar scores. An
                empty frame yields ``([], [])``, never ``None``, so that
                truncation sees an aligned pair rather than falling back to its
                random cull.
        """
        ranked_frame = self.rank_frame(df)
        self.last_frame = ranked_frame
        if len(ranked_frame) == 0:
            return [], []

        individuals: List[Individual] = []
        scores: List[float] = []
        for _, row in ranked_frame.iterrows():
            data = row.to_dict()
            score = float(data.pop(self.SCORE_COLUMN))
            try:
                individuals.append(self.individual_factory(data))
            except Exception as exc:
                logger.error("ParetoRanker: could not rebuild an individual from a "
                             "ranked row (%s); dropping it.", exc)
                continue
            scores.append(score)

        if self.n_to_keep is not None:
            individuals = individuals[:self.n_to_keep]
            scores = scores[:self.n_to_keep]

        logger.info("ParetoRanker: %d individuals ranked over %d objectives (%s); "
                    "front 0 holds %d.",
                    len(individuals), len(self.objectives),
                    ", ".join(str(o) for o in self.objectives),
                    int((ranked_frame[self.FRONT_COLUMN] == 0).sum()))
        return individuals, scores
