# -*- coding: utf-8 -*-

"""
Tests for :mod:`pepflex.core.pareto`.

The maths is checked against fronts worked out by hand and stated in each test,
not against whatever the implementation happens to produce: 2-D and 3-D sets,
mixed maximise/minimise directions, the single-objective case which must reduce
exactly to plain sorting, duplicates, the infinite boundary distances, the
normalisation invariance of the crowding distance, and every degenerate input.

The glue is checked where it actually runs: a :class:`ParetoRanker` inside a
real :class:`~pepflex.core.evaluator.Evaluator` over real ``Molecule`` objects
with real RDKit descriptors, a multi-round
:class:`~pepflex.core.round.RoundProcessor` run whose front 0 hypervolume must
not decrease, and a population on which a scalar weighted sum and the Pareto
ranker demonstrably disagree.
"""

import numpy as np
import pandas as pd
import pytest

from pepflex.core import Evaluator, PoolManager, RoundProcessor
from pepflex.core.pareto import (HYPERVOLUME_MAX_DIM, MAXIMIZE, MINIMIZE, Objective,
                                 ParetoRanker, crowding_distance, dominates, hypervolume,
                                 non_dominated_sort, normalize_directions, pareto_front,
                                 pareto_front_indices)
from pepflex.molecule import GraphMutator, Molecule, graph_mutate
from pepflex.molecule.objectives import descriptor_step, molecular_pareto_evaluation

SEED = 20261226

#: Drug-like starting structures: ethanol, phenol, aspirin, caffeine,
#: cyclohexane, paracetamol, ibuprofen and palmitic acid. Chosen to spread
#: widely over QED, SA score and molecular weight so that the fronts are not
#: degenerate.
MOLECULE_SEEDS = [
    "CCO",
    "Oc1ccccc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "C1CCCCC1",
    "CC(=O)Nc1ccc(O)cc1",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "CCCCCCCCCCCCCCCC(=O)O",
]


# --------------------------------------------------------------------------
# Direction handling
# --------------------------------------------------------------------------

def test_directions_broadcast_and_alias():
    """One direction is broadcast; every documented alias normalises."""
    assert normalize_directions("min", 3) == [MINIMIZE] * 3
    assert normalize_directions(["max", "minimise", -1, "+"], 4) == [
        MAXIMIZE, MINIMIZE, MINIMIZE, MAXIMIZE]


def test_directions_reject_nonsense_and_wrong_length():
    """An unknown direction, or the wrong count, must raise rather than guess."""
    with pytest.raises(ValueError, match="Unrecognised objective direction"):
        normalize_directions("bigger", 1)
    with pytest.raises(ValueError, match="2 directions for 3 objectives"):
        normalize_directions(["max", "min"], 3)


def test_dominates_is_the_textbook_relation():
    """Dominance needs 'no worse everywhere, better somewhere', both ways round."""
    assert dominates([2.0, 2.0], [1.0, 1.0])
    assert dominates([2.0, 1.0], [1.0, 1.0])
    assert not dominates([1.0, 1.0], [1.0, 1.0])      # equal: no strict improvement
    assert not dominates([2.0, 0.0], [1.0, 1.0])      # a genuine trade-off
    assert dominates([1.0, 1.0], [2.0, 2.0], MINIMIZE)
    assert not dominates([np.nan, 5.0], [1.0, 1.0])   # NaN dominates nothing


# --------------------------------------------------------------------------
# Non-dominated sorting: hand-computed fronts
# --------------------------------------------------------------------------

def test_two_dimensional_fronts_computed_by_hand():
    """
    A 2-D maximisation set whose fronts are worked out by hand.

    Points (both objectives maximised)::

        A (1, 5)   B (2, 4)   C (3, 3)   D (4, 1)
        E (2, 2)   F (0, 0)

    A, B, C and D are mutually non-dominated -- each is better than the next in
    objective 0 and worse in objective 1 -- so they are front 0. E (2, 2) is
    dominated by B (2, 4) and by C (3, 3) but by nothing else once A-D are
    removed, so E is front 1. F (0, 0) is dominated by everything, and once
    front 1 is removed nothing is left to dominate it, so F is front 2.
    """
    points = np.array([[1., 5.], [2., 4.], [3., 3.], [4., 1.], [2., 2.], [0., 0.]])
    assert non_dominated_sort(points, MAXIMIZE).tolist() == [0, 0, 0, 0, 1, 2]


def test_two_dimensional_fronts_under_minimisation_are_the_mirror():
    """
    The same set minimised has the mirrored fronts.

    Minimising both objectives, F (0, 0) now dominates everything and is alone
    in front 0. Removing it, E (2, 2) is dominated only by A (1, 5)? no --
    A is worse in objective 0's minimisation sense only at 1 < 2, and better
    nowhere else, so A does not dominate E; E is dominated by nothing left,
    and A (1, 5) and D (4, 1) are likewise non-dominated, giving front 1 =
    {A (1,5), D (4,1), E (2,2)}. B (2, 4) is dominated by A? A is (1,5): better
    in objective 0, worse in objective 1 -- no. B is dominated by E (2, 2):
    equal in objective 0, strictly better in objective 1 -- yes, so B is behind
    E. C (3, 3) is likewise dominated by E (2, 2) in both. So front 2 =
    {B (2,4), C (3,3)}.
    """
    points = np.array([[1., 5.], [2., 4.], [3., 3.], [4., 1.], [2., 2.], [0., 0.]])
    assert non_dominated_sort(points, MINIMIZE).tolist() == [1, 2, 2, 1, 1, 0]


def test_three_dimensional_fronts_computed_by_hand():
    """
    A 3-D maximisation set whose fronts are worked out by hand.

    Points (all three objectives maximised)::

        P0 (3, 1, 1)   P1 (1, 3, 1)   P2 (1, 1, 3)
        P3 (1, 1, 1)   P4 (2, 2, 2)   P5 (0, 0, 0)

    P0, P1 and P2 are the three mutually non-dominated axis extremes. P4
    (2, 2, 2) is worse than P0 in objective 0 and better in the other two, so it
    is non-dominated too: front 0 = {P0, P1, P2, P4}. P3 (1, 1, 1) is dominated
    by P4 in all three, so it is front 1. P5 (0, 0, 0) is dominated by P3, so it
    only clears once front 1 is gone: front 2.
    """
    points = np.array([[3., 1., 1.], [1., 3., 1.], [1., 1., 3.],
                       [1., 1., 1.], [2., 2., 2.], [0., 0., 0.]])
    assert non_dominated_sort(points, MAXIMIZE).tolist() == [0, 0, 0, 1, 0, 2]


def test_mixed_directions_are_the_normal_case():
    """
    Maximise objective 0, minimise objective 1, fronts computed by hand.

    Points (``potency``, ``logP``)::

        M0 (1, 1)   M1 (2, 2)   M2 (3, 0.5)

    M2 is the best in both senses -- highest objective 0, lowest objective 1 --
    so it alone is front 0. With M2 removed, M0 (1, 1) has the lower logP and
    M1 (2, 2) the higher potency, a genuine trade-off, so both are front 1.
    Under a single shared direction the answer differs, which is the point: if
    objective 1 were maximised too, M1 (2, 2) and M2 (3, 0.5) would be a
    trade-off and share front 0, while M0 (1, 1), dominated by M1 in both, would
    be front 1 -- a different partition of the same numbers.
    """
    points = np.array([[1., 1.], [2., 2.], [3., 0.5]])
    assert non_dominated_sort(points, [MAXIMIZE, MINIMIZE]).tolist() == [1, 1, 0]
    assert non_dominated_sort(points, MAXIMIZE).tolist() == [1, 0, 0]


def test_single_objective_reduces_exactly_to_sorting():
    """
    With one objective the front index is the rank among distinct values.

    ``[3, 1, 2, 2, 5]`` maximised: 5 is front 0, 3 is front 1, the two 2s share
    front 2, and 1 is front 3 -- which is exactly ``rank of the value in the
    descending order of distinct values``.
    """
    values = [3.0, 1.0, 2.0, 2.0, 5.0]
    fronts = non_dominated_sort(values, MAXIMIZE)
    distinct = sorted(set(values), reverse=True)
    expected = [distinct.index(value) for value in values]
    assert fronts.tolist() == expected == [1, 3, 2, 2, 0]
    # ... and minimising is the same statement with the order reversed.
    distinct_asc = sorted(set(values))
    assert non_dominated_sort(values, MINIMIZE).tolist() == [
        distinct_asc.index(value) for value in values]


def test_duplicate_rows_land_on_the_same_front():
    """Identical objective vectors cannot dominate each other, so they tie."""
    points = np.array([[2., 2.], [2., 2.], [2., 2.], [1., 1.]])
    assert non_dominated_sort(points, MAXIMIZE).tolist() == [0, 0, 0, 1]


def test_pareto_front_helpers_agree_with_the_sort():
    """The convenience wrappers must return exactly front 0, in input order."""
    points = np.array([[1., 5.], [2., 4.], [2., 2.], [0., 0.]])
    assert pareto_front_indices(points, MAXIMIZE).tolist() == [0, 1]
    assert pareto_front(points, MAXIMIZE).tolist() == [[1., 5.], [2., 4.]]


# --------------------------------------------------------------------------
# Crowding distance
# --------------------------------------------------------------------------

def test_crowding_distance_boundary_points_are_infinite_and_interior_is_hand_computed():
    """
    A four-point front whose crowding distances are computed by hand.

    Front (both maximised)::

        A (0, 4)   B (1, 3)   C (2, 2)   D (4, 0)

    Objective 0 spans 4 and objective 1 spans 4. A and D are the extremes in
    both objectives, so both get ``inf``. For B: the objective-0 gap between its
    neighbours A and C is ``2 - 0 = 2``, normalised ``2/4 = 0.5``; the
    objective-1 gap between C and A is ``4 - 2 = 2``, normalised ``0.5``; total
    ``1.0``. For C: objective-0 gap ``4 - 1 = 3`` over 4 is ``0.75``, objective-1
    gap ``3 - 0 = 3`` over 4 is ``0.75``; total ``1.5``.
    """
    front = np.array([[0., 4.], [1., 3.], [2., 2.], [4., 0.]])
    distances = crowding_distance(front, [0, 0, 0, 0])
    assert np.isinf(distances[0]) and np.isinf(distances[3])
    assert distances[1] == pytest.approx(1.0)
    assert distances[2] == pytest.approx(1.5)


def test_crowding_distance_is_computed_within_each_front_separately():
    """A member of a two-point front is a boundary point of *that* front."""
    points = np.array([[0., 4.], [1., 3.], [2., 2.], [4., 0.],   # front 0
                       [0., 1.], [1., 0.]])                       # front 1
    fronts = np.array([0, 0, 0, 0, 1, 1])
    distances = crowding_distance(points, fronts)
    assert np.isinf(distances[4]) and np.isinf(distances[5])
    assert np.isfinite(distances[1]) and np.isfinite(distances[2])


def test_crowding_distance_is_invariant_to_affine_rescaling():
    """
    Rescaling an objective must not change the distances -- it is normalised.

    This is the property most often got wrong: a crowding distance computed on
    un-normalised objectives is dominated by whichever objective happens to have
    the largest numeric range. Only a *positive affine* rescaling
    (``x -> a*x + b``, ``a > 0``) is invariant; a non-linear monotone transform
    genuinely changes the spacing the estimator measures, which is the
    definition rather than a defect.
    """
    front = np.array([[0., 4.], [1., 3.], [2., 2.], [4., 0.], [3., 1.]])
    fronts = np.zeros(len(front), dtype=int)
    baseline = crowding_distance(front, fronts)

    rescaled = front.copy()
    rescaled[:, 0] = rescaled[:, 0] * 1000.0 - 273.15   # kelvin-style affine map
    rescaled[:, 1] = rescaled[:, 1] * 0.001 + 7.0
    assert crowding_distance(rescaled, fronts) == pytest.approx(baseline)

    # Reversing an objective's sign reverses the sort but not the gaps either.
    flipped = front.copy()
    flipped[:, 1] = -flipped[:, 1]
    assert crowding_distance(flipped, fronts) == pytest.approx(baseline)


def test_crowding_distance_of_an_all_identical_front_is_infinite_nowhere_finite():
    """A degenerate objective separates nothing and contributes no distance."""
    front = np.full((5, 2), 3.0)
    distances = crowding_distance(front, np.zeros(5, dtype=int))
    # The two stable-sort extremes are still flagged as boundary points; the
    # interior members get no contribution at all, rather than a division by
    # zero.
    assert np.isinf(distances).sum() == 2
    assert np.all(distances[np.isfinite(distances)] == 0.0)


def test_crowding_distance_rejects_a_mismatched_front_vector():
    """A front vector of the wrong length is a programming error, not a guess."""
    with pytest.raises(ValueError, match="2 front indices for 3 rows"):
        crowding_distance(np.zeros((3, 2)), [0, 0])


# --------------------------------------------------------------------------
# Degenerate inputs
# --------------------------------------------------------------------------

def test_empty_input_yields_empty_output():
    """Zero rows must not raise anywhere."""
    empty = np.empty((0, 3))
    assert non_dominated_sort(empty, MAXIMIZE).tolist() == []
    assert crowding_distance(empty).tolist() == []
    assert pareto_front(empty, MAXIMIZE).shape[0] == 0
    assert hypervolume(empty, [0., 0., 0.], MAXIMIZE) == 0.0


def test_single_row_is_front_zero_and_a_boundary_point():
    """One row is trivially non-dominated and trivially extreme."""
    assert non_dominated_sort([[1., 2.]], MAXIMIZE).tolist() == [0]
    assert np.isinf(crowding_distance([[1., 2.]], [0])).all()


def test_all_identical_rows_share_front_zero():
    """A population that has converged is one single front."""
    points = np.full((4, 3), 1.5)
    assert non_dominated_sort(points, MAXIMIZE).tolist() == [0, 0, 0, 0]


def test_nan_rows_are_ranked_last_by_default():
    """
    NaN must not compare silently as False.

    With ``nan_policy='worst'`` a NaN-bearing row dominates nothing and is
    dominated by every finite row, so it lands in a front *after* every finite
    front. Here (2, 2) is front 0 and (1, 1) front 1, so the NaN row is front 2,
    and its crowding distance is 0.0 rather than the protective ``inf``.
    """
    points = np.array([[1., 1.], [np.nan, 5.], [2., 2.]])
    fronts = non_dominated_sort(points, MAXIMIZE)
    assert fronts.tolist() == [1, 2, 0]
    assert crowding_distance(points, fronts)[1] == 0.0


def test_nan_rows_can_be_dropped_or_refused():
    """The other two policies are explicit, never silent."""
    points = np.array([[1., 1.], [np.nan, 5.], [2., 2.]])
    assert non_dominated_sort(points, MAXIMIZE, nan_policy="drop").tolist() == [1, -1, 0]
    with pytest.raises(ValueError, match="holds NaN in rows"):
        non_dominated_sort(points, MAXIMIZE, nan_policy="raise")
    with pytest.raises(ValueError, match="Unknown nan_policy"):
        non_dominated_sort(points, MAXIMIZE, nan_policy="ignore")


def test_all_nan_table_is_one_front():
    """With nothing finite to compare against, the NaN rows tie at front 0."""
    points = np.full((3, 2), np.nan)
    assert non_dominated_sort(points, MAXIMIZE).tolist() == [0, 0, 0]


def test_infinity_is_an_ordinary_extreme_value():
    """``inf`` is not NaN: it dominates normally."""
    points = np.array([[np.inf, 1.], [5., 1.]])
    assert non_dominated_sort(points, MAXIMIZE).tolist() == [0, 1]


# --------------------------------------------------------------------------
# Hypervolume
# --------------------------------------------------------------------------

def test_hypervolume_one_dimensional_is_a_length():
    """With one objective the indicator is just the distance to the best point."""
    assert hypervolume([1., 5., 3.], [0.], MAXIMIZE) == pytest.approx(5.0)
    assert hypervolume([1., 5., 3.], [10.], MINIMIZE) == pytest.approx(9.0)


def test_hypervolume_two_dimensional_hand_computed():
    """
    Hand-computed 2-D hypervolume of a three-point front.

    Points (1, 5), (2, 4), (3, 3), reference (0, 0), both maximised. Sweeping
    from the largest objective 0 down: (3, 3) contributes the box 3 x 3 = 9;
    (2, 4) adds the strip 2 wide and (4 - 3) = 1 tall = 2; (1, 5) adds 1 x
    (5 - 4) = 1. Total 12.
    """
    assert hypervolume([[1., 5.], [2., 4.], [3., 3.]], [0., 0.],
                       MAXIMIZE) == pytest.approx(12.0)


def test_hypervolume_two_dimensional_with_mixed_directions():
    """
    The same geometry with one objective minimised.

    Maximising objective 0 and minimising objective 1 against the reference
    (0, 8): the points (1, 3), (2, 4), (3, 5) become (1, 5), (2, 4), (3, 3)
    once the minimised objective is negated against the reference, which is the
    previous test's set: 12 again.
    """
    assert hypervolume([[1., 3.], [2., 4.], [3., 5.]], [0., 8.],
                       [MAXIMIZE, MINIMIZE]) == pytest.approx(12.0)


def test_hypervolume_three_dimensional_hand_computed():
    """
    Hand-computed 3-D hypervolume of two overlapping boxes.

    Points (1, 1, 2) and (2, 2, 1) against the reference (0, 0, 0), all
    maximised, span the boxes 1x1x2 (volume 2) and 2x2x1 (volume 4). Their
    intersection is 1x1x1 = 1, so by inclusion-exclusion the union is
    2 + 4 - 1 = 5.
    """
    assert hypervolume([[1., 1., 2.], [2., 2., 1.]], [0., 0., 0.],
                       MAXIMIZE) == pytest.approx(5.0)
    # A single unit box is its own volume, and a dominated duplicate adds none.
    assert hypervolume([[1., 1., 1.], [1., 1., 1.], [0.5, 0.5, 0.5]],
                       [0., 0., 0.], MAXIMIZE) == pytest.approx(1.0)


def test_hypervolume_is_monotone_in_dominance():
    """Replacing a point by one that dominates it cannot shrink the indicator."""
    worse = hypervolume([[1., 1.], [2., 0.5]], [0., 0.], MAXIMIZE)
    better = hypervolume([[1., 2.], [2., 0.5]], [0., 0.], MAXIMIZE)
    assert better > worse


def test_hypervolume_ignores_points_that_do_not_beat_the_reference():
    """A point at or behind the reference spans no width and contributes nothing."""
    assert hypervolume([[0., 5.], [-1., 9.]], [0., 0.], MAXIMIZE) == 0.0
    assert hypervolume([[np.nan, 5.], [2., 2.]], [0., 0.],
                       MAXIMIZE) == pytest.approx(4.0)


def test_hypervolume_refuses_four_objectives_rather_than_approximating():
    """Above three objectives the honest answer is a refusal."""
    assert HYPERVOLUME_MAX_DIM == 3
    with pytest.raises(NotImplementedError, match="up to 3"):
        hypervolume(np.ones((2, 4)), np.zeros(4), MAXIMIZE)
    with pytest.raises(ValueError, match="coordinates for 2 objectives"):
        hypervolume(np.ones((2, 2)), np.zeros(3), MAXIMIZE)


# --------------------------------------------------------------------------
# ParetoRanker: configuration and the scalar it emits
# --------------------------------------------------------------------------

def _frame(**columns) -> pd.DataFrame:
    """
    Builds a minimal evaluator-style frame of molecules.

    Args:
        **columns: Objective columns, each a sequence of the same length.

    Returns:
        pandas.DataFrame: The frame, with a ``smiles`` column of ethanol
            repeats so that ``Molecule.from_dict`` can rebuild every row.
    """
    length = len(next(iter(columns.values())))
    data = {"smiles": ["CCO"] * length}
    data.update(columns)
    return pd.DataFrame(data)


def test_ranker_configuration_is_validated():
    """Bad configuration must fail at construction, not mid-run."""
    with pytest.raises(ValueError, match="at least one objective"):
        ParetoRanker([], Molecule.from_dict)
    with pytest.raises(ValueError, match="Unknown score_mode"):
        ParetoRanker(["qed:max"], Molecule.from_dict, score_mode="weighted")
    with pytest.raises(TypeError, match="individual_factory"):
        ParetoRanker(["qed:max"], "not callable")
    ranker = ParetoRanker(["qed:max", ("sa_score", "min"), Objective("tpsa", -1)],
                          Molecule.from_dict)
    assert ranker.columns == ["qed", "sa_score", "tpsa"]
    assert ranker.directions == [MAXIMIZE, MINIMIZE, MINIMIZE]


def test_ranker_raises_on_a_missing_objective_column():
    """A typo in a column name must be loud, not a silent all-NaN ranking."""
    ranker = ParetoRanker(["qde:max"], Molecule.from_dict)
    with pytest.raises(KeyError, match="qde"):
        ranker(_frame(qed=[0.5, 0.6]))


def test_ranker_can_be_told_to_tolerate_a_missing_column():
    """With missing_column_policy='nan' the NaN policy takes over."""
    ranker = ParetoRanker(["qed:max", "docking:max"], Molecule.from_dict,
                          missing_column_policy="nan")
    individuals, scores = ranker(_frame(qed=[0.5, 0.6]))
    assert len(individuals) == 2 and len(scores) == 2
    assert set(ranker.last_frame["pareto_front"]) == {0}


def test_ranker_order_matches_the_fronts_and_crowding():
    """
    The emitted order is front ascending, then crowding descending.

    The frame holds the hand-computed 2-D front of
    ``test_two_dimensional_fronts_computed_by_hand`` -- A (1,5), B (2,4),
    C (3,3), D (4,1) in front 0, E (2,2) in front 1, F (0,0) in front 2 -- so
    the first four rows of the ranked frame must be exactly front 0, with the
    boundary points A and D ahead of the interior B and C.
    """
    frame = _frame(x=[1., 2., 3., 4., 2., 0.], y=[5., 4., 3., 1., 2., 0.])
    ranker = ParetoRanker(["x:max", "y:max"], Molecule.from_dict)
    individuals, scores = ranker(frame)

    ranked = ranker.last_frame
    assert ranked["pareto_front"].tolist() == [0, 0, 0, 0, 1, 2]
    assert np.isinf(ranked["pareto_crowding"].iloc[:2]).all()
    assert ranked[["x", "y"]].iloc[:2].values.tolist() in (
        [[1., 5.], [4., 1.]], [[4., 1.], [1., 5.]])
    assert len(individuals) == len(scores) == 6
    assert scores == sorted(scores, reverse=True)


def test_fitness_score_reproduces_the_ranker_order_under_truncation():
    """
    The scalar must be a faithful projection: sorting by it rebuilds the order.

    This is the whole contract with the truncation step, which re-sorts by the
    scalar. ``-front + crowding_fraction`` with the fraction in ``[0, 1)``
    keeps every front strictly separated while still ordering within a front.
    """
    frame = _frame(x=[1., 2., 3., 4., 2., 0.], y=[5., 4., 3., 1., 2., 0.])
    ranker = ParetoRanker(["x:max", "y:max"], Molecule.from_dict)
    _, scores = ranker(frame)
    fronts = ranker.last_frame["pareto_front"].tolist()

    assert scores == sorted(scores, reverse=True)
    for score, front in zip(scores, fronts):
        assert -front <= score < -front + 1.0
    # Re-sorting by the scalar, exactly as truncation does, is the identity.
    assert [i for _, i in sorted(zip(scores, range(len(scores))),
                                key=lambda pair: -pair[0])] == list(range(len(scores)))


def test_alternative_score_modes_are_honest_about_what_they_carry():
    """'front' carries only the front; 'rank' is a dense descending integer scale."""
    frame = _frame(x=[1., 2., 3., 4., 2., 0.], y=[5., 4., 3., 1., 2., 0.])
    _, front_scores = ParetoRanker(["x:max", "y:max"], Molecule.from_dict,
                                   score_mode="front")(frame)
    assert front_scores == [0.0, 0.0, 0.0, 0.0, -1.0, -2.0]

    _, rank_scores = ParetoRanker(["x:max", "y:max"], Molecule.from_dict,
                                  score_mode="rank")(frame)
    assert rank_scores == [0.0, -1.0, -2.0, -3.0, -4.0, -5.0]


def test_ranker_truncates_to_n_to_keep_and_handles_an_empty_frame():
    """``n_to_keep`` clips the head; an empty frame yields an aligned empty pair."""
    frame = _frame(x=[1., 2., 3.], y=[3., 2., 1.])
    individuals, scores = ParetoRanker(["x:max", "y:max"], Molecule.from_dict,
                                       n_to_keep=2)(frame)
    assert len(individuals) == len(scores) == 2

    empty_individuals, empty_scores = ParetoRanker(["x:max"], Molecule.from_dict)(
        pd.DataFrame(columns=["smiles", "x"]))
    assert empty_individuals == [] and empty_scores == []


def test_ranker_ranks_nan_rows_last():
    """A failed oracle call must not look non-dominated."""
    frame = _frame(x=[1., np.nan, 3.], y=[1., 9.0, 3.])
    ranker = ParetoRanker(["x:max", "y:max"], Molecule.from_dict)
    _, scores = ranker(frame)
    assert ranker.last_frame["pareto_front"].tolist() == [0, 1, 2]
    assert scores[-1] == min(scores)


# --------------------------------------------------------------------------
# ParetoRanker inside a real Evaluator, over real molecules
# --------------------------------------------------------------------------

@pytest.fixture
def molecules():
    """
    Returns the eight seed structures as ``Molecule`` objects.

    Returns:
        List[Molecule]: The population.
    """
    return [Molecule(smiles) for smiles in MOLECULE_SEEDS]


def test_pareto_ranker_runs_inside_a_real_evaluator(molecules):
    """
    A full evaluator run over real RDKit descriptors.

    The ranker must return as many scores as individuals, all of them
    ``Molecule`` objects carrying their original SMILES, and the order must be
    consistent with the fronts recomputed independently from the annotated
    frame.
    """
    steps, ranker = molecular_pareto_evaluation(
        maximize=["qed"], minimize=["sa_score", "molecular_weight"])
    evaluator = Evaluator(evaluation_pipeline=steps, ranker_function=ranker)

    ranked, scores = evaluator.evaluate(molecules, round_identifier="R1")

    assert len(ranked) == len(scores) == len(molecules)
    assert all(isinstance(individual, Molecule) for individual in ranked)
    assert {individual.smiles for individual in ranked} == {m.smiles for m in molecules}

    frame = ranker.last_frame
    assert frame["pareto_front"].is_monotonic_increasing
    recomputed = non_dominated_sort(
        frame[["qed", "sa_score", "molecular_weight"]].to_numpy(float),
        [MAXIMIZE, MINIMIZE, MINIMIZE])
    assert recomputed.tolist() == frame["pareto_front"].tolist()
    # Within each front, the crowding distance must not increase down the order.
    for front, group in frame.groupby("pareto_front"):
        crowding = group["pareto_crowding"].tolist()
        assert crowding == sorted(crowding, reverse=True), f"front {front} misordered"


def test_front_zero_is_genuinely_non_dominated_over_real_descriptors(molecules):
    """No molecule in front 0 may be dominated by any other molecule."""
    steps, ranker = molecular_pareto_evaluation(
        maximize=["qed"], minimize=["sa_score", "molecular_weight"])
    Evaluator(evaluation_pipeline=steps, ranker_function=ranker).evaluate(molecules)

    frame = ranker.last_frame
    values = frame[["qed", "sa_score", "molecular_weight"]].to_numpy(float)
    directions = [MAXIMIZE, MINIMIZE, MINIMIZE]
    for i in np.flatnonzero(frame["pareto_front"].to_numpy() == 0):
        for j in range(len(values)):
            assert not dominates(values[j], values[i], directions), (
                f"row {j} dominates front-0 row {i}")


def test_scalar_weighted_sum_and_pareto_genuinely_disagree(molecules):
    """
    The feature must do something a weighted sum does not.

    A weighted sum is a *linear* scalarisation: it can only ever select points
    on the convex hull of the front, and it ranks a mediocre compromise above an
    extreme specialist as soon as the weights say so. Here the two rankers are
    run over the same real descriptors and must disagree both on the winner and
    on the order -- and, decisively, at least one molecule that the weighted sum
    puts in its bottom half must be Pareto-non-dominated.
    """
    steps, pareto_ranker = molecular_pareto_evaluation(
        maximize=["qed"], minimize=["sa_score", "molecular_weight"])
    evaluator = Evaluator(evaluation_pipeline=steps, ranker_function=pareto_ranker)
    pareto_ranked, _ = evaluator.evaluate(molecules)
    frame = pareto_ranker.last_frame

    # The same objectives, collapsed into one arbitrary weighted sum.
    weighted = frame.assign(weighted_score=(
        1.0 * frame["qed"]
        - 0.1 * frame["sa_score"]
        - 0.01 * frame["molecular_weight"]
    )).sort_values("weighted_score", ascending=False).reset_index(drop=True)

    pareto_order = [individual.smiles for individual in pareto_ranked]
    weighted_order = weighted["smiles"].tolist()
    assert pareto_order != weighted_order, "the two rankers must not coincide"

    bottom_half = set(weighted_order[len(weighted_order) // 2:])
    front_zero = set(frame.loc[frame["pareto_front"] == 0, "smiles"])
    assert front_zero & bottom_half, (
        "a weighted sum should bury at least one non-dominated specialist")


# --------------------------------------------------------------------------
# A full multi-round run ranked by Pareto
# --------------------------------------------------------------------------

#: Reference point for the run-quality indicator: QED 0 (nothing drug-like) and
#: SA score 10 (not realistically makeable). Every molecule of interest beats it
#: in both objectives, so the indicator is strictly positive and comparable
#: across generations.
HV_REFERENCE = (0.0, 10.0)
HV_DIRECTIONS = (MAXIMIZE, MINIMIZE)


def _front_zero_hypervolume(frame: pd.DataFrame) -> float:
    """
    Returns the hypervolume of a ranked frame's front 0.

    Args:
        frame (pandas.DataFrame): An annotated frame from
            :meth:`ParetoRanker.rank_frame`, carrying ``qed`` and ``sa_score``.

    Returns:
        float: The 2-D hypervolume of front 0 against :data:`HV_REFERENCE`.
    """
    front = frame.loc[frame["pareto_front"] == 0, ["qed", "sa_score"]].to_numpy(float)
    return hypervolume(front, HV_REFERENCE, list(HV_DIRECTIONS))


def test_a_multi_round_pareto_run_advances_its_front():
    """
    Several rounds ranked by Pareto, with "advances" defined rigorously.

    The measure is the **hypervolume of front 0** against a fixed reference
    point (QED 0, SA score 10). Hypervolume is strictly monotone in Pareto
    dominance, so a non-decreasing value is a statement about the front itself,
    not about an arbitrary scalar going up.

    The guarantee holds because this round is elitist in both halves: the
    elitist mutation step keeps every parent alongside its child, and truncation
    keeps the top ``MAX_SIZE`` by the ranker's own scalar, which orders front 0
    first -- so as long as front 0 fits inside ``MAX_SIZE``, which the test
    asserts rather than assumes, no non-dominated molecule is ever culled and
    the next generation's front 0 can only dominate the previous one.
    """
    max_size = 24
    rng = np.random.default_rng(SEED)
    processor = RoundProcessor(rng=rng)

    steps, ranker = molecular_pareto_evaluation(maximize=["qed"], minimize=["sa_score"])
    evaluator = Evaluator(evaluation_pipeline=steps, ranker_function=ranker)

    processor.add_pipeline_step(
        'mutation', processor._execute_elitist_mutation_step, 'Elitist mutation',
        mutator=GraphMutator(graph_mutate, rng=rng), probability_of_application=0.9)
    processor.add_pipeline_step(
        'evaluation', processor._execute_evaluation_step, 'Pareto evaluation',
        evaluator_instance=evaluator)
    processor.add_pipeline_step(
        'truncation', processor._execute_truncation_step, 'Truncate',
        max_size=max_size, elite_size=4)

    pool = PoolManager(individual_cls=Molecule)
    for smiles in MOLECULE_SEEDS:
        pool.add_individual(Molecule(smiles))

    volumes = []
    front_sizes = []
    for round_index in range(4):
        pool, logs = processor.run_round(pool, round_name=f"R{round_index}")
        assert not logs.empty
        assert pool.get_pool_size() <= max_size
        frame = ranker.last_frame
        volumes.append(_front_zero_hypervolume(frame))
        front_sizes.append(int((frame["pareto_front"] == 0).sum()))

    assert all(size <= max_size for size in front_sizes), (
        f"precondition of the monotonicity argument broken: front sizes {front_sizes} "
        f"against max_size {max_size}")
    assert all(later >= earlier - 1e-12
               for earlier, later in zip(volumes, volumes[1:])), (
        f"front 0 hypervolume regressed across rounds: {volumes}")
    # Not merely non-decreasing: this seeded run genuinely improves its front,
    # so the assertion above is not satisfied vacuously by a static population.
    assert volumes[-1] > volumes[0] > 0.0, f"the run made no progress at all: {volumes}"


def test_a_pareto_round_is_reproducible_from_a_seed():
    """Two runs from the same seed must produce the same pool, as elsewhere."""
    def run():
        rng = np.random.default_rng(SEED)
        processor = RoundProcessor(rng=rng)
        steps, ranker = molecular_pareto_evaluation(
            maximize=["qed"], minimize=["sa_score"])
        processor.add_pipeline_step(
            'mutation', processor._execute_elitist_mutation_step, 'Elitist mutation',
            mutator=GraphMutator(graph_mutate, rng=rng), probability_of_application=0.9)
        processor.add_pipeline_step(
            'evaluation', processor._execute_evaluation_step, 'Pareto evaluation',
            evaluator_instance=Evaluator(evaluation_pipeline=steps,
                                         ranker_function=ranker))
        processor.add_pipeline_step(
            'truncation', processor._execute_truncation_step, 'Truncate', max_size=12)

        pool = PoolManager(individual_cls=Molecule)
        for smiles in MOLECULE_SEEDS:
            pool.add_individual(Molecule(smiles))
        pool, _ = processor.run_round(pool, round_name="R0")
        return sorted(individual.smiles for individual in pool.get_all_individuals())

    assert run() == run()


def test_descriptor_step_is_a_plain_evaluator_step(molecules):
    """The descriptor step must behave like any other En step: in, out, named."""
    step = descriptor_step(names=["qed", "molecular_weight"])
    assert step.__name__ == "molecular_descriptors"

    frame = pd.DataFrame([molecule.to_dict() for molecule in molecules])
    out = step(frame)
    assert "qed" in out.columns and "molecular_weight" in out.columns
    assert "qed" not in frame.columns, "the step must not mutate its input"
    assert out["qed"].between(0.0, 1.0).all()
