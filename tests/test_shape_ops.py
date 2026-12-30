# -*- coding: utf-8 -*-

"""
Tests for 3D shape, pharmacophore similarity, and the fourth-degree operator.

The defining property asserted throughout is the one that makes a topology hop
a topology hop: **high 3D similarity together with low 2D fingerprint
similarity**. Nothing in :func:`~pepflex.molecule.shape_ops.topology_hop` is
accepted here on the strength of the shape score alone, because an operator that
returns a close 2D analogue with a good overlay has returned a first-degree
bioisostere under a fourth-degree name.

Conformer counts are kept at two or three throughout. The behaviour under test
is the comparison logic, and a three-conformer ensemble exercises it exactly as
well as a thirty-conformer one at a tenth of the cost.
"""

import math

import numpy as np
import pytest

from pepflex.core.operators import OPERATOR_REGISTRY
from pepflex.molecule import conformers as cf
from pepflex.molecule import shape_ops as sh
from pepflex.molecule.molecule import Molecule

PARACETAMOL = "CC(=O)Nc1ccc(O)cc1"

#: Paracetamol's bicyclo[1.1.1]pentane analogue -- the reference fourth-degree
#: hop of Stepan et al. 2012. Same amide, same hydroxyl, same spacing;
#: completely different ring topology.
PARACETAMOL_BCP = "CC(=O)NC12CC(O)(C1)C2"

#: Same heavy-atom count as paracetamol, no shape relationship whatsoever.
HEXADECANE = "CCCCCCCCCCCCCCCC"

INDOLE = "c1ccc2[nH]ccc2c1"


@pytest.fixture(autouse=True)
def warm_cache():
    """
    Keeps the conformer cache generous and clean around each test.

    Yields:
        None: control to the test.
    """
    cf.set_conformer_cache_size(cf.DEFAULT_CACHE_MAXSIZE)
    yield


def rng(seed: int = 20261226) -> np.random.Generator:
    """
    Returns a seeded generator.

    Args:
        seed (int): The seed.

    Returns:
        numpy.random.Generator: The generator.
    """
    return np.random.default_rng(seed)


# --------------------------------------------------------------------------
# Shape similarity
# --------------------------------------------------------------------------

def test_a_molecule_against_itself_scores_one():
    """The identity case is the only point on the scale with a known value."""
    score = sh.shape_similarity(PARACETAMOL, PARACETAMOL, num_confs=3)
    assert score == pytest.approx(1.0, abs=1e-6)


def test_two_genuinely_different_shapes_score_low():
    """A long alkane and a flat phenol cannot be made to overlay."""
    score = sh.shape_similarity(PARACETAMOL, HEXADECANE, num_confs=3)
    assert score < 0.55, score


def test_the_reference_hop_scores_between_those_two():
    """Paracetamol's bicyclopentane analogue is similar, not identical."""
    score = sh.shape_similarity(PARACETAMOL, PARACETAMOL_BCP, num_confs=3)
    assert 0.6 < score < 1.0, score


def test_shape_similarity_is_symmetric():
    """Alignment is directional and the shape grid is discrete; the API is not."""
    forward = sh.shape_similarity(PARACETAMOL, PARACETAMOL_BCP, num_confs=3)
    reverse = sh.shape_similarity(PARACETAMOL_BCP, PARACETAMOL, num_confs=3)
    assert forward == pytest.approx(reverse, abs=1e-9)


def test_alignment_improves_the_score():
    """Without an overlay the number measures where ETKDG happened to put things."""
    unaligned = sh.shape_similarity(PARACETAMOL, PARACETAMOL_BCP,
                                    num_confs=3, align=False)
    aligned = sh.shape_similarity(PARACETAMOL, PARACETAMOL_BCP, num_confs=3)
    assert aligned > unaligned + 0.05, (aligned, unaligned)


def test_alignment_matters_even_between_two_embeddings_of_one_molecule():
    """Two independently seeded embeddings of one molecule sit in unrelated frames.

    Note that comparing a SMILES with itself would *not* show this: both sides
    resolve to the same cached ensemble, so the coordinates are identical
    before any alignment. Two different seeds are needed to make the point.
    """
    first = cf.generate_conformers(PARACETAMOL, num_confs=1, random_seed=11)
    second = cf.generate_conformers(PARACETAMOL, num_confs=1, random_seed=22)
    unaligned = sh.shape_similarity(first, second, align=False)
    aligned = sh.shape_similarity(first, second)
    assert unaligned < 1.0
    assert aligned > unaligned
    assert aligned == pytest.approx(1.0, abs=0.05)


def test_the_protrude_metric_is_available_and_documented_as_asymmetric():
    """A small molecule fits inside a big one; the reverse is not true."""
    small = "c1ccccc1"
    big = "c1ccc2c(c1)ccc1c2cccc1"
    fits = sh.shape_similarity(small, big, num_confs=2, metric="protrude",
                               symmetric=False)
    contains = sh.shape_similarity(big, small, num_confs=2, metric="protrude",
                                   symmetric=False)
    assert fits > contains, (fits, contains)


def test_an_unknown_metric_is_rejected():
    """A bad parameter is loud, unlike bad chemistry."""
    with pytest.raises(ValueError, match="metric"):
        sh.shape_similarity(PARACETAMOL, PARACETAMOL, metric="rocs")


def test_an_unembeddable_structure_scores_nan_rather_than_raising():
    """
    A GA hands this module cyclopropyne without warning.

    **This test was changed, not weakened.** It previously asserted that both
    calls returned exactly ``0.0``. That is the defect of item 1: 0.0 is also
    what two unalike molecules score, so a failure to measure was
    indistinguishable from a measurement, and on a minimised objective axis it
    was the *best* value available. The assertion is now that the two cases are
    distinguishable -- NaN for "could not be measured" -- and the old value is
    still asserted, under the explicit ``on_failure="zero"`` opt-in.
    """
    assert math.isnan(sh.shape_similarity(PARACETAMOL, "C1#CC1", num_confs=2))
    assert math.isnan(sh.combined_similarity(PARACETAMOL, "", num_confs=2))
    assert sh.shape_similarity(PARACETAMOL, "C1#CC1", num_confs=2,
                               on_failure="zero") == 0.0
    assert sh.combined_similarity(PARACETAMOL, "", num_confs=2,
                                  on_failure="zero") == 0.0


def test_the_full_result_records_what_was_compared():
    """A stored score is uninterpretable without its weighting and its overlay."""
    result = sh.combined_similarity(PARACETAMOL, PARACETAMOL_BCP,
                                    num_confs=2, full=True)
    assert isinstance(result, sh.ShapeResult)
    assert result.aligned is True
    # Both role assignments, every conformer pair, in each direction. Pruning
    # may have left fewer conformers than were requested, so the expected count
    # is read off the ensembles rather than off ``num_confs``.
    n_a = len(cf.conformer_ensemble(PARACETAMOL, num_confs=2))
    n_b = len(cf.conformer_ensemble(PARACETAMOL_BCP, num_confs=2))
    assert result.n_alignments == 2 * n_a * n_b
    assert result.shape_weight == sh.DEFAULT_SHAPE_WEIGHT
    assert result.probe_conf >= 0 and result.ref_conf >= 0
    assert 0.0 <= result.combined <= 1.0


def test_the_cached_ensemble_survives_being_used_for_an_alignment():
    """Aligning mutates coordinates; the shared cache must not be corrupted."""
    cf.clear_conformer_cache()
    ensemble = cf.conformer_ensemble(PARACETAMOL, num_confs=2)
    before = ensemble.positions(ensemble.conf_ids[0]).copy()
    sh.shape_similarity(PARACETAMOL, PARACETAMOL_BCP, num_confs=2)
    after = cf.conformer_ensemble(PARACETAMOL, num_confs=2)
    assert np.allclose(before, after.positions(after.conf_ids[0]))


# --------------------------------------------------------------------------
# Pharmacophore similarity
# --------------------------------------------------------------------------

def test_the_feature_factory_loads_rdkits_own_definitions():
    """No SMARTS are vendored here; the families come from BaseFeatures.fdef."""
    factory = sh.feature_factory()
    assert factory is not None
    families = set(factory.GetFeatureFamilies())
    assert {"Donor", "Acceptor", "Aromatic", "Hydrophobe"} <= families


def test_features_are_perceived_as_three_dimensional_centroids():
    """A ring feature is a point in space, which is what a model would place."""
    ensemble = cf.conformer_ensemble(PARACETAMOL, num_confs=1)
    features = sh.pharmacophore_features(ensemble.mol, ensemble.conf_ids[0])
    assert "Donor" in features and "Acceptor" in features
    assert "Aromatic" in features
    for family, positions in features.items():
        for position in positions:
            assert position.shape == (3,)


def test_pharmacophore_similarity_of_a_molecule_with_itself_is_one():
    """Every feature matches its counterpart exactly after alignment."""
    score = sh.pharmacophore_similarity(PARACETAMOL, PARACETAMOL, num_confs=3)
    assert score == pytest.approx(1.0, abs=1e-6)


def test_the_same_features_on_a_different_skeleton_still_match():
    """This is the fourth degree's actual claim, and it has to hold numerically.

    Paracetamol and its bicyclo[1.1.1]pentane analogue carry the same amide
    donor, the same carbonyl and hydroxyl acceptors and the same hydroxyl
    donor, held at the same spacing by completely unrelated ring systems.
    """
    score = sh.pharmacophore_similarity(PARACETAMOL, PARACETAMOL_BCP,
                                        num_confs=3)
    unrelated = sh.pharmacophore_similarity(PARACETAMOL, HEXADECANE,
                                            num_confs=3)
    assert score > 0.6, score
    assert score > unrelated + 0.2, (score, unrelated)


def test_pharmacophore_similarity_is_symmetric():
    """The Dice form is symmetric; the alignment around it must not break that."""
    forward = sh.pharmacophore_similarity(PARACETAMOL, PARACETAMOL_BCP,
                                          num_confs=3)
    reverse = sh.pharmacophore_similarity(PARACETAMOL_BCP, PARACETAMOL,
                                          num_confs=3)
    assert forward == pytest.approx(reverse, abs=1e-9)


def test_a_tighter_tolerance_cannot_increase_the_score():
    """The tolerance is a match radius, so shrinking it can only lose matches."""
    loose = sh.pharmacophore_similarity(PARACETAMOL, PARACETAMOL_BCP,
                                        num_confs=2, tolerance=2.0)
    tight = sh.pharmacophore_similarity(PARACETAMOL, PARACETAMOL_BCP,
                                        num_confs=2, tolerance=0.2)
    assert tight <= loose + 1e-9, (tight, loose)


def test_restricting_the_families_is_honoured():
    """Scoring donors alone is a documented option, not a silent no-op."""
    donors_only = sh.pharmacophore_features(
        cf.conformer_ensemble(PARACETAMOL, num_confs=1).mol, 0,
        families=("Donor",))
    assert set(donors_only) == {"Donor"}


# --------------------------------------------------------------------------
# The combination
# --------------------------------------------------------------------------

def test_the_combination_reduces_to_either_component_alone():
    """Both halves must be usable individually without a second entry point."""
    shape = sh.shape_similarity(PARACETAMOL, PARACETAMOL_BCP, num_confs=2)
    pharm = sh.pharmacophore_similarity(PARACETAMOL, PARACETAMOL_BCP,
                                        num_confs=2)
    assert sh.combined_similarity(PARACETAMOL, PARACETAMOL_BCP, num_confs=2,
                                  shape_weight=1.0) == pytest.approx(shape)
    assert sh.combined_similarity(PARACETAMOL, PARACETAMOL_BCP, num_confs=2,
                                  shape_weight=0.0) == pytest.approx(pharm)


def test_the_combination_lies_between_its_components():
    """A convex blend cannot escape the interval its terms span."""
    result = sh.combined_similarity(PARACETAMOL, PARACETAMOL_BCP, num_confs=3,
                                    full=True)
    low, high = sorted((result.shape, result.pharmacophore))
    assert low - 1e-9 <= result.combined <= high + 1e-9


def test_an_out_of_range_weight_is_rejected():
    """A weight outside [0, 1] is not a blend."""
    with pytest.raises(ValueError, match="shape_weight"):
        sh.combined_similarity(PARACETAMOL, PARACETAMOL, shape_weight=1.5)


def test_the_reference_hop_clears_the_shipped_threshold_and_noise_does_not():
    """The default 3D threshold must actually separate a hop from a coincidence."""
    hop = sh.combined_similarity(PARACETAMOL, PARACETAMOL_BCP, num_confs=3)
    noise = sh.combined_similarity(PARACETAMOL, HEXADECANE, num_confs=3)
    assert hop >= sh.DEFAULT_MIN_3D_SIMILARITY, hop
    assert noise < sh.DEFAULT_MIN_3D_SIMILARITY, noise


# --------------------------------------------------------------------------
# The 2D guard
# --------------------------------------------------------------------------

def test_the_2d_fingerprint_guard_separates_analogues_from_hops():
    """The reference hop is 2D-distant; a methyl homologue is not."""
    hop = sh.fingerprint_similarity_2d(PARACETAMOL, PARACETAMOL_BCP)
    homologue = sh.fingerprint_similarity_2d(PARACETAMOL,
                                             "CCC(=O)Nc1ccc(O)cc1")
    assert hop <= sh.DEFAULT_MAX_2D_SIMILARITY, hop
    assert homologue > sh.DEFAULT_MAX_2D_SIMILARITY, homologue
    assert sh.fingerprint_similarity_2d(PARACETAMOL, PARACETAMOL) == 1.0


def test_an_unparseable_candidate_scores_as_maximally_similar():
    """1.0 fails the dissimilarity guard, which is the conservative outcome."""
    assert sh.fingerprint_similarity_2d(PARACETAMOL, "not-a-smiles") == 1.0


# --------------------------------------------------------------------------
# topology_hop: the defining property
# --------------------------------------------------------------------------

@pytest.mark.parametrize("parent", [PARACETAMOL, INDOLE])
def test_every_product_is_3d_similar_and_2d_dissimilar(parent):
    """The defining property of a fourth-degree hop, asserted on every product.

    This is the test the whole module exists to be able to pass. A product that
    is 3D-similar but also 2D-similar is a bioisostere wearing the wrong label,
    and that is the failure mode being guarded against.
    """
    products = sh.topology_hop(parent, rng(), n_products=3, num_confs=3,
                               return_scores=True)
    assert products, "no hop was found for a parent known to have one"
    for smiles, result, t2d in products:
        assert result.combined >= sh.DEFAULT_MIN_3D_SIMILARITY, (smiles, result)
        assert t2d <= sh.DEFAULT_MAX_2D_SIMILARITY, (smiles, t2d)
        # Independently recomputed, not merely echoed back from the operator.
        assert sh.fingerprint_similarity_2d(parent, smiles) == \
            pytest.approx(t2d)


def test_products_are_returned_best_first():
    """A caller taking one product should get the best overlay, not a random one."""
    products = sh.topology_hop(INDOLE, rng(), n_products=4, num_confs=2,
                               return_scores=True)
    scores = [result.combined for _, result, _ in products]
    assert scores == sorted(scores, reverse=True)


def test_products_differ_from_the_parent_and_are_valid():
    """An operator that returns its input has not hopped anywhere."""
    from rdkit import Chem

    for smiles in sh.topology_hop(INDOLE, rng(), n_products=3, num_confs=2):
        assert smiles != Chem.CanonSmiles(INDOLE)
        assert Chem.MolFromSmiles(smiles) is not None
        assert len(Chem.GetMolFrags(Chem.MolFromSmiles(smiles))) == 1


def test_the_2d_guard_cannot_be_configured_away():
    """Disabling the defining condition is a configuration error, not an option."""
    with pytest.raises(ValueError, match="cannot be disabled"):
        sh.topology_hop(PARACETAMOL, rng(), max_2d_similarity=1.0)
    with pytest.raises(ValueError, match="cannot be disabled"):
        sh.topology_hop(PARACETAMOL, rng(), max_2d_similarity=2.0)


def test_an_out_of_range_3d_threshold_is_rejected():
    """Thresholds are similarities, so they live in [0, 1]."""
    with pytest.raises(ValueError, match="min_3d_similarity"):
        sh.topology_hop(PARACETAMOL, rng(), min_3d_similarity=1.5)


def test_a_demanding_threshold_returns_nothing_rather_than_compromising():
    """Returning a worse product than asked for would defeat the point."""
    assert sh.topology_hop(PARACETAMOL, rng(), min_3d_similarity=0.999,
                           num_confs=2, max_candidates=6) == []


def test_the_size_guard_keeps_a_fragment_of_the_parent_out():
    """A truncation scores well on features and is plainly not a hop."""
    from rdkit import Chem

    parent_heavy = Chem.MolFromSmiles(PARACETAMOL).GetNumHeavyAtoms()
    for smiles in sh.topology_hop(PARACETAMOL, rng(), n_products=5,
                                  num_confs=2):
        heavy = Chem.MolFromSmiles(smiles).GetNumHeavyAtoms()
        assert abs(heavy - parent_heavy) <= \
            parent_heavy * sh.DEFAULT_MAX_HEAVY_ATOM_CHANGE + 1e-9


@pytest.mark.parametrize("bad", ["", "not-a-smiles", "C", "[He]"])
def test_degenerate_input_returns_an_empty_list_without_raising(bad):
    """An empty list is an ordinary outcome, as everywhere else in this package."""
    assert sh.topology_hop(bad, rng(), num_confs=2) == []


def test_an_unembeddable_parent_returns_an_empty_list():
    """No parent geometry means no hop is even definable."""
    assert sh.topology_hop("C1#CC1", rng(), num_confs=2) == []


def test_a_fixed_seed_reproduces_the_hop_exactly():
    """Both the operator choices and the ETKDG seeds come from the one generator."""
    first = sh.topology_hop(INDOLE, rng(99), n_products=3, num_confs=2)
    second = sh.topology_hop(INDOLE, rng(99), n_products=3, num_confs=2)
    assert first == second


def test_different_seeds_explore_differently():
    """Otherwise the determinism test above is measuring nothing."""
    runs = {tuple(sh.topology_hop(INDOLE, rng(seed), n_products=3,
                                  num_confs=2))
            for seed in (1, 2, 3, 4)}
    assert len(runs) > 1


# --------------------------------------------------------------------------
# Candidate generation: the honest account of the search space
# --------------------------------------------------------------------------

def test_the_candidate_walk_is_inspectable():
    """"What can this find?" must be answerable, so the pool is public."""
    candidates = sh.topology_candidates(PARACETAMOL, rng(), walk_steps=2)
    from rdkit import Chem

    assert candidates
    assert Chem.CanonSmiles(PARACETAMOL) not in candidates
    assert len(set(candidates)) == len(candidates)


def test_a_single_walk_step_mostly_produces_close_analogues():
    """This is *why* the walk composes transformations, stated as a measurement."""
    one_step = sh.topology_candidates(PARACETAMOL, rng(), walk_steps=1)
    three_step = sh.topology_candidates(PARACETAMOL, rng(), walk_steps=3)
    assert len(three_step) > len(one_step)
    closest_one = min(sh.fingerprint_similarity_2d(PARACETAMOL, c)
                      for c in one_step)
    closest_three = min(sh.fingerprint_similarity_2d(PARACETAMOL, c)
                        for c in three_step)
    assert closest_three <= closest_one


def test_the_generator_table_bounds_what_can_be_discovered():
    """The operator discovers nothing its generators cannot propose."""
    def nothing(smiles, rng_, n_products=1):
        """
        A generator that proposes nothing.

        Args:
            smiles (str): Ignored.
            rng_ (numpy.random.Generator): Ignored.
            n_products (int): Ignored.

        Returns:
            list: Always empty.
        """
        return []

    assert sh.topology_candidates(PARACETAMOL, rng(),
                                  generators=[nothing]) == []
    assert sh.topology_hop(PARACETAMOL, rng(), generators=[nothing],
                           num_confs=2) == []


def test_a_failing_generator_is_skipped_rather_than_fatal():
    """One broken user-supplied generator must not take the operator down."""
    def explodes(smiles, rng_, n_products=1):
        """
        A generator that raises.

        Args:
            smiles (str): Ignored.
            rng_ (numpy.random.Generator): Ignored.
            n_products (int): Ignored.

        Returns:
            list: Never returns.

        Raises:
            RuntimeError: Always.
        """
        raise RuntimeError("boom")

    from pepflex.molecule import scaffold_ops as so

    candidates = sh.topology_candidates(
        PARACETAMOL, rng(), generators=[explodes, so.heterocycle_swap])
    assert candidates


# --------------------------------------------------------------------------
# Registration
# --------------------------------------------------------------------------

def test_the_operator_is_registered_under_a_stable_key():
    """Consistent with the other four molecule families."""
    assert sh.SHAPE_OPERATOR_NAMES == ("topology_hop",)
    assert "topology_hop" in OPERATOR_REGISTRY
    operator = OPERATOR_REGISTRY.get("topology_hop")
    assert isinstance(operator, sh.TopologyHop)
    assert operator.individual_cls is Molecule


def test_registration_is_idempotent_under_a_reimport():
    """A notebook reload must not be a registry clash."""
    import importlib

    importlib.reload(sh)
    assert "topology_hop" in OPERATOR_REGISTRY


def test_the_mutator_wrapper_produces_molecules_with_lineage():
    """The wrapper contract is the same as every other family's."""
    operator = sh.TopologyHop()
    parent = Molecule(INDOLE)
    children = operator(parent, rng(), n_products=2, num_confs=2)
    assert children
    for child in children:
        assert isinstance(child, Molecule)
        assert child.is_valid
        assert child.smiles != parent.smiles
        assert child.source_generation_params["operator"] == "topology_hop"
        assert parent.individual_id in \
            child.source_generation_params["parents"]
        assert any(entry["type"] == "mutation" for entry in child.history)


def test_apply_mutations_adapts_to_the_round_processor():
    """``individual_cls`` is what lets the chemistry-agnostic base rebuild a parent."""
    operator = sh.TopologyHop(rng=rng())
    state = operator.apply_mutations(INDOLE)
    assert isinstance(state, str)
    # Either a hop was found, or the state comes back untouched -- never None.
    assert state


def test_apply_mutations_is_a_no_op_when_nothing_is_found():
    """An operator that produced nothing must return its input unchanged."""
    operator = sh.TopologyHop(rng=rng())
    impossible = "C1#CC1"
    assert operator.apply_mutations(impossible) == impossible


# --------------------------------------------------------------------------
# "Could not be measured" is not "does not resemble"
#
# Every structure below is a real one: the five are the structures campaign 2's
# run produced that returned 0.0 on all four of its similarity axes at once,
# named in campaign 3's ``data/fix_proof.json``, one of which reached campaign
# 2's reported Pareto front purely by failing. They are used here rather than a
# synthetic probe so the test fails if RDKit ever learns to embed them -- at
# which point the test is wrong and should be told so loudly.
# --------------------------------------------------------------------------

#: Structures ETKDG will not embed, from campaign 2's run.
UNEMBEDDABLE = (
    "CCNC(=O)c1c(C)sc2nc(C3c4cc3c(F)c(C(F)(F)F)c4)cc(=O)n12",
    "CNCC[C@@H](OC1=CC2=CC=C1C2)c1ccccc1",
    "CC1(C)CCC2(CC1)n1cc(nn1)[C@@]2(N)CCC(=O)O",
    "CC1(C)CCCC2(CC1)n1cc(nn1)[C@@]2(N)CCC(=O)O",
    # the one that reached campaign 2's front
    "CC1(C)CCC2(CC1)[C@H](CCC(=O)O)c1cn2nn1",
)


@pytest.mark.parametrize("smiles", UNEMBEDDABLE)
@pytest.mark.parametrize("function", ("shape_similarity",
                                      "pharmacophore_similarity",
                                      "combined_similarity"))
def test_a_failure_is_nan_on_every_scalar_similarity(function, smiles):
    """All three scalar entry points must agree on what a failure looks like."""
    value = getattr(sh, function)(PARACETAMOL, smiles, num_confs=2)
    assert math.isnan(value), (function, smiles, value)


@pytest.mark.parametrize("function", ("shape_similarity",
                                      "pharmacophore_similarity",
                                      "combined_similarity"))
def test_a_dissimilar_pair_is_a_finite_low_score_not_a_failure(function):
    """
    The fix must be specific: an honest low score stays a number.

    Paracetamol against hexadecane is the genuinely-dissimilar control -- same
    heavy-atom count, no shape relationship -- and it must remain finite, or
    the fix would have replaced one indistinguishable value with another.
    """
    value = getattr(sh, function)(PARACETAMOL, HEXADECANE, num_confs=3)
    assert math.isfinite(value), (function, value)
    assert 0.0 <= value < 0.9, value


def test_the_full_result_still_separates_the_two_cases():
    """``aligned`` is the flag, and it has to stay readable through ``full``."""
    failure = sh.combined_similarity(PARACETAMOL, UNEMBEDDABLE[0],
                                     num_confs=2, full=True)
    honest = sh.combined_similarity(PARACETAMOL, HEXADECANE,
                                    num_confs=3, full=True)
    assert failure.aligned is False
    assert honest.aligned is True
    assert math.isfinite(honest.combined)


def test_on_failure_rejects_an_unknown_mode():
    """An unknown value lists the valid ones, like every other guard here."""
    with pytest.raises(ValueError, match="on_failure"):
        sh.combined_similarity(PARACETAMOL, PARACETAMOL, on_failure="worst")


def test_a_failure_cannot_win_a_minimised_pareto_axis():
    """
    The defect, reproduced and then shown gone, with a real ``ParetoRanker``.

    This is the assertion the campaigns could not make: a frame holding one
    unmeasurable structure, scored on *minimised* anti-target axes, must not
    put that structure in front 0. With the old 0.0 it is non-dominated on
    every axis at once; with NaN and ``nan_policy="worst"`` it ranks behind
    every finite row.
    """
    import pandas as pd

    from pepflex.core.pareto import ParetoRanker

    probe = UNEMBEDDABLE[-1]
    references = (PARACETAMOL, HEXADECANE)
    rows = []
    for smiles in (probe, PARACETAMOL_BCP, INDOLE, HEXADECANE):
        row = {"smiles": smiles}
        for index, reference in enumerate(references):
            row[f"anti_{index}"] = sh.combined_similarity(
                smiles, reference, num_confs=2)
        rows.append(row)
    frame = pd.DataFrame(rows)

    # The probe really is the unmeasurable one, and nothing else is.
    assert frame.loc[0, [f"anti_{i}" for i in range(len(references))]].isna().all()
    assert not frame.iloc[1:][[f"anti_{i}" for i in range(len(references))]].isna().any().any()

    ranker = ParetoRanker(
        objectives=[(f"anti_{i}", "minimize") for i in range(len(references))],
        individual_factory=Molecule.from_dict,
        nan_policy="worst",
    )
    ranked = ranker.rank_frame(frame)
    probe_front = int(ranked.loc[ranked["smiles"] == probe, "pareto_front"].iloc[0])
    finite_fronts = ranked.loc[ranked["smiles"] != probe, "pareto_front"].astype(int)

    assert probe_front != 0, ranked
    assert probe_front > finite_fronts.max(), ranked

    # And the control: with the old 0.0 the same frame puts it in front 0,
    # which is the defect this change exists to remove.
    legacy = frame.copy()
    legacy.loc[0, [f"anti_{i}" for i in range(len(references))]] = 0.0
    legacy_ranked = ranker.rank_frame(legacy)
    assert int(legacy_ranked.loc[legacy_ranked["smiles"] == probe,
                                 "pareto_front"].iloc[0]) == 0


def test_topology_hop_drops_a_candidate_it_could_not_overlay():
    """
    A failure inside the operator means "drop it", never "best candidate".

    ``topology_hop`` ranks its products best-first, so a candidate that could
    not be overlaid must not be scored at all -- otherwise the operator would
    be free to return it. The guard is asserted directly on the scoring
    contract, because the candidate walk cannot be made to propose an
    unembeddable product on demand.
    """
    parent_ensemble = cf.conformer_ensemble(PARACETAMOL, rng=rng(), num_confs=2)
    assert parent_ensemble
    failed = cf.conformer_ensemble(UNEMBEDDABLE[0], rng=rng(), num_confs=2)
    assert not failed

    result = sh.combined_similarity(parent_ensemble, failed, full=True)
    assert result.aligned is False
    # Both the explicit guard and the threshold test must reject it.
    assert not (result.combined >= 0.0 and result.aligned)
    products = sh.topology_hop(UNEMBEDDABLE[0], rng(), n_products=1, num_confs=2)
    assert products == []
