# -*- coding: utf-8 -*-

"""
Tests for diversity-aware selection.

Covers :mod:`pepflex.core.diversity`, the chemistry-aware keys in
:mod:`pepflex.molecule.diversity_keys`, and the quota as it is reached through
``RoundProcessor._execute_truncation_step``. The headline test is
``test_scaffold_diversity_collapses_without_the_quota_and_survives_with_it``,
which runs a real multi-generation molecular GA twice and asserts on the
measured number of distinct Bemis-Murcko scaffolds per generation.
"""

import numpy as np
import pandas as pd
import pytest

from pepflex.core import Evaluator, PoolManager, RoundProcessor
from pepflex.core.diversity import (BACKFILL_MODES, apply_diversity_quota, count_distinct_keys,
                                    group_by_key, hashable, shared_fitness, state_key)
from pepflex.molecule import GraphMutator, Molecule, graph_mutate
from pepflex.molecule.diversity_keys import (MOLECULE_DIVERSITY_KEYS, generic_scaffold_key,
                                            inchikey_key, inchikey_skeleton_key, ring_count_key,
                                            scaffold_key)
from pepflex.peptide import Peptide

SEED = 20261226

#: Eight drug-like starting structures, each with its own Murcko scaffold where
#: the molecule is cyclic: paracetamol, ibuprofen, aspirin, biphenyl, caffeine,
#: salicylic acid, o-toluidine and indole.
MOLECULE_SEEDS = [
    "CC(=O)Nc1ccc(O)cc1",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "O=C(O)c1ccccc1OC(C)=O",
    "c1ccc(-c2ccccc2)cc1",
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "OC(=O)c1ccccc1O",
    "Cc1ccccc1N",
    "c1ccc2[nH]ccc2c1",
]


def _peptide(length: int, residue: str = "NCC(=O)O") -> Peptide:
    """
    Builds a peptide of a given length from one repeated residue.

    Args:
        length (int): Number of residues.
        residue (str): The residue SMILES to repeat.

    Returns:
        Peptide: The peptide.
    """
    return Peptide(smiles_sequence=[residue] * length)


def _length_key(individual) -> int:
    """
    A deliberately non-chemical diversity key: the peptide's length.

    Args:
        individual (Individual): The individual to key.

    Returns:
        int: The number of residues.
    """
    return len(individual.get_state())


# ---------------------------------------------------------------------------
# The key abstraction itself
# ---------------------------------------------------------------------------

def test_hashable_coerces_a_peptide_state():
    """A list state must become a tuple that compares by value."""
    assert hashable(["A", "B"]) == ("A", "B")
    assert hashable(["A", ["B", "C"]]) == ("A", ("B", "C"))
    assert hashable("CCO") == "CCO"
    assert hashable({"b": 1, "a": 2}) == (("a", 2), ("b", 1))


def test_state_key_groups_identical_individuals():
    """The chemistry-free default groups by the evolvable state."""
    a, b, c = _peptide(3), _peptide(3), _peptide(5)
    assert state_key(a) == state_key(b)
    assert state_key(a) != state_key(c)
    assert count_distinct_keys([a, b, c]) == 2


def test_group_by_key_preserves_list_order():
    """Group members must stay in their original order."""
    individuals = [_peptide(3), _peptide(5), _peptide(3)]
    groups = group_by_key(individuals, _length_key)
    assert groups == {3: [0, 2], 5: [1]}


def test_count_distinct_keys_on_an_empty_population():
    """An empty population has no groups."""
    assert count_distinct_keys([]) == 0


# ---------------------------------------------------------------------------
# apply_diversity_quota
# ---------------------------------------------------------------------------

def test_quota_caps_the_number_of_survivors_per_group():
    """At most ``quota`` individuals of any one group may survive."""
    individuals = [_peptide(3) for _ in range(5)] + [_peptide(7) for _ in range(5)]
    scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.35, 0.25, 0.15, 0.05]

    kept = apply_diversity_quota(individuals, scores, max_size=4, quota=2,
                                 key_function=_length_key, backfill="none")

    assert len(kept) == 4
    by_group = group_by_key(kept, _length_key)
    assert {key: len(members) for key, members in by_group.items()} == {3: 2, 7: 2}


def test_quota_keeps_the_best_within_each_group():
    """The quota caps how many of a group survive, never which ones."""
    short = [_peptide(3) for _ in range(4)]
    long = [_peptide(7) for _ in range(4)]
    individuals = short + long
    # Group 3 holds the global best; group 7 holds mid-range scores.
    scores = [0.99, 0.10, 0.11, 0.12, 0.60, 0.59, 0.01, 0.02]

    kept = apply_diversity_quota(individuals, scores, max_size=4, quota=2,
                                 key_function=_length_key, backfill="none")

    assert kept[0] is short[0], "the global best must survive"
    assert short[3] in kept, "the second best of its group must survive"
    assert long[0] in kept and long[1] in kept
    for loser in (short[1], short[2], long[2], long[3]):
        assert loser not in kept


def test_quota_returns_a_population_ranked_best_first():
    """The historical contract -- a ranked result -- must be preserved."""
    individuals = [_peptide(3), _peptide(5), _peptide(3), _peptide(5)]
    scores = [0.2, 0.9, 0.5, 0.1]
    kept = apply_diversity_quota(individuals, scores, max_size=4, quota=1,
                                 key_function=_length_key)
    kept_scores = [scores[individuals.index(k)] for k in kept]
    assert kept_scores == sorted(kept_scores, reverse=True)


def test_quota_below_one_is_the_plain_top_by_score():
    """``quota=0`` disables the quota entirely."""
    individuals = [_peptide(3) for _ in range(5)]
    scores = [0.1, 0.9, 0.5, 0.7, 0.3]
    kept = apply_diversity_quota(individuals, scores, max_size=2, quota=0)
    assert kept == [individuals[1], individuals[3]]


def test_quota_refuses_misaligned_scores():
    """Aligned scores are a precondition, not a suggestion."""
    with pytest.raises(ValueError, match="aligned"):
        apply_diversity_quota([_peptide(3)], [0.1, 0.2], max_size=1, quota=1)


def test_quota_rejects_an_unknown_backfill_mode():
    """An unknown mode must fail loudly rather than pick a default."""
    with pytest.raises(ValueError, match="backfill"):
        apply_diversity_quota([_peptide(3)], [0.1], max_size=1, quota=1, backfill="magic")
    assert BACKFILL_MODES == ("score", "none", "round_robin")


# ---------------------------------------------------------------------------
# The under-filled case, which is the documented decision
# ---------------------------------------------------------------------------

def test_underfilled_pool_is_backfilled_by_score_by_default():
    """
    One group and a quota of 2 must not collapse the pool to 2 individuals.

    The documented default is to keep the pool at ``max_size`` and let some
    groups exceed quota, because a silent collapse from 10 to 2 is the nastier
    surprise.
    """
    individuals = [_peptide(3) for _ in range(10)]
    scores = [1.0 - 0.1 * i for i in range(10)]

    kept = apply_diversity_quota(individuals, scores, max_size=6, quota=2,
                                 key_function=_length_key)

    assert len(kept) == 6
    assert kept == individuals[:6], "the backfill must take the best remaining"


def test_underfilled_pool_can_be_left_short_on_purpose():
    """``backfill='none'`` makes the quota a hard constraint."""
    individuals = [_peptide(3) for _ in range(10)]
    scores = [1.0 - 0.1 * i for i in range(10)]

    kept = apply_diversity_quota(individuals, scores, max_size=6, quota=2,
                                 key_function=_length_key, backfill="none")

    assert len(kept) == 2
    assert kept == individuals[:2]


def test_round_robin_backfill_spreads_the_excess_over_the_groups():
    """Round-robin hands the extra slots out one group at a time."""
    group_a = [_peptide(3) for _ in range(4)]
    group_b = [_peptide(7) for _ in range(4)]
    individuals = group_a + group_b
    # Group A holds the four best scores, so a score backfill would take them all.
    scores = [0.99, 0.98, 0.97, 0.96, 0.50, 0.49, 0.48, 0.47]

    by_score = apply_diversity_quota(individuals, scores, max_size=6, quota=1,
                                     key_function=_length_key, backfill="score")
    round_robin = apply_diversity_quota(individuals, scores, max_size=6, quota=1,
                                        key_function=_length_key, backfill="round_robin")

    assert len(by_score) == len(round_robin) == 6
    assert sorted(len(m) for m in group_by_key(by_score, _length_key).values()) == [2, 4]
    assert sorted(len(m) for m in group_by_key(round_robin, _length_key).values()) == [3, 3]


def test_backfill_cannot_invent_individuals():
    """With fewer individuals than slots the result is simply shorter."""
    individuals = [_peptide(3) for _ in range(3)]
    kept = apply_diversity_quota(individuals, [0.3, 0.2, 0.1], max_size=10, quota=1,
                                 key_function=_length_key)
    assert len(kept) == 3


# ---------------------------------------------------------------------------
# Fitness sharing, the opt-in alternative
# ---------------------------------------------------------------------------

def test_shared_fitness_divides_by_the_niche_count():
    """A crowded group is demoted in proportion to its size."""
    individuals = [_peptide(3), _peptide(3), _peptide(3), _peptide(7)]
    shared = shared_fitness([0.9, 0.6, 0.3, 0.5], individuals, key_function=_length_key)
    assert shared == pytest.approx([0.3, 0.2, 0.1, 0.5])


def test_shared_fitness_alpha_zero_changes_nothing():
    """``alpha=0`` must be the identity."""
    individuals = [_peptide(3), _peptide(3)]
    assert shared_fitness([0.8, 0.4], individuals, alpha=0.0) == pytest.approx([0.8, 0.4])


def test_shared_fitness_leaves_non_positive_scores_alone(caplog):
    """Dividing a negative score by a niche count would reward crowding."""
    individuals = [_peptide(3), _peptide(3), _peptide(7)]
    with caplog.at_level("WARNING"):
        shared = shared_fitness([-1.0, 0.0, 0.4], individuals, key_function=_length_key)
    assert shared == pytest.approx([-1.0, 0.0, 0.4])
    assert any("non-positive" in record.getMessage() for record in caplog.records)


def test_shared_fitness_refuses_misaligned_scores():
    """Alignment is a precondition here too."""
    with pytest.raises(ValueError, match="aligned"):
        shared_fitness([0.1], [_peptide(3), _peptide(5)])


# ---------------------------------------------------------------------------
# The chemistry-aware keys
# ---------------------------------------------------------------------------

def test_scaffold_key_groups_molecules_by_murcko_framework():
    """Paracetamol and aspirin share a benzene framework; indole does not."""
    paracetamol = Molecule("CC(=O)Nc1ccc(O)cc1")
    aspirin = Molecule("O=C(O)c1ccccc1OC(C)=O")
    indole = Molecule("c1ccc2[nH]ccc2c1")

    assert scaffold_key(paracetamol) == scaffold_key(aspirin) == "c1ccccc1"
    assert scaffold_key(indole) != scaffold_key(paracetamol)


def test_scaffold_key_reads_the_cached_property():
    """The key must be the molecule's own cached scaffold, not a recomputation."""
    molecule = Molecule("CC(=O)Nc1ccc(O)cc1")
    assert scaffold_key(molecule) == molecule.scaffold
    molecule.set_state("c1ccc2[nH]ccc2c1")
    assert scaffold_key(molecule) == molecule.scaffold == "c1ccc2[nH]ccc2c1"


def test_acyclic_molecules_do_not_all_share_one_group():
    """
    An acyclic molecule has an empty Murcko scaffold, which must not merge them.

    Without the documented fallback every acyclic molecule would land in one
    group keyed by the empty string, and a quota of 2 would wipe out all but two
    of them.
    """
    butanol = Molecule("CCCCO")
    hexane = Molecule("CCCCCC")
    assert butanol.scaffold == "" or hexane.scaffold == ""
    assert scaffold_key(butanol) != scaffold_key(hexane)


def test_generic_scaffold_key_ignores_heteroatoms():
    """Benzene and pyridine share a framework topology but not a scaffold."""
    benzene_cored = Molecule("Cc1ccccc1N")
    pyridine_cored = Molecule("Cc1ccncc1")
    assert scaffold_key(benzene_cored) != scaffold_key(pyridine_cored)
    assert generic_scaffold_key(benzene_cored) == generic_scaffold_key(pyridine_cored)


def test_inchikey_keys_identify_structures_and_skeletons():
    """The full key is exact identity; the first block is connectivity only."""
    molecule = Molecule("CC(=O)Nc1ccc(O)cc1")
    assert inchikey_key(molecule) == molecule.inchikey
    assert inchikey_skeleton_key(molecule) == molecule.inchikey.split("-", 1)[0]
    assert len(str(inchikey_skeleton_key(molecule))) == 14


def test_ring_count_key_counts_rings():
    """A coarse but useful secondary axis."""
    assert ring_count_key(Molecule("CCCCO")) == 0
    assert ring_count_key(Molecule("c1ccccc1")) == 1
    assert ring_count_key(Molecule("c1ccc2[nH]ccc2c1")) == 2


def test_every_key_degrades_to_the_state_key_for_a_peptide():
    """A non-molecular individual has no scaffold, and must not raise."""
    peptide = _peptide(3)
    for key_function in MOLECULE_DIVERSITY_KEYS.values():
        assert key_function(peptide) == state_key(peptide)


def test_molecule_diversity_keys_registry_is_complete():
    """The string-keyed registry must publish every key in this module."""
    assert set(MOLECULE_DIVERSITY_KEYS) == {
        "scaffold", "generic_scaffold", "inchikey", "inchikey_skeleton", "ring_count"}
    assert MOLECULE_DIVERSITY_KEYS["scaffold"] is scaffold_key


# ---------------------------------------------------------------------------
# The quota as reached through the truncation step
# ---------------------------------------------------------------------------

def test_truncation_quota_caps_per_group_survivors():
    """The step must enforce the quota the same way the function does."""
    processor = RoundProcessor(rng=np.random.default_rng(SEED))
    individuals = [_peptide(3) for _ in range(5)] + [_peptide(7) for _ in range(5)]
    scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.35, 0.25, 0.15, 0.05]

    kept = processor._execute_truncation_step(
        individuals, max_size=4, scores=scores, diversity_quota=2,
        diversity_key=_length_key, diversity_backfill="none")

    assert {key: len(members) for key, members in group_by_key(kept, _length_key).items()} \
        == {3: 2, 7: 2}


def test_truncation_quota_composes_with_elite_size():
    """
    Elites come first and are exempt from the quota.

    Three individuals of group 3 hold the top three scores. With
    ``elite_size=3`` all three must survive even though the quota is 1, and the
    quota then applies to everyone else.
    """
    processor = RoundProcessor(rng=np.random.default_rng(SEED))
    group_a = [_peptide(3) for _ in range(4)]
    group_b = [_peptide(7) for _ in range(4)]
    individuals = group_a + group_b
    scores = [0.99, 0.98, 0.97, 0.10, 0.50, 0.40, 0.30, 0.20]

    kept = processor._execute_truncation_step(
        individuals, max_size=5, scores=scores, elite_size=3, diversity_quota=1,
        diversity_key=_length_key, diversity_backfill="round_robin")

    assert kept[:3] == group_a[:3], "the elites must be retained, quota or not"
    assert len(kept) == 5
    assert group_b[0] in kept, "the best of the other group must survive"


def test_truncation_quota_without_elites_still_diversifies():
    """With ``elite_size=0`` the quota alone must spread the survivors."""
    processor = RoundProcessor(rng=np.random.default_rng(SEED))
    individuals = [_peptide(3) for _ in range(4)] + [_peptide(7) for _ in range(4)]
    scores = [0.99, 0.98, 0.97, 0.96, 0.50, 0.40, 0.30, 0.20]

    plain = processor._execute_truncation_step(individuals, max_size=4, scores=scores)
    quota = processor._execute_truncation_step(
        individuals, max_size=4, scores=scores, diversity_quota=2,
        diversity_key=_length_key)

    assert count_distinct_keys(plain, _length_key) == 1
    assert count_distinct_keys(quota, _length_key) == 2


def test_truncation_default_is_byte_identical_to_the_scored_path():
    """``diversity_quota=0`` must reproduce the historical result exactly."""
    individuals = [_peptide(3) for _ in range(10)]
    scores = [0.1, 0.9, 0.5, 0.7, 0.3, 0.2, 0.8, 0.4, 0.6, 0.0]

    default = RoundProcessor(rng=np.random.default_rng(7))._execute_truncation_step(
        list(individuals), max_size=4, scores=list(scores))
    explicit = RoundProcessor(rng=np.random.default_rng(7))._execute_truncation_step(
        list(individuals), max_size=4, scores=list(scores), diversity_quota=0)
    assert [p.individual_id for p in default] == [p.individual_id for p in explicit]


def test_truncation_default_is_byte_identical_on_the_random_path():
    """The random fallback must consume the generator exactly as before."""
    individuals = [_peptide(3) for _ in range(10)]

    default_processor = RoundProcessor(rng=np.random.default_rng(7))
    default = default_processor._execute_truncation_step(
        list(individuals), max_size=4, scores=None)
    explicit_processor = RoundProcessor(rng=np.random.default_rng(7))
    explicit = explicit_processor._execute_truncation_step(
        list(individuals), max_size=4, scores=None, diversity_quota=0)

    assert [p.individual_id for p in default] == [p.individual_id for p in explicit]
    assert (default_processor.rng.bit_generator.state
            == explicit_processor.rng.bit_generator.state), \
        "the generator must be left in the same state"


def test_truncation_quota_with_misaligned_scores_warns_and_still_caps(caplog):
    """Without usable scores the quota falls back to list order, loudly."""
    processor = RoundProcessor(rng=np.random.default_rng(SEED))
    individuals = [_peptide(3) for _ in range(4)] + [_peptide(7) for _ in range(4)]

    with caplog.at_level("WARNING"):
        kept = processor._execute_truncation_step(
            individuals, max_size=4, scores=None, diversity_quota=2,
            diversity_key=_length_key, diversity_backfill="none")

    assert {key: len(members) for key, members in group_by_key(kept, _length_key).items()} \
        == {3: 2, 7: 2}
    assert kept[:2] == individuals[:2], "list order is the documented proxy"
    assert any("no usable" in record.getMessage() for record in caplog.records)


def test_truncation_below_the_cap_ignores_the_quota():
    """A pool under the cap comes back untouched whatever the quota says."""
    processor = RoundProcessor(rng=np.random.default_rng(SEED))
    individuals = [_peptide(3) for _ in range(3)]
    assert processor._execute_truncation_step(
        individuals, max_size=10, scores=None, diversity_quota=1,
        diversity_key=_length_key) is individuals


def test_truncation_quota_with_a_scaffold_key_on_molecules():
    """The molecular case, through the step, with the real scaffold key."""
    processor = RoundProcessor(rng=np.random.default_rng(SEED))
    molecules = [Molecule(smiles) for smiles in
                 ["CC(=O)Nc1ccc(O)cc1", "O=C(O)c1ccccc1OC(C)=O", "OC(=O)c1ccccc1O",
                  "c1ccc2[nH]ccc2c1", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"]]
    # The three benzene-cored molecules hold the top three scores.
    scores = [0.99, 0.98, 0.97, 0.50, 0.40]

    kept = processor._execute_truncation_step(
        molecules, max_size=3, scores=scores, diversity_quota=1,
        diversity_key=scaffold_key)

    assert len(kept) == 3
    assert count_distinct_keys(kept, scaffold_key) == 3
    assert kept[0] is molecules[0], "the best of the benzene group survives"


def test_population_diversity_reports_the_group_count():
    """The measurement helper used by a diversity study."""
    molecules = [Molecule(smiles) for smiles in MOLECULE_SEEDS]
    assert RoundProcessor.population_diversity(molecules, scaffold_key) == \
        len({scaffold_key(m) for m in molecules})
    assert RoundProcessor.population_diversity(molecules) == len(MOLECULE_SEEDS)


# ---------------------------------------------------------------------------
# The measured multi-generation comparison
# ---------------------------------------------------------------------------

def _similarity_score_step(df: pd.DataFrame) -> pd.DataFrame:
    """
    Evaluator step scoring each molecule by Tanimoto similarity to paracetamol.

    A rediscovery-style objective is used on purpose: it is deterministic, it is
    the standard way this kind of search is benchmarked, and it rewards one
    region of chemical space hard enough that score-only truncation really does
    collapse the pool, which is the phenomenon under test.

    Args:
        df (pd.DataFrame): The population DataFrame, carrying a 'smiles' column.

    Returns:
        pd.DataFrame: The same frame with a 'dummy_score' column.
    """
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    target = generator.GetFingerprint(Chem.MolFromSmiles("CC(=O)Nc1ccc(O)cc1"))

    def similarity(smiles: str) -> float:
        """
        Scores one SMILES string.

        Args:
            smiles (str): The SMILES to score.

        Returns:
            float: Tanimoto similarity in [0, 1]; 0.0 if it does not parse.
        """
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None:
            return 0.0
        return float(DataStructs.TanimotoSimilarity(target, generator.GetFingerprint(mol)))

    df['dummy_score'] = df['smiles'].apply(similarity)
    return df


def _rank_molecules(df: pd.DataFrame):
    """
    Ranker rebuilding Molecules from the scored frame, best first.

    Args:
        df (pd.DataFrame): The scored population frame.

    Returns:
        Tuple[list, list]: The ranked molecules and their aligned scores.
    """
    ranked = df.sort_values('dummy_score', ascending=False)
    molecules = [Molecule.from_dict(record) for record in ranked.to_dict('records')]
    return molecules, ranked['dummy_score'].tolist()


def _molecular_run(seed: int, quota: int, generations: int, max_size: int = 24):
    """
    Runs a molecular GA and records the scaffold count after every generation.

    The two arms differ **only** in the truncation step's quota arguments: same
    seed, same operators, same objective, same pool size.

    Args:
        seed (int): Seed of the single generator shared by every component.
        quota (int): The per-scaffold quota; 0 means plain score-only truncation.
        generations (int): How many rounds to run.
        max_size (int): The pool cap.

    Returns:
        Tuple[List[int], float]: Distinct scaffold count after each generation,
            and the best score reached in the final pool.
    """
    rng = np.random.default_rng(seed)
    processor = RoundProcessor(rng=rng)
    evaluator = Evaluator(evaluation_pipeline=[_similarity_score_step],
                          ranker_function=_rank_molecules)
    processor.add_pipeline_step(
        'mutation', processor._execute_elitist_mutation_step, 'Mutation',
        mutator=GraphMutator(graph_mutate, rng=rng), probability_of_application=1.0)
    processor.add_pipeline_step(
        'evaluation', processor._execute_evaluation_step, 'Evaluation',
        evaluator_instance=evaluator)
    truncation_params = {"max_size": max_size, "elite_size": 1}
    if quota:
        truncation_params.update(diversity_quota=quota, diversity_key=scaffold_key)
    processor.add_pipeline_step('truncation', processor._execute_truncation_step,
                                'Truncation', **truncation_params)

    pool = PoolManager(individual_cls=Molecule)
    for smiles in MOLECULE_SEEDS:
        pool.add_individual(Molecule(smiles))

    counts = []
    for generation in range(generations):
        pool, _ = processor.run_round(pool, round_name=f"G{generation + 1}")
        counts.append(RoundProcessor.population_diversity(
            pool.get_all_individuals(), scaffold_key))

    best = max(_similarity_score_step(
        pd.DataFrame({"smiles": [m.smiles for m in pool.get_all_individuals()]}
                     ))['dummy_score'])
    return counts, float(best)


def test_scaffold_diversity_collapses_without_the_quota_and_survives_with_it():
    """
    The measured justification for the whole feature.

    Two twelve-generation runs of the same molecular GA from the same seed, one
    with score-only truncation and one with ``diversity_quota=2`` over the
    Bemis-Murcko scaffold key. Measured distinct-scaffold counts per generation
    on this machine were::

        no quota : 7, 7, 2, 2, 4, 3, 2, 2, 2, 1, 1, 1
        quota=2  : 7, 10, 14, 16, 15, 16, 17, 17, 17, 16, 18, 17

    The pool starts from eight seeds; the score-only run collapses to two cores
    by generation 3 and to a **single** scaffold by generation 10, which is the
    premature convergence this feature exists to prevent, while the quota run
    climbs to and holds fourteen to eighteen. Both reach a best score of 1.0000
    -- the target is rediscovered either way -- so the diversity is not bought
    with optimisation power.

    The assertions below are deliberately slack enough not to pin exact RDKit
    output -- a final count strictly greater, and a mean at least twice as high
    -- while being far outside the range plain truncation reaches.
    """
    generations = 12
    plain_counts, plain_best = _molecular_run(SEED, quota=0, generations=generations)
    quota_counts, quota_best = _molecular_run(SEED, quota=2, generations=generations)

    assert len(plain_counts) == len(quota_counts) == generations

    # The collapse: the score-only run ends on very few cores.
    assert plain_counts[-1] <= 5, f"expected a collapse, measured {plain_counts}"
    # The quota sustains far more of them, every generation and on average.
    assert quota_counts[-1] > plain_counts[-1], \
        f"quota {quota_counts} did not beat plain {plain_counts}"
    assert np.mean(quota_counts[2:]) >= 2 * np.mean(plain_counts[2:]), \
        f"quota means: {np.mean(quota_counts[2:])} vs plain {np.mean(plain_counts[2:])}"
    assert min(quota_counts[2:]) > max(plain_counts[2:]), \
        "the two runs' scaffold counts should not even overlap after settling"

    # Diversity must not be bought by giving up on the objective.
    assert quota_best >= plain_best - 1e-9


def test_the_measured_diversity_comparison_is_reproducible():
    """The same seed must give the same scaffold trajectory."""
    first, _ = _molecular_run(SEED, quota=2, generations=4)
    second, _ = _molecular_run(SEED, quota=2, generations=4)
    assert first == second
