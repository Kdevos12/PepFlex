# -*- coding: utf-8 -*-

"""End-to-end tests for the round processor."""

import numpy as np
import pytest

from pepflex.core import Evaluator, RoundProcessor
from pepflex.molecule import (DecorateScaffold, GraphMutator, Molecule, canonical_smiles,
                              graph_mutate)
from pepflex.peptide import (Peptide, PeptideGenerator, PeptideMutator, PeptidePoolManager,
                             add_dummy_score_feature, add_length_feature,
                             rank_by_dummy_score_and_reconstruct)

SEED = 20261226
TARGET_SIZE = 20
MAX_SIZE = 15

#: Drug-like starting structures for the molecule-side tests: paracetamol,
#: ibuprofen, aspirin and biphenyl.
MOLECULE_SEEDS = [
    "CC(=O)Nc1ccc(O)cc1",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "O=C(O)c1ccccc1OC(C)=O",
    "c1ccc(-c2ccccc2)cc1",
]


def _deterministic_score(df):
    """
    Evaluator step: scores a peptide by its length, with no randomness.

    ``add_dummy_score_feature`` deliberately draws from the global numpy RNG, so
    it cannot be used to prove that a run is reproducible from a seed.

    Args:
        df (pd.DataFrame): The input DataFrame.

    Returns:
        pd.DataFrame: The DataFrame with a deterministic 'dummy_score' column.
    """
    df['dummy_score'] = df['smiles_sequence'].apply(len) / 100.0
    return df


def _build(seed: int = SEED, score_step=add_dummy_score_feature):
    """
    Builds a complete round processor over a seeded generator.

    Args:
        seed (int): Seed for every stochastic component.
        score_step (Callable): The evaluator step that adds 'dummy_score'.

    Returns:
        Tuple[RoundProcessor, PeptidePoolManager]: The processor and a starting pool.
    """
    rng = np.random.default_rng(seed)
    generator = PeptideGenerator(rng=rng)

    mutator = PeptideMutator(rng=rng)
    mutator.add_mutation_rule("inter_mutation", 0.6)
    mutator.add_mutation_rule("c_terminal_addition", 0.3)
    mutator.add_mutation_rule("segment_inversion", 0.2)

    evaluator = Evaluator(
        evaluation_pipeline=[add_length_feature, score_step],
        ranker_function=lambda df: rank_by_dummy_score_and_reconstruct(df, n_to_keep=50),
    )

    def generate(n):
        """
        Generates n new peptides.

        Args:
            n (int): How many peptides to generate.

        Returns:
            list: The new peptides.
        """
        return [Peptide(smiles_sequence=s, source_generation_params={"type": "generated"})
                for s in generator.generate_random_peptides(n, 4, 8)]

    processor = RoundProcessor(rng=rng)
    processor.set_generation_function(generate)
    processor.add_pipeline_step("mutation", processor._execute_mutation_step, "Mutation",
                                mutator=mutator, probability_of_application=0.8)
    processor.add_pipeline_step("crossover", processor._execute_crossover_step, "Crossover",
                                num_crossovers=4, crossover_probability_per_pair=0.9)
    processor.add_pipeline_step("evaluation", processor._execute_evaluation_step, "Evaluation",
                                evaluator_instance=evaluator)
    processor.add_pipeline_step("replenishment", processor._execute_replenishment_step,
                                "Replenishment", target_size=TARGET_SIZE)
    processor.add_pipeline_step("truncation", processor._execute_truncation_step, "Truncation",
                                max_size=MAX_SIZE)

    pool = PeptidePoolManager()
    for sequence in generator.generate_random_peptides(10, 4, 8):
        pool.add_peptide(Peptide(smiles_sequence=sequence,
                                 source_generation_params={"type": "initial"}))
    return processor, pool


def test_run_round_over_several_rounds_respects_the_pool_bounds():
    """
    A multi-round run must stay within the configured bounds.

    Replenishment lifts the pool to the target size and truncation caps it, so
    after each round the pool must hold at most ``MAX_SIZE`` individuals and, the
    target being above the cap, exactly ``MAX_SIZE``.
    """
    processor, pool = _build()

    for round_index in range(5):
        pool, logs = processor.run_round(pool, round_name=f"Round_{round_index + 1}")
        assert pool.get_pool_size() <= MAX_SIZE
        assert pool.get_pool_size() == MAX_SIZE
        assert not logs.empty
        assert set(logs.columns) == {"round_name", "stage", "timestamp",
                                     "pool_size_before", "pool_size_after", "details"}
        assert not any("Error" in stage for stage in logs["stage"])


def test_run_round_returns_the_same_manager_type():
    """The output pool must be a manager of the same class as the input."""
    processor, pool = _build()
    output, _ = processor.run_round(pool)
    assert type(output) is type(pool)
    assert all(isinstance(p, Peptide) for p in output.get_all_individuals())


def test_run_round_does_not_mutate_the_input_pool():
    """The input pool is deep-copied, so it must survive a round untouched."""
    processor, pool = _build()
    before_ids = set(pool.peptides)
    before_sequences = {p.peptide_id: list(p.smiles_sequence) for p in pool.get_all_peptides()}

    processor.run_round(pool)

    assert set(pool.peptides) == before_ids
    for peptide in pool.get_all_peptides():
        assert peptide.smiles_sequence == before_sequences[peptide.peptide_id]


def test_rounds_are_reproducible_under_a_seed():
    """Two runs from the same seed must give the same sequences."""
    def sequences_after_two_rounds(seed):
        processor, pool = _build(seed, score_step=_deterministic_score)
        for i in range(2):
            pool, _ = processor.run_round(pool, round_name=f"R{i}")
        return sorted(tuple(p.smiles_sequence) for p in pool.get_all_peptides())

    assert sequences_after_two_rounds(SEED) == sequences_after_two_rounds(SEED)


def test_replenishment_fills_an_undersized_pool():
    """A pool below the target size is topped up and the newcomers are marked."""
    processor, _ = _build()
    peptides = [Peptide(smiles_sequence=["NCC(=O)O"]) for _ in range(3)]
    result = processor._execute_replenishment_step(
        peptides, target_size=TARGET_SIZE, gen_func=processor.generation_function)
    assert len(result) == TARGET_SIZE
    newcomers = [p for p in result if p.source_generation_params.get("reason") == "replenishment"]
    assert len(newcomers) == TARGET_SIZE - 3


def test_replenishment_without_a_generation_function_is_skipped():
    """Without a generator the step must warn and pass the pool through."""
    processor = RoundProcessor(rng=np.random.default_rng(SEED))
    peptides = [Peptide(smiles_sequence=["NCC(=O)O"])]
    assert processor._execute_replenishment_step(peptides, 10, None) == peptides


def test_truncation_keeps_the_best_scores():
    """With scores aligned to the pool, the highest scores survive."""
    processor = RoundProcessor(rng=np.random.default_rng(SEED))
    peptides = [Peptide(smiles_sequence=["NCC(=O)O"]) for _ in range(5)]
    scores = [0.1, 0.9, 0.5, 0.7, 0.3]
    kept = processor._execute_truncation_step(peptides, max_size=2, scores=scores)
    assert kept == [peptides[1], peptides[3]]


def test_truncation_without_scores_is_random_but_bounded():
    """Without scores the survivors are drawn from the processor's generator."""
    peptides = [Peptide(smiles_sequence=["NCC(=O)O"]) for _ in range(10)]
    first = RoundProcessor(rng=np.random.default_rng(1))._execute_truncation_step(
        list(peptides), max_size=4, scores=None)
    second = RoundProcessor(rng=np.random.default_rng(1))._execute_truncation_step(
        list(peptides), max_size=4, scores=None)
    assert len(first) == 4
    assert [p.peptide_id for p in first] == [p.peptide_id for p in second]


def test_truncation_below_the_cap_is_a_no_op():
    """A pool already under the cap must come back untouched."""
    processor = RoundProcessor(rng=np.random.default_rng(SEED))
    peptides = [Peptide(smiles_sequence=["NCC(=O)O"]) for _ in range(3)]
    assert processor._execute_truncation_step(peptides, max_size=10, scores=None) == peptides


def test_crossover_step_appends_children():
    """A successful crossover adds children and records their parents."""
    processor = RoundProcessor(rng=np.random.default_rng(SEED))
    parents = [Peptide(smiles_sequence=["NCC(=O)O"] * 4) for _ in range(4)]
    result = processor._execute_crossover_step(
        parents, num_crossovers=2, crossover_probability_per_pair=1.0)
    assert len(result) > len(parents)
    children = result[len(parents):]
    for child in children:
        assert child.source_generation_params["type"] == "crossover"
        assert len(child.history) >= 1


def test_crossover_step_needs_two_parents():
    """Fewer than two individuals cannot be recombined."""
    processor = RoundProcessor(rng=np.random.default_rng(SEED))
    single = [Peptide(smiles_sequence=["NCC(=O)O"])]
    assert processor._execute_crossover_step(single, 3, 1.0) == single


def test_mutation_step_replaces_only_changed_individuals(gly):
    """Unchanged individuals must be passed through as the very same object."""
    processor = RoundProcessor(rng=np.random.default_rng(SEED))
    mutator = PeptideMutator(rng=np.random.default_rng(SEED))
    mutator.add_mutation_rule("c_terminal_addition", 1.0)

    originals = [Peptide(smiles_sequence=[gly, gly]) for _ in range(5)]
    result = processor._execute_mutation_step(originals, mutator=mutator,
                                              probability_of_application=1.0)
    assert len(result) == len(originals)
    for original, mutated in zip(originals, result):
        assert mutated is not original
        assert len(mutated.smiles_sequence) == 3
        assert mutated.length == 3
        assert any(e["type"] == "round_mutation" for e in mutated.history)

    unchanged = processor._execute_mutation_step(originals, mutator=mutator,
                                                 probability_of_application=0.0)
    assert all(a is b for a, b in zip(originals, unchanged))


def test_a_failing_step_is_logged_and_the_round_continues():
    """An exception inside a step must be recorded, not propagated."""
    processor = RoundProcessor(rng=np.random.default_rng(SEED))

    def explode(individuals):
        raise RuntimeError("boom")

    processor.add_pipeline_step("custom", explode, "Explode")
    pool = PeptidePoolManager()
    pool.add_peptide(Peptide(smiles_sequence=["NCC(=O)O"]))

    output, logs = processor.run_round(pool)
    assert output.get_pool_size() == 1
    assert any("Error" in stage for stage in logs["stage"])


def test_add_pipeline_step_rejects_non_callables():
    """A non-callable step must be refused at configuration time."""
    with pytest.raises(TypeError):
        RoundProcessor().add_pipeline_step("custom", "not callable", "Bad")


def test_set_generation_function_rejects_non_callables():
    """A non-callable generation function must be refused."""
    with pytest.raises(TypeError):
        RoundProcessor().set_generation_function("not callable")


# ---------------------------------------------------------------------------
# Elitism: the elitist mutation step and elite retention in truncation
# ---------------------------------------------------------------------------

class _ProductiveMutator:
    """
    A mutator that always changes the state, used to count children exactly.

    It appends one glycine residue to a peptide state, so the child state never
    equals the parent state.
    """

    def __init__(self, residue):
        """
        Args:
            residue (str): The residue SMILES appended to every parent state.
        """
        self.residue = residue

    def apply_mutations(self, state):
        """
        Args:
            state (list): The parent's residue SMILES.

        Returns:
            list: The parent's residues plus one more.
        """
        return list(state) + [self.residue]


class _UnproductiveMutator:
    """
    A mutator that never changes anything, the no-op contract of the adapter.

    ``Mutator.apply_mutations`` returns its input unchanged when the operator
    produced no child, which is an ordinary outcome for graph chemistry. The
    elitist step must add nothing at all in that case.
    """

    calls = 0

    def apply_mutations(self, state):
        """
        Args:
            state: The parent's state.

        Returns:
            The very same state object, unchanged.
        """
        type(self).calls += 1
        return state


def test_elitist_mutation_step_keeps_parents_and_adds_children(gly):
    """The parents stay in the pool and each contributes one child."""
    processor = RoundProcessor(rng=np.random.default_rng(SEED))
    parents = [Peptide(smiles_sequence=[gly, gly]) for _ in range(5)]

    result = processor._execute_elitist_mutation_step(
        parents, mutator=_ProductiveMutator(gly), probability_of_application=1.0)

    assert len(result) == 2 * len(parents)
    assert result[0::2] == parents
    assert [p is q for p, q in zip(result[0::2], parents)] == [True] * len(parents)
    children = result[1::2]
    assert all(len(child.smiles_sequence) == 3 for child in children)
    assert all(len(parent.smiles_sequence) == 2 for parent in parents)


def test_elitist_mutation_step_with_zero_probability_adds_nothing(gly):
    """With the probability at zero the pool comes back as the same objects."""
    processor = RoundProcessor(rng=np.random.default_rng(SEED))
    parents = [Peptide(smiles_sequence=[gly, gly]) for _ in range(5)]

    result = processor._execute_elitist_mutation_step(
        parents, mutator=_ProductiveMutator(gly), probability_of_application=0.0)

    assert len(result) == len(parents)
    assert all(a is b for a, b in zip(result, parents))


def test_elitist_mutation_step_adds_no_duplicate_for_an_unproductive_mutator(gly):
    """
    An operator that returns the state unchanged must not double the pool.

    Without this, an unproductive operator -- the normal outcome for 30-60% of
    graph edits -- would silently duplicate every individual every round.
    """
    processor = RoundProcessor(rng=np.random.default_rng(SEED))
    parents = [Peptide(smiles_sequence=[gly, gly]) for _ in range(6)]
    mutator = _UnproductiveMutator()
    _UnproductiveMutator.calls = 0

    result = processor._execute_elitist_mutation_step(
        parents, mutator=mutator, probability_of_application=1.0)

    assert _UnproductiveMutator.calls == len(parents), "the mutator was not consulted"
    assert len(result) == len(parents)
    assert all(a is b for a, b in zip(result, parents))
    assert len({individual.individual_id for individual in result}) == len(parents)


def test_elitist_mutation_children_carry_lineage_and_new_ids(gly):
    """Each child is a new individual pointing back at its parent."""
    processor = RoundProcessor(rng=np.random.default_rng(SEED))
    parents = [Peptide(smiles_sequence=[gly, gly]) for _ in range(4)]
    parent_histories = [list(parent.history) for parent in parents]

    result = processor._execute_elitist_mutation_step(
        parents, mutator=_ProductiveMutator(gly), probability_of_application=1.0)

    for parent, child in zip(result[0::2], result[1::2]):
        assert child.individual_id != parent.individual_id
        assert child.source_generation_params["type"] == "mutation"
        assert child.source_generation_params["parent_id"] == parent.individual_id
        assert child.source_generation_params["mutator_applied"] == "_ProductiveMutator"
        entries = [e for e in child.history if e["type"] == "round_mutation"]
        assert len(entries) == 1
        assert entries[0]["details"]["parent_id"] == parent.individual_id
        assert entries[0]["details"]["mutator_applied"] == "_ProductiveMutator"

    # The parents were not touched: neither their state nor their history.
    assert all(len(parent.smiles_sequence) == 2 for parent in parents)
    assert [list(parent.history) for parent in parents] == parent_histories
    assert len({individual.individual_id for individual in result}) == len(result)


def test_the_plain_mutation_step_still_replaces_the_parent(gly):
    """
    Pins the historical behaviour of ``_execute_mutation_step``.

    It *replaces* each parent with its mutant: the pool size never changes and
    the parent is gone. That is destructive in a molecular run, which is why
    ``_execute_elitist_mutation_step`` exists -- but user configurations depend
    on it, so a future refactor must not quietly "fix" it here.
    """
    processor = RoundProcessor(rng=np.random.default_rng(SEED))
    parents = [Peptide(smiles_sequence=[gly, gly]) for _ in range(5)]
    parent_ids = {parent.individual_id for parent in parents}

    result = processor._execute_mutation_step(
        parents, mutator=_ProductiveMutator(gly), probability_of_application=1.0)

    assert len(result) == len(parents), "the plain step must not grow the pool"
    assert all(len(individual.smiles_sequence) == 3 for individual in result)
    assert not any(len(individual.smiles_sequence) == 2 for individual in result), (
        "no parent state survived the plain mutation step")
    # The replacement keeps the parent's identifier -- it is a deep copy with a
    # new state, not a new individual.
    assert {individual.individual_id for individual in result} == parent_ids


def test_truncation_elite_size_retains_the_top_scorers():
    """With aligned scores the elites are the top scorers, as promised."""
    processor = RoundProcessor(rng=np.random.default_rng(SEED))
    peptides = [Peptide(smiles_sequence=["NCC(=O)O"]) for _ in range(6)]
    scores = [0.1, 0.9, 0.5, 0.7, 0.3, 0.2]

    kept = processor._execute_truncation_step(peptides, max_size=3, scores=scores,
                                              elite_size=2)

    assert kept == [peptides[1], peptides[3], peptides[2]]
    assert peptides[1] in kept and peptides[3] in kept


def test_truncation_with_elite_size_zero_is_identical_to_today():
    """``elite_size=0`` must reproduce the historical result exactly."""
    peptides = [Peptide(smiles_sequence=["NCC(=O)O"]) for _ in range(10)]
    scores = [0.1, 0.9, 0.5, 0.7, 0.3, 0.2, 0.8, 0.4, 0.6, 0.0]

    scored_default = RoundProcessor(rng=np.random.default_rng(7))._execute_truncation_step(
        list(peptides), max_size=4, scores=list(scores))
    scored_explicit = RoundProcessor(rng=np.random.default_rng(7))._execute_truncation_step(
        list(peptides), max_size=4, scores=list(scores), elite_size=0)
    assert scored_default == scored_explicit

    random_default = RoundProcessor(rng=np.random.default_rng(7))._execute_truncation_step(
        list(peptides), max_size=4, scores=None)
    random_explicit = RoundProcessor(rng=np.random.default_rng(7))._execute_truncation_step(
        list(peptides), max_size=4, scores=None, elite_size=0)
    assert ([p.individual_id for p in random_default]
            == [p.individual_id for p in random_explicit])


def test_truncation_with_misaligned_scores_warns_and_keeps_the_elite(caplog):
    """
    The degraded path must be loud, and must not cull the head of the list.

    Scores shorter than the population is exactly the situation a replenishment
    step placed after the evaluation creates. ``elite_size=0`` would reduce
    truncation to a random cull; with ``elite_size`` the first individuals --
    the ranked best, as the evaluation step leaves them -- survive, and the
    mismatch is named in the log.
    """
    processor = RoundProcessor(rng=np.random.default_rng(SEED))
    peptides = [Peptide(smiles_sequence=["NCC(=O)O"]) for _ in range(10)]
    scores = [0.9, 0.8, 0.7]  # three scores for ten individuals

    with caplog.at_level("WARNING"):
        kept = processor._execute_truncation_step(peptides, max_size=5, scores=scores,
                                                  elite_size=2)

    assert len(kept) == 5
    assert kept[:2] == peptides[:2], "the elites were not retained unconditionally"
    assert len({p.individual_id for p in kept}) == 5
    warnings = " ".join(record.getMessage() for record in caplog.records
                        if record.levelname == "WARNING")
    assert "3 scores for 10 individuals" in warnings


def test_truncation_without_any_scores_still_keeps_the_elite(caplog):
    """No evaluation step at all is the other misaligned case."""
    processor = RoundProcessor(rng=np.random.default_rng(SEED))
    peptides = [Peptide(smiles_sequence=["NCC(=O)O"]) for _ in range(8)]

    with caplog.at_level("WARNING"):
        kept = processor._execute_truncation_step(peptides, max_size=4, scores=None,
                                                  elite_size=1)

    assert len(kept) == 4
    assert kept[0] is peptides[0]
    assert any("0 scores for 8 individuals" in r.getMessage()
               for r in caplog.records if r.levelname == "WARNING")


def test_truncation_elite_size_above_max_size_is_clamped(caplog):
    """Asking for more elites than slots keeps ``max_size`` of them, with a warning."""
    processor = RoundProcessor(rng=np.random.default_rng(SEED))
    peptides = [Peptide(smiles_sequence=["NCC(=O)O"]) for _ in range(6)]

    with caplog.at_level("WARNING"):
        kept = processor._execute_truncation_step(peptides, max_size=2, scores=None,
                                                  elite_size=5)

    assert kept == peptides[:2]
    assert any("exceeds max_size" in r.getMessage()
               for r in caplog.records if r.levelname == "WARNING")


def test_truncation_below_the_cap_ignores_elite_size():
    """A pool under the cap is returned untouched whatever ``elite_size`` says."""
    processor = RoundProcessor(rng=np.random.default_rng(SEED))
    peptides = [Peptide(smiles_sequence=["NCC(=O)O"]) for _ in range(3)]
    assert processor._execute_truncation_step(
        peptides, max_size=10, scores=None, elite_size=5) is peptides


# ---------------------------------------------------------------------------
# The elitist step against real operator classes, passed directly
# ---------------------------------------------------------------------------

def _elitist_molecule_children(mutator, smiles_list, seed=SEED):
    """
    Runs the elitist step once over a pool of molecules.

    Args:
        mutator: The operator instance, handed to the step with no wrapper.
        smiles_list (list): The parents' SMILES.
        seed (int): Seed of the processor's generator.

    Returns:
        Tuple[list, list, list]: The parents, the step's result, and the subset
            of the result that is new (the children).
    """
    processor = RoundProcessor(rng=np.random.default_rng(seed))
    parents = [Molecule(s) for s in smiles_list]
    parent_ids = {parent.individual_id for parent in parents}
    result = processor._execute_elitist_mutation_step(
        parents, mutator=mutator, probability_of_application=1.0)
    children = [m for m in result if m.individual_id not in parent_ids]
    return parents, result, children


def test_elitist_mutation_step_works_with_a_graph_operator_class(rng):
    """A ``GraphMutator`` instance is accepted directly, with no wrapper."""
    mutator = GraphMutator(graph_mutate, rng=rng)
    parents, result, children = _elitist_molecule_children(mutator, MOLECULE_SEEDS)

    assert all(parent in result for parent in parents)
    assert len(result) == len(parents) + len(children)
    assert children, "graph_mutate produced no child at all over the whole pool"
    for child in children:
        assert isinstance(child, Molecule)
        assert child.is_valid, f"invalid child: {child.smiles!r}"
        assert child.smiles not in {parent.smiles for parent in parents}
        assert child.source_generation_params["parent_id"] in {
            parent.individual_id for parent in parents}
    assert [parent.smiles for parent in parents] == [
        canonical_smiles(s) for s in MOLECULE_SEEDS], "a parent was mutated in place"


def test_elitist_mutation_step_works_with_a_scaffold_operator_class(rng):
    """A ``DecorateScaffold`` instance is accepted directly, with no wrapper."""
    mutator = DecorateScaffold(rng=rng)
    parents, result, children = _elitist_molecule_children(mutator, MOLECULE_SEEDS)

    assert all(parent in result for parent in parents)
    assert children, "decorate_scaffold produced no child at all over the whole pool"
    for child in children:
        assert isinstance(child, Molecule)
        assert child.is_valid, f"invalid child: {child.smiles!r}"
        assert any(entry["type"] == "round_mutation" for entry in child.history)


# ---------------------------------------------------------------------------
# Diversity-aware truncation, reached through a full round
# ---------------------------------------------------------------------------

def test_a_full_round_with_a_diversity_quota_stays_within_bounds():
    """
    The quota must not break the pool-size contract of a configured round.

    ``tests/test_diversity.py`` covers the quota's semantics; this is the
    integration check that a round configured with one still replenishes to the
    target and truncates to the cap.
    """
    from pepflex.core.diversity import count_distinct_keys

    processor, pool = _build(score_step=_deterministic_score)
    processor.round_pipeline[-1]['params'].update(diversity_quota=2, elite_size=1)

    for round_index in range(4):
        pool, logs = processor.run_round(pool, round_name=f"Q{round_index + 1}")
        assert pool.get_pool_size() == MAX_SIZE
        assert not any("Error" in stage for stage in logs["stage"])

    assert count_distinct_keys(pool.get_all_individuals()) >= 1


def test_a_round_with_a_quota_of_one_keeps_no_duplicate_state():
    """
    ``diversity_quota=1`` over the default key is a deduplication pass.

    With ``backfill='none'`` no group may exceed one member, so the surviving
    pool holds no two individuals with the same evolvable state.
    """
    processor, pool = _build(score_step=_deterministic_score)
    processor.round_pipeline[-1]['params'].update(
        diversity_quota=1, diversity_backfill="none")

    pool, _ = processor.run_round(pool, round_name="Dedup")
    states = [tuple(p.get_state()) for p in pool.get_all_individuals()]
    assert len(states) == len(set(states))


def test_a_round_without_a_quota_is_unchanged():
    """
    The default must leave a configured round bit-for-bit as it was.

    Two runs from the same seed, one built before this feature existed in spirit
    -- no quota arguments at all -- and one passing the new defaults
    explicitly, must produce the same population.
    """
    def states_after_two_rounds(explicit):
        """
        Runs two rounds and returns the resulting states.

        Args:
            explicit (bool): Whether to pass the new arguments at their defaults.

        Returns:
            list: The sorted residue-SMILES tuples.
        """
        processor, pool = _build(score_step=_deterministic_score)
        if explicit:
            processor.round_pipeline[-1]['params'].update(
                diversity_quota=0, diversity_key=None, diversity_backfill="score")
        for index in range(2):
            pool, _ = processor.run_round(pool, round_name=f"R{index}")
        return sorted(tuple(p.get_state()) for p in pool.get_all_individuals())

    assert states_after_two_rounds(False) == states_after_two_rounds(True)


def test_population_diversity_is_available_on_the_processor():
    """The measurement helper must be reachable without importing the module."""
    processor, pool = _build()
    pool, _ = processor.run_round(pool)
    individuals = pool.get_all_individuals()
    assert processor.population_diversity(individuals) == \
        len({tuple(p.get_state()) for p in individuals})


# ---------------------------------------------------------------------------
# The round counter and the cumulative logs the checkpoint relies on
# ---------------------------------------------------------------------------

def test_the_round_counter_starts_at_zero_and_counts_rounds():
    """A fresh processor has run nothing."""
    processor, pool = _build()
    assert processor.round_counter == 0
    assert processor.round_logs == []
    for index in range(3):
        pool, _ = processor.run_round(pool, round_name=f"R{index + 1}")
    assert processor.round_counter == 3


def test_the_returned_round_logs_keep_their_historical_columns():
    """
    The cumulative log carries an extra column; the returned frame must not.

    Changing the returned DataFrame's columns would break every existing user
    who reads them positionally, so ``round_index`` is added only to the
    accumulated copy.
    """
    processor, pool = _build()
    _, logs = processor.run_round(pool)
    assert set(logs.columns) == {"round_name", "stage", "timestamp",
                                 "pool_size_before", "pool_size_after", "details"}
    assert "round_index" in processor.get_round_logs().columns


def test_a_processor_exposes_the_checkpoint_methods():
    """The convenience wrappers must exist on the processor itself."""
    processor, _ = _build()
    assert callable(processor.save_checkpoint)
    assert callable(processor.load_checkpoint)
    assert callable(processor.get_round_logs)
