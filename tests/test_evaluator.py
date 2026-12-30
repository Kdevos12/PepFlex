# -*- coding: utf-8 -*-

"""Tests for the Evaluator, in particular its disk behaviour."""

import os

import pandas as pd
import pytest

from pepflex.core import Evaluator
from pepflex.peptide import (Peptide, add_dummy_score_feature, add_length_feature,
                             filter_by_length_in_df, rank_by_dummy_score_and_reconstruct)


@pytest.fixture
def peptides(tripeptide_smiles):
    """
    Returns five identical three-residue peptides.

    Returns:
        list: The peptides to evaluate.
    """
    return [Peptide(smiles_sequence=list(tripeptide_smiles)) for _ in range(5)]


def _evaluator(**kwargs) -> Evaluator:
    """
    Builds an evaluator over the demo pipeline.

    Args:
        **kwargs: Extra constructor arguments, such as ``save_intermediate``.

    Returns:
        Evaluator: The configured evaluator.
    """
    return Evaluator(
        evaluation_pipeline=[add_length_feature, add_dummy_score_feature],
        ranker_function=lambda df: rank_by_dummy_score_and_reconstruct(df, n_to_keep=3),
        **kwargs,
    )


def test_evaluator_writes_nothing_by_default(tmp_path, peptides, monkeypatch):
    """Default behaviour must write nothing at all to disk."""
    monkeypatch.chdir(tmp_path)
    ranked, scores = _evaluator().evaluate(peptides, round_identifier="R1")
    assert len(ranked) == 3
    assert scores is not None and len(scores) == 3
    assert os.listdir(tmp_path) == []


def test_evaluator_writes_when_asked(tmp_path, peptides, monkeypatch):
    """With save_intermediate, one CSV per step plus E0 must appear."""
    monkeypatch.chdir(tmp_path)
    _evaluator(save_intermediate=True).evaluate(peptides, round_identifier="R1")
    written = sorted(os.listdir(tmp_path))
    assert len(written) == 3
    assert all(name.startswith("eval_log") and name.endswith(".csv") for name in written)
    assert any("E0_Initial_Conversion" in name for name in written)
    assert all("round_R1" in name for name in written)


def test_evaluator_honours_the_output_directory(tmp_path, peptides, monkeypatch):
    """The CSVs must land in output_dir, which is created if needed."""
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "logs" / "run1"
    _evaluator(save_intermediate=True, output_dir=str(target)).evaluate(peptides)
    assert target.is_dir()
    assert len(os.listdir(target)) == 3
    assert os.listdir(tmp_path) == ["logs"]


def test_filenames_are_reproducible_across_processes(tmp_path, peptides, monkeypatch):
    """
    The digest in the filename must be stable.

    Python's builtin ``hash`` is randomized per process by PYTHONHASHSEED, which
    made the old filenames irreproducible; a truncated SHA-256 is not.
    """
    first_dir = tmp_path / "a"
    second_dir = tmp_path / "b"
    monkeypatch.chdir(tmp_path)

    df = pd.DataFrame({"x": [1, 2, 3], "smiles_sequence": [["A"], ["B"], ["C"]]})
    for target in (first_dir, second_dir):
        evaluator = _evaluator(save_intermediate=True, output_dir=str(target))
        evaluator._save_dataframe(df, "step", "R1")

    assert sorted(os.listdir(first_dir)) == sorted(os.listdir(second_dir))
    assert "hash_" in os.listdir(first_dir)[0]


def test_digest_depends_on_the_content(tmp_path):
    """Different frames must not collide on the same filename."""
    evaluator = _evaluator(save_intermediate=True, output_dir=str(tmp_path))
    evaluator._save_dataframe(pd.DataFrame({"x": [1]}), "step", "R1")
    evaluator._save_dataframe(pd.DataFrame({"x": [2]}), "step", "R1")
    assert len(os.listdir(tmp_path)) == 2


def test_save_returns_none_when_disabled(tmp_path):
    """The private saver must report that it wrote nothing."""
    evaluator = _evaluator(output_dir=str(tmp_path))
    assert evaluator._save_dataframe(pd.DataFrame({"x": [1]}), "step") is None
    assert os.listdir(tmp_path) == []


def test_failing_step_returns_empty_results(peptides):
    """A raising pipeline step is caught and yields no ranked individuals."""
    def explode(df):
        raise RuntimeError("boom")

    evaluator = Evaluator(evaluation_pipeline=[explode],
                          ranker_function=rank_by_dummy_score_and_reconstruct)
    ranked, scores = evaluator.evaluate(peptides)
    assert ranked == []
    assert scores is None


def test_pipeline_steps_are_applied_in_order(peptides):
    """The filter must see the column the previous step added."""
    evaluator = Evaluator(
        evaluation_pipeline=[add_length_feature,
                             lambda df: filter_by_length_in_df(df, min_len=10),
                             add_dummy_score_feature],
        ranker_function=rank_by_dummy_score_and_reconstruct,
    )
    ranked, _ = evaluator.evaluate(peptides)
    assert ranked == []


# --------------------------------------------------------------------------
# Oracle cache integration
# --------------------------------------------------------------------------

import logging  # noqa: E402

import numpy as np  # noqa: E402

from oracle_helpers import CountingOracle, ordinal_oracle  # noqa: E402
from pepflex import Molecule  # noqa: E402
from pepflex.core import RoundProcessor  # noqa: E402
from pepflex.core.cache import ScoreCache, attribute_key, oracle_fingerprint  # noqa: E402
from pepflex.core.scoring import scoring_step  # noqa: E402

START_SMILES = ["CCO", "c1ccccc1", "CCN", "CC(=O)O", "CCCCO", "c1ccncc1"]


def _rank_by_score(df):
    """
    Ranks a molecule frame by its score column, best first.

    Args:
        df (pandas.DataFrame): The scored population.

    Returns:
        tuple: The ranked molecules and their scores, aligned.
    """
    if df is None or df.empty:
        return [], None
    ordered = df.sort_values("score", ascending=False, kind="mergesort")
    individuals = [Molecule.from_dict(row) for row in ordered.to_dict("records")]
    return individuals, ordered["score"].tolist()


def _molecule_frame(smiles):
    """
    Builds a molecule population frame the way the E0 step would.

    Args:
        smiles (list): The SMILES to use.

    Returns:
        pandas.DataFrame: The frame.
    """
    return pd.DataFrame([Molecule(item).to_dict() for item in smiles])


def test_evaluator_without_a_cache_touches_nothing(peptides):
    """The default must stay exactly what it was: no cache, no statistics."""
    evaluator = _evaluator()
    assert evaluator.cache is None
    assert evaluator.cache_stats is None
    ranked, scores = evaluator.evaluate(peptides)
    assert len(ranked) == 3 and scores is not None


def test_evaluator_reports_the_cache_statistics():
    """The evaluator owns the lifecycle, so the hit rate must reach the log."""
    cache = ScoreCache(key_function=attribute_key("inchikey"))
    evaluator = Evaluator(
        evaluation_pipeline=[scoring_step(ordinal_oracle, "smiles",
                                          key_column="inchikey", cache=cache)],
        ranker_function=_rank_by_score,
        cache=cache)
    molecules = [Molecule(item) for item in START_SMILES]

    evaluator.evaluate(molecules, round_identifier="R1")
    assert evaluator.cache_stats.misses == len(START_SMILES)

    evaluator.evaluate(molecules, round_identifier="R2")
    assert evaluator.cache_stats.hits == len(START_SMILES)
    assert evaluator.cache_stats.hit_rate == 0.5


def test_evaluator_autosaves_the_cache(tmp_path):
    """An interrupted overnight run must keep the docking scores it paid for."""
    path = str(tmp_path / "oracle.json")
    cache = ScoreCache(key_function=attribute_key("inchikey"),
                       oracle_id=oracle_fingerprint(ordinal_oracle), path=path)
    evaluator = Evaluator(
        evaluation_pipeline=[scoring_step(ordinal_oracle, "smiles",
                                          key_column="inchikey", cache=cache)],
        ranker_function=_rank_by_score,
        cache=cache, cache_autosave=True)

    evaluator.evaluate([Molecule(item) for item in START_SMILES])

    assert os.path.exists(path)
    reloaded = ScoreCache.from_file(path, oracle_id=oracle_fingerprint(ordinal_oracle))
    assert len(reloaded) == len(START_SMILES)


def test_autosave_without_a_path_warns_instead_of_failing(caplog):
    """A misconfiguration must be reported, not silently do nothing."""
    with caplog.at_level(logging.WARNING):
        Evaluator(evaluation_pipeline=[], ranker_function=_rank_by_score,
                  cache=ScoreCache(), cache_autosave=True)
    assert "has no path" in caplog.text


def test_a_failing_flush_does_not_take_the_run_down(tmp_path, caplog):
    """The scores are still in memory and still correct, so the round continues."""
    cache = ScoreCache(key_function=attribute_key("inchikey"))
    cache.path = str(tmp_path / "unwritable" / "cache.json")
    cache.put("KEY", object())  # cannot be serialized to JSON
    evaluator = Evaluator(evaluation_pipeline=[],
                          ranker_function=lambda df: ([Molecule("CCO")], [1.0]),
                          cache=cache, cache_autosave=True)

    with caplog.at_level(logging.ERROR):
        ranked, _ = evaluator.evaluate([Molecule("CCO")])
    assert "could not flush the score cache" in caplog.text
    assert len(ranked) == 1


# --------------------------------------------------------------------------
# Multi-generation end to end
# --------------------------------------------------------------------------

def _run_generations(cache, oracle, n_generations=4, seed=20261226):
    """
    Runs several rounds of a molecular GA and returns the final ranking.

    The mutation step is the elitist one, so each round roughly doubles the pool
    before truncation cuts it back -- which is precisely the regime that
    rediscovers structures, and therefore the regime the cache exists for.

    Args:
        cache (Optional[ScoreCache]): The oracle cache, or None.
        oracle (Callable): The scoring function.
        n_generations (int): How many rounds to run.
        seed (int): Seed for the round processor's generator.

    Returns:
        tuple: The final ``(smiles_list, scores)``.
    """
    from pepflex.core import PoolManager
    from pepflex.molecule import GraphMutator, graph_mutate

    rng = np.random.default_rng(seed)
    pool = PoolManager(individual_cls=Molecule)
    for item in START_SMILES:
        pool.add_individual(Molecule(item))

    evaluator = Evaluator(
        evaluation_pipeline=[scoring_step(oracle, "smiles", key_column="inchikey",
                                          cache=cache)],
        ranker_function=_rank_by_score,
        cache=cache)

    processor = RoundProcessor(rng=rng)
    processor.add_pipeline_step(
        'mutation', processor._execute_elitist_mutation_step, 'Mutate',
        mutator=GraphMutator(graph_mutate, rng=rng), probability_of_application=1.0)
    processor.add_pipeline_step(
        'evaluation', processor._execute_evaluation_step, 'Evaluate',
        evaluator_instance=evaluator)
    processor.add_pipeline_step(
        'truncation', processor._execute_truncation_step, 'Truncate',
        max_size=len(START_SMILES))

    for generation in range(n_generations):
        pool, _ = processor.run_round(pool, round_name=f"G{generation}")

    final = sorted(individual.get_state() for individual in pool.get_all_individuals())
    return final


def test_a_multi_generation_run_hits_the_cache_and_matches_the_uncached_run():
    """
    The end-to-end proof: the cache changes the cost, never the answer.

    Four generations of elitist mutation over six starting structures, with the
    cached run and the uncached run seeded identically.
    """
    uncached_oracle = CountingOracle()
    uncached = _run_generations(None, uncached_oracle)

    cache = ScoreCache(key_function=attribute_key("inchikey"))
    cached_oracle = CountingOracle()
    cached = _run_generations(cache, cached_oracle)

    assert cached == uncached
    assert cache.stats.hit_rate > 0.2, (
        f"hit rate {cache.stats.hit_rate:.1%} is not meaningfully above zero; "
        "the cache is not earning its keep in this regime")
    assert cache.stats.hits > 0
    assert cached_oracle.n_calls < uncached_oracle.n_calls
    assert cached_oracle.n_calls == len(cached_oracle.distinct_inputs)


def test_the_oracle_is_called_once_per_distinct_structure_over_a_whole_run():
    """
    Across every generation, each distinct structure costs exactly one call.

    This is the property that makes a docking objective affordable.
    """
    cache = ScoreCache(key_function=attribute_key("inchikey"))
    oracle = CountingOracle()
    _run_generations(cache, oracle, n_generations=5)

    assert oracle.n_calls == len(oracle.distinct_inputs)
    assert cache.stats.misses == oracle.n_calls
