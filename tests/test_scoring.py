# -*- coding: utf-8 -*-

"""
Tests for the scoring step: batch-native oracles, caching and deduplication.

The assertions that matter most here are the equivalences. A batch-native step
and a row-wise step must produce the same numbers, and a cached run and an
uncached run must produce the same numbers, because otherwise the optimisation
is not an optimisation but a second, divergent implementation.
"""

import pandas as pd
import pytest

from oracle_helpers import (CountingBatchOracle, CountingOracle, length_oracle,
                            length_oracle_batch, ordinal_oracle)
from pepflex import Molecule, Peptide
from pepflex.core.cache import ScoreCache, attribute_key
from pepflex.core.scoring import (batch_native, is_batch_native, resolve_scores, scoring_step)


SMILES = ["CCO", "c1ccccc1", "CCN", "CC(=O)O"]


def _frame(smiles=None, with_inchikey=True) -> pd.DataFrame:
    """
    Builds a population frame the way the evaluator's E0 step would.

    Args:
        smiles (Optional[list]): The SMILES to put in the frame.
        with_inchikey (bool): Whether to include the InChIKey column that
            ``Molecule._state_dict`` exports.

    Returns:
        pandas.DataFrame: The frame.
    """
    molecules = [Molecule(item) for item in (smiles if smiles is not None else SMILES)]
    rows = [molecule.to_dict() for molecule in molecules]
    frame = pd.DataFrame(rows)
    if not with_inchikey:
        frame = frame.drop(columns=["inchikey"])
    return frame


# --------------------------------------------------------------------------
# The batch-native marker
# --------------------------------------------------------------------------

def test_batch_native_marks_without_wrapping():
    """The decorator must leave the function itself alone, so it stays picklable."""
    def raw(values):
        return [1.0 for _ in values]

    marked = batch_native(raw)
    assert marked is raw
    assert is_batch_native(marked)
    assert marked.__name__ == "raw"


def test_a_plain_function_is_not_batch_native():
    """The marker must never be guessed from the signature."""
    assert not is_batch_native(length_oracle)
    assert is_batch_native(length_oracle_batch)


# --------------------------------------------------------------------------
# Batch and row-wise agree
# --------------------------------------------------------------------------

def test_a_batch_step_and_a_row_wise_step_give_identical_results():
    """The equivalence that makes the batch path an optimisation and not a fork."""
    frame = _frame()
    row_wise = scoring_step(length_oracle, "smiles")(frame)
    batched = scoring_step(length_oracle_batch, "smiles")(frame)

    pd.testing.assert_frame_equal(row_wise, batched)


def test_the_batch_oracle_really_receives_one_batch():
    """A batch-native oracle must be called once, not mapped."""
    oracle = CountingBatchOracle()
    scoring_step(oracle, "smiles")(_frame())

    assert oracle.n_batches == 1
    assert oracle.batch_sizes == [len(SMILES)]


def test_a_row_wise_oracle_is_called_once_per_distinct_row():
    """The row-wise path must map, one call per distinct structure."""
    oracle = CountingOracle()
    scoring_step(oracle, "smiles")(_frame())

    assert oracle.n_calls == len(SMILES)


def test_the_batch_marker_can_be_overridden():
    """An explicit batch= must win over the marker, in both directions."""
    oracle = CountingBatchOracle()
    scoring_step(oracle, "smiles", batch=True)(_frame())
    assert oracle.n_batches == 1

    row_wise = CountingOracle()
    scoring_step(row_wise, "smiles", batch=False)(_frame())
    assert row_wise.n_calls == len(SMILES)


def test_a_batch_oracle_returning_the_wrong_count_is_refused():
    """
    Misaligned batch output would attach every score to the wrong molecule.

    That is a total, silent corruption, so it must raise.
    """
    @batch_native
    def truncating(values):
        return [1.0 for _ in values][:-1]

    with pytest.raises(ValueError, match="exactly one score per input"):
        scoring_step(truncating, "smiles")(_frame())


# --------------------------------------------------------------------------
# Deduplication within one batch
# --------------------------------------------------------------------------

def test_duplicates_in_one_population_cost_one_oracle_call():
    """A population holding the same structure eleven times must cost one call."""
    oracle = CountingOracle()
    frame = _frame(["CCO"] * 11)
    result = scoring_step(oracle, "smiles", key_column="inchikey")(frame)

    assert oracle.n_calls == 1
    assert len(result) == 11
    assert result["score"].nunique() == 1


def test_deduplication_needs_no_cache():
    """Collapsing within-batch duplicates must work with caching switched off."""
    oracle = CountingOracle()
    frame = _frame(["CCO", "OCC", "c1ccccc1", "CCO"])
    scoring_step(oracle, "smiles", key_column="inchikey", cache=None)(frame)

    assert oracle.n_calls == 2


def test_rows_are_kept_not_dropped():
    """
    A scoring step scores; it does not filter.

    This is how it differs from ``uniqueness_step``, which drops duplicate rows.
    """
    frame = _frame(["CCO"] * 3)
    result = scoring_step(length_oracle, "smiles")(frame)

    assert len(result) == 3
    assert list(result.columns[:-1]) == list(frame.columns)
    assert result["score"].tolist() == [3.0, 3.0, 3.0]


# --------------------------------------------------------------------------
# Caching inside the step
# --------------------------------------------------------------------------

def test_the_oracle_is_called_once_per_distinct_structure_across_generations():
    """
    The counting-oracle proof, over several generations.

    Generation 2 reintroduces structures generation 1 already paid for, plus one
    new one; only the new one may reach the oracle.
    """
    oracle = CountingOracle()
    cache = ScoreCache(key_function=attribute_key("inchikey"))
    step = scoring_step(oracle, "smiles", key_column="inchikey", cache=cache)

    generations = [
        ["CCO", "c1ccccc1", "CCN"],
        ["CCO", "c1ccccc1", "CCN", "CC(=O)O"],          # one new structure
        ["OCC", "CC(=O)O", "CCN"],                       # OCC is CCO rewritten
        ["CCO", "CCO", "CC(=O)O"],
    ]
    for smiles in generations:
        step(_frame(smiles))

    assert oracle.n_calls == 4
    assert len(oracle.distinct_inputs) == 4
    assert cache.stats.hits == 9
    assert cache.stats.misses == 4
    assert cache.stats.hit_rate == pytest.approx(9 / 13)


def test_the_cached_and_uncached_paths_produce_identical_scores():
    """Cache-on and cache-off must be the same numbers, not merely similar ones."""
    smiles = ["CCO", "c1ccccc1", "CCO", "CCN", "OCC", "CC(=O)O"]
    frame = _frame(smiles)

    cold = scoring_step(ordinal_oracle, "smiles", key_column="inchikey", cache=None)(frame)
    cache = ScoreCache(key_function=attribute_key("inchikey"))
    step = scoring_step(ordinal_oracle, "smiles", key_column="inchikey", cache=cache)
    step(frame)                      # fill the cache
    warm = step(frame)               # answered entirely from it

    assert cache.stats.hits >= len(smiles)
    pd.testing.assert_frame_equal(cold, warm)


def test_a_disabled_cache_matches_no_cache_at_all():
    """``enabled=False`` must be indistinguishable from passing None."""
    frame = _frame()
    off = scoring_step(ordinal_oracle, "smiles", cache=ScoreCache(enabled=False))(frame)
    none = scoring_step(ordinal_oracle, "smiles", cache=None)(frame)

    pd.testing.assert_frame_equal(off, none)


def test_an_invalidated_cache_re_scores():
    """After invalidation the oracle must be consulted again."""
    oracle = CountingOracle()
    cache = ScoreCache(key_function=attribute_key("inchikey"))
    step = scoring_step(oracle, "smiles", key_column="inchikey", cache=cache)

    step(_frame(["CCO"]))
    step(_frame(["CCO"]))
    assert oracle.n_calls == 1

    cache.invalidate()
    step(_frame(["CCO"]))
    assert oracle.n_calls == 2


def test_eviction_costs_a_recomputation_but_never_a_wrong_answer():
    """A bound that is too small loses speed, never correctness."""
    oracle = CountingOracle()
    cache = ScoreCache(max_size=1, key_function=attribute_key("inchikey"))
    step = scoring_step(oracle, "smiles", key_column="inchikey", cache=cache)

    frame = _frame(["CCO", "c1ccccc1"])
    first = step(frame)
    second = step(frame)

    assert cache.stats.evictions > 0
    assert oracle.n_calls > 2                     # eviction forced extra calls
    pd.testing.assert_frame_equal(first, second)  # but the scores are the same


# --------------------------------------------------------------------------
# Keying from the frame
# --------------------------------------------------------------------------

def test_the_key_column_is_used_when_present():
    """Two spellings of one structure share an InChIKey and so share a score."""
    oracle = CountingOracle()
    frame = _frame(["CCO", "OCC"])
    scoring_step(oracle, "smiles", key_column="inchikey", cache=None)(frame)

    assert oracle.n_calls == 1


def test_an_absent_key_column_falls_back_to_the_input_column():
    """Canonical SMILES is itself an exact key, so the fallback is still correct."""
    oracle = CountingOracle()
    frame = _frame(["CCO", "OCC"], with_inchikey=False)
    result = scoring_step(oracle, "smiles", key_column="inchikey", cache=None)(frame)

    # Molecule canonicalizes on construction, so both rows hold 'CCO'.
    assert frame["smiles"].tolist() == ["CCO", "CCO"]
    assert oracle.n_calls == 1
    assert result["score"].nunique() == 1


def test_an_empty_key_falls_back_rather_than_pooling_invalid_structures():
    """
    Invalid structures have no InChIKey and must not share one bogus entry.

    Two different unparseable inputs sharing an empty key would make the second
    inherit the first's score, which is exactly the silent corruption the cache
    must never commit.
    """
    oracle = CountingOracle()
    frame = pd.DataFrame({"smiles": ["nonsense-a", "nonsense-b"], "inchikey": ["", ""]})
    result = scoring_step(oracle, "smiles", key_column="inchikey",
                          cache=ScoreCache())(frame)

    assert oracle.n_calls == 2
    assert result["score"].nunique() == 2


def test_peptide_populations_are_keyed_by_their_residue_sequence(tripeptide_smiles):
    """A list-valued input column must still key exactly."""
    oracle = CountingOracle()
    peptides = [Peptide(smiles_sequence=list(tripeptide_smiles)) for _ in range(3)]
    peptides.append(Peptide(smiles_sequence=list(reversed(tripeptide_smiles))))
    frame = pd.DataFrame([peptide.to_dict() for peptide in peptides])

    result = scoring_step(oracle, "smiles_sequence", cache=ScoreCache())(frame)

    assert oracle.n_calls == 2
    assert len(result) == 4
    assert isinstance(oracle.calls[0], list)  # the oracle got a list, not a tuple


def test_a_missing_input_column_is_an_actionable_error():
    """The message must name the column and what the domains export."""
    with pytest.raises(KeyError, match="needs column 'smiles'"):
        scoring_step(length_oracle, "smiles")(pd.DataFrame({"other": [1]}))


def test_an_empty_frame_passes_through():
    """An empty population must not call the oracle or raise."""
    oracle = CountingOracle()
    empty = pd.DataFrame({"smiles": []})
    assert scoring_step(oracle, "smiles")(empty) is empty
    assert oracle.n_calls == 0


def test_the_step_is_named_for_its_output_column():
    """The evaluator logs and names saved frames by the step's __name__."""
    assert scoring_step(length_oracle, "smiles").__name__ == "score_score"
    assert scoring_step(length_oracle, "smiles", output_column="docking").__name__ == \
        "score_docking"
    assert scoring_step(length_oracle, "smiles", name="dock").__name__ == "dock"


def test_a_non_callable_oracle_is_refused():
    """Catch the mistake at construction, not at the first frame."""
    with pytest.raises(TypeError, match="callable"):
        scoring_step("not a function", "smiles")


# --------------------------------------------------------------------------
# resolve_scores directly
# --------------------------------------------------------------------------

def test_resolve_scores_preserves_position():
    """Scores must line up with inputs whatever the deduplication did."""
    oracle = CountingOracle()
    inputs = ["a", "bb", "a", "ccc", "bb"]
    scores = resolve_scores(inputs, inputs, oracle, cache=ScoreCache())

    assert len(scores) == 5
    assert scores[0] == scores[2]
    assert scores[1] == scores[4]
    assert oracle.n_calls == 3


def test_resolve_scores_refuses_misaligned_keys():
    """Keys and inputs must line up one-to-one or nothing is guaranteed."""
    with pytest.raises(ValueError, match="line up one-to-one"):
        resolve_scores(["a", "b"], ["a"], length_oracle)


def test_resolve_scores_on_an_empty_population():
    """The degenerate case must not touch the oracle."""
    oracle = CountingOracle()
    assert resolve_scores([], [], oracle) == []
    assert oracle.n_calls == 0
