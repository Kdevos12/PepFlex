# -*- coding: utf-8 -*-

"""
Tests for the parallel execution helpers.

Three properties carry the weight here, and all three are properties a user
cannot check for themselves after the fact:

* a parallel run returns **exactly** what the serial run returns;
* one seed reproduces the whole run at any worker count;
* workers draw from **independent** streams, so a parallel mutation step
  produces different children rather than many copies of one.

The last of these is the failure that has no symptom other than a population
that stops improving, so it is asserted directly: no two units of work may have
drawn the same numbers.
"""

import pandas as pd
import pytest

from oracle_helpers import (CountingOracle, StringIndividual, UnpicklableOracle, draw_from_seed,
                            identity, length_oracle, length_oracle_batch, make_graph_mutator,
                            make_noop_mutator, make_recording_mutator, ordinal_oracle)
from pepflex import Molecule
from pepflex.core.cache import ScoreCache, attribute_key
from pepflex.core.parallel import (IrreproducibleParallelError, UnpicklableFunctionError,
                                   check_picklable, effective_n_jobs, parallel_map,
                                   parallel_mutation_step, spawn_child_seeds)
from pepflex.core.scoring import scoring_step

SMILES = ["CCO", "c1ccccc1", "CCN", "CC(=O)O", "CCC", "CCCC"]


# --------------------------------------------------------------------------
# Worker sizing
# --------------------------------------------------------------------------

def test_serial_is_the_default():
    """None and 1 must both mean serial, so joblib is never imported by accident."""
    assert effective_n_jobs(None) == 1
    assert effective_n_jobs(1) == 1


def test_negative_counts_follow_the_joblib_convention():
    """-1 is every core, -2 every core but one, as in joblib and scikit-learn."""
    import os

    detected = os.cpu_count() or 1
    assert effective_n_jobs(-1) == detected
    assert effective_n_jobs(-2) == max(1, detected - 1)


def test_oversubscription_is_clamped(caplog):
    """More processes than cores cannot help a CPU-bound oracle."""
    import os

    with caplog.at_level("WARNING"):
        resolved = effective_n_jobs(1000)
    assert resolved == (os.cpu_count() or 1)
    assert "exceeds" in caplog.text


def test_zero_workers_is_refused():
    """n_jobs=0 is meaningless and must not be read as 'serial'."""
    with pytest.raises(ValueError, match="meaningless"):
        effective_n_jobs(0)


# --------------------------------------------------------------------------
# Picklability: an actionable error, not a reducer traceback
# --------------------------------------------------------------------------

def test_a_lambda_scoring_function_gives_an_actionable_error():
    """The classic multiprocessing failure must name the lambda and the fix."""
    with pytest.raises(UnpicklableFunctionError) as error:
        check_picklable(lambda smiles: len(smiles), "scoring function")

    message = str(error.value)
    assert "lambda" in message
    assert "module level" in message
    assert "n_jobs=1" in message


def test_a_closure_scoring_function_gives_an_actionable_error():
    """A function defined inside another must be named as such."""
    def make_oracle(weight):
        def score(smiles):
            return weight * len(smiles)
        return score

    with pytest.raises(UnpicklableFunctionError, match="inside another function"):
        check_picklable(make_oracle(2.0), "scoring function")


def test_an_oracle_holding_a_lock_gives_an_actionable_error():
    """The realistic case: a captured resource, not a lambda."""
    with pytest.raises(UnpicklableFunctionError) as error:
        check_picklable(UnpicklableOracle(), "scoring function")

    assert "cannot be pickled" in str(error.value)
    assert "lazily" in str(error.value)


def test_an_unpicklable_scoring_function_fails_before_dispatch():
    """
    The check must fire from the step, not from inside joblib.

    A user switching n_jobs on must learn what is wrong with their function
    rather than reading a traceback through joblib's reducer.
    """
    step = scoring_step(lambda smiles: float(len(smiles)), "smiles", n_jobs=2)
    frame = pd.DataFrame({"smiles": SMILES})

    with pytest.raises(UnpicklableFunctionError, match="lambda"):
        step(frame)


def test_a_picklable_function_passes_the_check():
    """The check must not be a blanket refusal."""
    check_picklable(length_oracle, "scoring function")
    check_picklable(CountingOracle(), "scoring function")


def test_a_non_callable_is_a_type_error():
    """A plain mistake must not be dressed up as a pickling problem."""
    with pytest.raises(TypeError, match="must be callable"):
        check_picklable("nope", "scoring function")


# --------------------------------------------------------------------------
# Independent, reproducible random streams
# --------------------------------------------------------------------------

def test_spawned_streams_are_independent():
    """
    No two units of work may draw the same numbers.

    Seeding every worker with the same value is the usual mistake and produces
    n copies of one child instead of n different children, silently.
    """
    seeds = spawn_child_seeds(20261226, 16)
    draws = [draw_from_seed((position, seed)) for position, seed in enumerate(seeds)]
    sequences = [tuple(values) for _, values in draws]

    assert len(set(sequences)) == 16


def test_spawned_streams_are_reproducible_from_the_seed():
    """The same seed must give the same child streams, run after run."""
    first = [draw_from_seed((index, seed))
             for index, seed in enumerate(spawn_child_seeds(7, 5))]
    second = [draw_from_seed((index, seed))
              for index, seed in enumerate(spawn_child_seeds(7, 5))]

    assert first == second
    assert first != [draw_from_seed((index, seed))
                     for index, seed in enumerate(spawn_child_seeds(8, 5))]


def test_child_streams_do_not_depend_on_how_many_were_spawned():
    """
    Child i must depend on the seed and on i alone.

    This is what makes n_jobs=1, n_jobs=2 and n_jobs=8 agree: a stream keyed to
    the worker, or to the batch size, would not.
    """
    few = [draw_from_seed((index, seed))
           for index, seed in enumerate(spawn_child_seeds(99, 3))]
    many = [draw_from_seed((index, seed))
            for index, seed in enumerate(spawn_child_seeds(99, 50))]

    assert few == many[:3]


def test_workers_draw_independent_streams_in_real_processes():
    """The independence must survive the process boundary, not just the API."""
    seeds = spawn_child_seeds(4242, 8)
    results = parallel_map(draw_from_seed, list(enumerate(seeds)), n_jobs=2)
    sequences = [tuple(values) for _, values in results]

    assert len(sequences) == 8
    assert len(set(sequences)) == 8


def test_a_live_generator_cannot_be_spawned_from():
    """
    A Generator's state depends on past draws, so it is not a reproducible seed.

    Naming the mistake beats silently reading entropy out of it.
    """
    import numpy as np

    with pytest.raises(TypeError, match="not a live numpy.random.Generator"):
        spawn_child_seeds(np.random.default_rng(1), 4)


def test_a_negative_count_is_refused():
    """A nonsensical count must not return an empty list and look fine."""
    with pytest.raises(ValueError, match="non-negative"):
        spawn_child_seeds(1, -1)


# --------------------------------------------------------------------------
# parallel_map
# --------------------------------------------------------------------------

def test_parallel_map_preserves_input_order():
    """Results must come back in input order, whatever order workers finished."""
    items = list(range(20))
    assert parallel_map(identity, items, n_jobs=2) == items


def test_parallel_map_matches_the_serial_path():
    """The two paths must be one answer."""
    items = SMILES * 3
    assert parallel_map(length_oracle, items, n_jobs=2) == \
        parallel_map(length_oracle, items, n_jobs=1)


def test_parallel_map_on_an_empty_input_starts_no_workers():
    """The degenerate case must not pay for a process pool."""
    assert parallel_map(length_oracle, [], n_jobs=2) == []


def test_serial_parallel_map_never_pickles():
    """
    With n_jobs=1 an unpicklable function must still work.

    This is what makes serial the safe default: a user's lambda is fine until
    they ask for workers.
    """
    assert parallel_map(lambda value: value * 2, [1, 2, 3], n_jobs=1) == [2, 4, 6]


# --------------------------------------------------------------------------
# Parallel scoring
# --------------------------------------------------------------------------

def _frame(smiles=None) -> pd.DataFrame:
    """
    Builds a molecule population frame.

    Args:
        smiles (Optional[list]): The SMILES to use.

    Returns:
        pandas.DataFrame: The frame, with the columns E0 would produce.
    """
    molecules = [Molecule(item) for item in (smiles if smiles is not None else SMILES)]
    return pd.DataFrame([molecule.to_dict() for molecule in molecules])


def test_parallel_scoring_matches_serial_scoring():
    """Two workers must produce exactly the serial numbers."""
    frame = _frame()
    serial = scoring_step(ordinal_oracle, "smiles", n_jobs=1)(frame)
    parallel = scoring_step(ordinal_oracle, "smiles", n_jobs=2)(frame)

    pd.testing.assert_frame_equal(serial, parallel)


def test_parallel_batch_scoring_matches_serial_batch_scoring():
    """Chunking a batch oracle across workers must not change its answers."""
    frame = _frame(SMILES * 4)
    serial = scoring_step(length_oracle_batch, "smiles", n_jobs=1)(frame)
    parallel = scoring_step(length_oracle_batch, "smiles", n_jobs=2)(frame)

    pd.testing.assert_frame_equal(serial, parallel)
    pd.testing.assert_series_equal(
        serial["score"], scoring_step(length_oracle, "smiles")(frame)["score"])


def test_parallel_scoring_still_honours_the_cache():
    """Cache lookups happen in the parent, so hits are never dispatched."""
    cache = ScoreCache(key_function=attribute_key("inchikey"))
    step = scoring_step(ordinal_oracle, "smiles", key_column="inchikey",
                        cache=cache, n_jobs=2)
    frame = _frame()

    first = step(frame)
    second = step(frame)

    assert cache.stats.hits == len(SMILES)
    pd.testing.assert_frame_equal(first, second)


# --------------------------------------------------------------------------
# Parallel operators
# --------------------------------------------------------------------------

def _population(count: int = 6):
    """
    Builds a population of distinct individuals with free-form string states.

    The parallel plumbing is chemistry-agnostic, so these tests use
    ``StringIndividual``: a synthetic "mutation" then stays visible instead of
    being canonicalized away as an unparseable SMILES. The real-RDKit path has
    its own test below.

    Args:
        count (int): How many individuals to build.

    Returns:
        list: The individuals.
    """
    return [StringIndividual(text=f"state{index}") for index in range(count)]


def test_a_parallel_mutation_step_matches_the_serial_one():
    """Same seed, different worker counts, identical child states."""
    population = _population(8)
    serial = parallel_mutation_step(make_recording_mutator, 1.0, seed=11, n_jobs=1)
    parallel = parallel_mutation_step(make_recording_mutator, 1.0, seed=11, n_jobs=2)

    serial_states = [individual.get_state() for individual in serial(population)]
    parallel_states = [individual.get_state() for individual in parallel(population)]

    assert serial_states == parallel_states


def test_the_same_seed_gives_the_same_output_twice():
    """One seed must reproduce the whole step."""
    population = _population(6)
    step = parallel_mutation_step(make_recording_mutator, 1.0, seed=5, n_jobs=2)

    assert [individual.get_state() for individual in step(population)] == \
        [individual.get_state() for individual in step(population)]


def test_a_different_seed_gives_a_different_output():
    """Reproducibility must not have been achieved by not being random at all."""
    population = _population(6)
    first = parallel_mutation_step(make_recording_mutator, 1.0, seed=5, n_jobs=1)
    second = parallel_mutation_step(make_recording_mutator, 1.0, seed=6, n_jobs=1)

    assert [individual.get_state() for individual in first(population)] != \
        [individual.get_state() for individual in second(population)]


def test_children_are_all_different():
    """
    The diversity assertion.

    If every worker shared one stream, the children would carry the same token.
    """
    population = _population(8)
    step = parallel_mutation_step(make_recording_mutator, 1.0, seed=3, n_jobs=2)
    result = step(population)

    children = [individual for individual in result
                if individual.source_generation_params.get("type") == "mutation"]
    tokens = [individual.get_state().split("|")[-1] for individual in children]

    assert len(children) == 8
    assert len(set(tokens)) == 8


def test_the_elitist_step_keeps_every_parent():
    """Parents must survive beside their children, as in the elitist round step."""
    population = _population(5)
    result = parallel_mutation_step(make_recording_mutator, 1.0, seed=1,
                                    n_jobs=1, elitist=True)(population)

    assert len(result) == 10
    assert [individual for individual in result if individual in population] == population
    assert result[0] is population[0]


def test_the_non_elitist_step_replaces_each_parent():
    """With elitist=False the pool size must stay put."""
    population = _population(5)
    result = parallel_mutation_step(make_recording_mutator, 1.0, seed=1,
                                    n_jobs=1, elitist=False)(population)

    assert len(result) == 5
    assert all(individual not in population for individual in result)


def test_an_unproductive_mutator_leaves_the_pool_alone():
    """A mutation returning the state unchanged must add nothing."""
    population = _population(5)
    result = parallel_mutation_step(make_noop_mutator, 1.0, seed=1, n_jobs=1)(population)

    assert len(result) == 5
    assert result == population


def test_probability_zero_mutates_nothing():
    """The per-individual probability must actually gate the operator."""
    population = _population(5)
    result = parallel_mutation_step(make_recording_mutator, 0.0, seed=1,
                                    n_jobs=1)(population)

    assert [individual.get_state() for individual in result] == \
        [individual.get_state() for individual in population]


def test_children_record_their_lineage():
    """A child must be traceable to its parent in both places the round records it."""
    population = _population(2)
    result = parallel_mutation_step(make_recording_mutator, 1.0, seed=1,
                                    n_jobs=1, name="par_mut")(population)
    child = result[1]

    assert child.source_generation_params["parent_id"] == population[0].individual_id
    assert child.source_generation_params["mutator_applied"] == "par_mut"
    assert child.history[-1]["type"] == "round_mutation"


def test_an_empty_population_is_returned_untouched():
    """The degenerate case must not spawn seeds or workers."""
    step = parallel_mutation_step(make_recording_mutator, 1.0, seed=1, n_jobs=2)
    assert step([]) == []


# --------------------------------------------------------------------------
# Irreproducible configurations are refused, loudly
# --------------------------------------------------------------------------

def test_parallel_without_a_seed_is_refused():
    """
    The one configuration that cannot be reproduced must not run.

    Publishing an irreproducible number is worse than a run that will not start.
    """
    with pytest.raises(IrreproducibleParallelError) as error:
        parallel_mutation_step(make_recording_mutator, 1.0, seed=None, n_jobs=2)

    assert "cannot be reproduced" in str(error.value)
    assert "seed=" in str(error.value)


def test_serial_without_a_seed_is_allowed():
    """An unseeded serial run is a legitimate choice and stays available."""
    population = _population(3)
    step = parallel_mutation_step(make_recording_mutator, 1.0, seed=None, n_jobs=1)
    assert len(step(population)) == 6


def test_an_unpicklable_mutator_factory_is_refused_at_construction():
    """The error must arrive when the step is built, not mid-round."""
    with pytest.raises(UnpicklableFunctionError, match="mutator factory"):
        parallel_mutation_step(lambda rng: make_recording_mutator(rng), 1.0,
                               seed=1, n_jobs=2)


def test_a_non_callable_factory_is_refused():
    """A plain mistake, reported plainly."""
    with pytest.raises(TypeError, match="mutator_factory must be callable"):
        parallel_mutation_step("not a factory", 1.0, seed=1)


def test_the_step_carries_its_name():
    """The round processor logs the step by its __name__."""
    step = parallel_mutation_step(make_recording_mutator, 1.0, seed=1, name="graph_par")
    assert step.__name__ == "graph_par"


# --------------------------------------------------------------------------
# The real RDKit path: states cross, Mol objects do not
# --------------------------------------------------------------------------

def test_a_real_graph_mutator_runs_identically_in_parallel():
    """
    The Graph-GA operator over two processes must match the serial run exactly.

    Only SMILES strings and the factory's import path are pickled: the mutator,
    and every RDKit ``Mol`` it builds, are constructed inside the worker. That is
    why ``Molecule`` keeps the canonical SMILES as the truth and the ``Mol`` as a
    lazy cache.
    """
    population = [Molecule(item) for item in
                  ["CCO", "c1ccccc1", "CCN", "CC(=O)O", "CCCCO", "c1ccncc1"]]

    serial = parallel_mutation_step(make_graph_mutator, 1.0, seed=20261226, n_jobs=1)
    parallel = parallel_mutation_step(make_graph_mutator, 1.0, seed=20261226, n_jobs=2)

    serial_states = [individual.get_state() for individual in serial(population)]
    parallel_states = [individual.get_state() for individual in parallel(population)]

    assert serial_states == parallel_states
    assert all(state for state in serial_states)  # nothing was lost to a bad parse


def test_rdkit_mol_objects_never_cross_the_process_boundary():
    """
    A population carrying parsed Mol caches must still dispatch.

    Touching ``.mol`` populates a cache that is expensive to copy and awkward to
    pickle; the step must ship ``get_state()`` and leave it behind.
    """
    population = [Molecule(item) for item in ["CCO", "c1ccccc1", "CCN", "CC(=O)O"]]
    for individual in population:
        assert individual.mol is not None  # force the cache to exist

    result = parallel_mutation_step(make_graph_mutator, 1.0, seed=7,
                                    n_jobs=2)(population)
    assert len(result) >= len(population)
