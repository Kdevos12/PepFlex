# -*- coding: utf-8 -*-

"""
Tests for checkpointing and resumption.

The load-bearing test here is
``test_an_interrupted_run_equals_an_uninterrupted_one``: a six-round run is
compared against a three-round run that is checkpointed, reloaded into a freshly
rebuilt pipeline and continued for three more rounds. They must agree exactly,
because that -- and not merely "a pool was saved" -- is what resuming a study
means.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

from pepflex.core import Evaluator, PoolManager, RoundProcessor
from pepflex.core.checkpoint import (CHECKPOINT_FORMAT_VERSION, MANIFEST_FILENAME,
                                     ROUND_LOG_FILENAME, PipelineMismatchError,
                                     describe_callable, pipeline_fingerprint, read_manifest,
                                     restore_rng_state, rng_state, save_checkpoint)
from pepflex.molecule import GraphMutator, Molecule, graph_mutate
from pepflex.peptide import (Peptide, PeptideGenerator, PeptideMutator, PeptidePoolManager,
                             add_length_feature, rank_by_dummy_score_and_reconstruct)

SEED = 20261226
TARGET_SIZE = 20
MAX_SIZE = 15

MOLECULE_SEEDS = [
    "CC(=O)Nc1ccc(O)cc1",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "O=C(O)c1ccccc1OC(C)=O",
    "c1ccc(-c2ccccc2)cc1",
]


def _deterministic_peptide_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Scores a peptide by its length, with no randomness at all.

    The shipped ``add_dummy_score_feature`` draws from the *global* numpy RNG,
    which would make a resume comparison meaningless: the two arms would differ
    for reasons that have nothing to do with the checkpoint.

    Args:
        df (pd.DataFrame): The population frame.

    Returns:
        pd.DataFrame: The frame with a deterministic 'dummy_score' column.
    """
    df['dummy_score'] = df['smiles_sequence'].apply(len) / 100.0
    return df


def _deterministic_molecule_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Scores a molecule by the length of its canonical SMILES. Deterministic.

    Args:
        df (pd.DataFrame): The population frame, carrying a 'smiles' column.

    Returns:
        pd.DataFrame: The frame with a deterministic 'dummy_score' column.
    """
    df['dummy_score'] = df['smiles'].apply(lambda s: len(s) / 100.0)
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
    return ([Molecule.from_dict(record) for record in ranked.to_dict('records')],
            ranked['dummy_score'].tolist())


def _build_peptide_run(seed: int = SEED, mutation_probability: float = 0.8):
    """
    Builds a peptide processor and its starting pool, over one shared generator.

    One ``Generator`` object is shared by the processor, the mutator and the
    peptide generator, exactly as the published examples do. That is what makes
    restoring the generator *in place* restore the whole run.

    Args:
        seed (int): Seed of the shared generator.
        mutation_probability (float): Per-individual mutation probability; a
            knob the pipeline-mismatch test varies.

    Returns:
        Tuple[RoundProcessor, PeptidePoolManager]: The processor and pool.
    """
    rng = np.random.default_rng(seed)
    generator = PeptideGenerator(rng=rng)

    mutator = PeptideMutator(rng=rng)
    mutator.add_mutation_rule("inter_mutation", 0.6)
    mutator.add_mutation_rule("c_terminal_addition", 0.3)

    evaluator = Evaluator(
        evaluation_pipeline=[add_length_feature, _deterministic_peptide_score],
        ranker_function=rank_by_dummy_score_and_reconstruct,
    )

    def generate(n):
        """
        Generates n new peptides from the shared generator.

        Args:
            n (int): How many to generate.

        Returns:
            list: The new peptides.
        """
        return [Peptide(smiles_sequence=s, source_generation_params={"type": "generated"})
                for s in generator.generate_random_peptides(n, 4, 8)]

    processor = RoundProcessor(rng=rng)
    processor.set_generation_function(generate)
    processor.add_pipeline_step("mutation", processor._execute_mutation_step, "Mutation",
                                mutator=mutator,
                                probability_of_application=mutation_probability)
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


def _build_molecule_run(seed: int = SEED):
    """
    Builds a molecule processor and its starting pool, over one shared generator.

    Args:
        seed (int): Seed of the shared generator.

    Returns:
        Tuple[RoundProcessor, PoolManager]: The processor and pool.
    """
    rng = np.random.default_rng(seed)
    processor = RoundProcessor(rng=rng)
    evaluator = Evaluator(evaluation_pipeline=[_deterministic_molecule_score],
                          ranker_function=_rank_molecules)
    processor.add_pipeline_step(
        "mutation", processor._execute_elitist_mutation_step, "Mutation",
        mutator=GraphMutator(graph_mutate, rng=rng), probability_of_application=1.0)
    processor.add_pipeline_step("evaluation", processor._execute_evaluation_step, "Evaluation",
                                evaluator_instance=evaluator)
    processor.add_pipeline_step("truncation", processor._execute_truncation_step, "Truncation",
                                max_size=12, elite_size=1)

    pool = PoolManager(individual_cls=Molecule)
    for smiles in MOLECULE_SEEDS:
        pool.add_individual(Molecule(smiles))
    return processor, pool


def _peptide_states(pool) -> list:
    """
    Returns the sorted states of a peptide pool, for comparing two runs.

    Identifiers are UUID4s drawn from ``os.urandom``, not from the processor's
    generator, so they legitimately differ between two runs; the *states* are
    what a resume has to reproduce.

    Args:
        pool (PoolManager): The pool to read.

    Returns:
        list: The sorted residue-SMILES tuples.
    """
    return sorted(tuple(p.get_state()) for p in pool.get_all_individuals())


def _molecule_states(pool) -> list:
    """
    Returns the sorted SMILES of a molecule pool.

    Args:
        pool (PoolManager): The pool to read.

    Returns:
        list: The sorted canonical SMILES strings.
    """
    return sorted(m.get_state() for m in pool.get_all_individuals())


# ---------------------------------------------------------------------------
# The RNG state primitives
# ---------------------------------------------------------------------------

def test_rng_state_survives_json_exactly():
    """A 128-bit PCG64 state must round-trip through JSON without rounding."""
    rng = np.random.default_rng(SEED)
    rng.random(5)
    state = rng_state(rng)
    assert json.loads(json.dumps(state)) == state
    assert state == rng.bit_generator.state


def test_restoring_the_rng_reproduces_the_sequence():
    """Restoring a captured state must reproduce the draws that followed it."""
    rng = np.random.default_rng(SEED)
    state = rng_state(rng)
    expected = rng.random(10).tolist()

    other = np.random.default_rng(999)
    restore_rng_state(other, state)
    assert other.random(10).tolist() == expected


def test_restoring_the_rng_mutates_the_generator_in_place():
    """The very same object must be restored, so shared users resume too."""
    rng = np.random.default_rng(SEED)
    returned = restore_rng_state(rng, rng_state(np.random.default_rng(1)))
    assert returned is rng
    assert rng.random() == np.random.default_rng(1).random()


def test_restoring_a_foreign_bit_generator_is_refused():
    """A Philox state must not be forced into a PCG64 generator."""
    philox = np.random.Generator(np.random.Philox(SEED))
    with pytest.raises(ValueError, match="bit generator"):
        restore_rng_state(np.random.default_rng(SEED), rng_state(philox))


# ---------------------------------------------------------------------------
# The round-trip
# ---------------------------------------------------------------------------

def test_checkpoint_writes_an_inspectable_directory(tmp_path):
    """The checkpoint must be plain files a human can read."""
    processor, pool = _build_peptide_run()
    pool, _ = processor.run_round(pool, round_name="R1")

    path = tmp_path / "study.ckpt"
    manifest_path = processor.save_checkpoint(str(path), pool, metadata={"seed": SEED})

    assert os.path.isdir(path)
    assert os.path.basename(manifest_path) == MANIFEST_FILENAME
    assert (path / "pool.json").exists()
    assert (path / ROUND_LOG_FILENAME).exists()

    manifest = json.loads((path / MANIFEST_FILENAME).read_text())
    assert manifest["format_version"] == CHECKPOINT_FORMAT_VERSION
    assert manifest["round_counter"] == 1
    assert manifest["pool_format"] == "json"
    assert manifest["pool_size"] == pool.get_pool_size()
    assert manifest["metadata"] == {"seed": SEED}
    assert manifest["individual_class"] == "pepflex.peptide.peptide.Peptide"
    assert manifest["rng_state"]["bit_generator"] == "PCG64"
    assert len(manifest["pipeline_fingerprint"]) == 5


def test_checkpoint_round_trip_restores_population_rng_and_counter(tmp_path):
    """The three things a resume is made of must all come back."""
    processor, pool = _build_peptide_run()
    for index in range(2):
        pool, _ = processor.run_round(pool, round_name=f"R{index + 1}")

    path = str(tmp_path / "study.ckpt")
    processor.save_checkpoint(path, pool)
    expected_state = processor.rng.bit_generator.state
    expected_states = _peptide_states(pool)
    expected_scores = list(processor._last_selection_scores)

    restored_processor, restored_pool = _build_peptide_run()
    restored_pool.clear_pool()
    manifest = restored_processor.load_checkpoint(path, restored_pool)

    assert _peptide_states(restored_pool) == expected_states
    assert restored_processor.rng.bit_generator.state == expected_state
    assert restored_processor.round_counter == 2
    assert restored_processor._last_selection_scores == expected_scores
    assert len(restored_processor.round_logs) == len(processor.round_logs)
    assert manifest["round_counter"] == 2


def test_read_manifest_does_not_restore_anything(tmp_path):
    """A manifest must be readable without building a processor."""
    processor, pool = _build_peptide_run()
    pool, _ = processor.run_round(pool)
    path = str(tmp_path / "study.ckpt")
    processor.save_checkpoint(path, pool)

    assert read_manifest(path)["round_counter"] == 1
    assert read_manifest(os.path.join(path, MANIFEST_FILENAME))["round_counter"] == 1


def test_an_unknown_format_version_is_refused(tmp_path):
    """A checkpoint from a future PepFlex must not be guessed at."""
    processor, pool = _build_peptide_run()
    pool, _ = processor.run_round(pool)
    path = str(tmp_path / "study.ckpt")
    processor.save_checkpoint(path, pool)

    manifest_path = os.path.join(path, MANIFEST_FILENAME)
    manifest = json.loads(open(manifest_path).read())
    manifest["format_version"] = "99"
    open(manifest_path, "w").write(json.dumps(manifest))

    fresh, fresh_pool = _build_peptide_run()
    with pytest.raises(ValueError, match="format version"):
        fresh.load_checkpoint(path, fresh_pool)


def test_saving_the_same_path_twice_overwrites(tmp_path):
    """A long run keeps one rolling checkpoint, not one per generation."""
    processor, pool = _build_peptide_run()
    path = str(tmp_path / "study.ckpt")
    for index in range(3):
        pool, _ = processor.run_round(pool, round_name=f"R{index + 1}")
        processor.save_checkpoint(path, pool)
    assert read_manifest(path)["round_counter"] == 3
    assert sorted(os.listdir(path)) == sorted([MANIFEST_FILENAME, ROUND_LOG_FILENAME,
                                               "pool.json"])


# ---------------------------------------------------------------------------
# The whole point: a resumed run is the same run
# ---------------------------------------------------------------------------

def test_an_interrupted_run_equals_an_uninterrupted_one(tmp_path):
    """
    Six rounds, versus three rounds checkpointed and continued for three more.

    This is the test the feature exists for. The resumed arm rebuilds its
    pipeline from scratch -- a new processor, a new mutator, a new peptide
    generator, a new evaluator -- loads the checkpoint, and runs the remaining
    three rounds. Its population must be identical to the uninterrupted run's,
    which can only happen if the generator resumed on exactly the right draw.
    """
    uninterrupted_processor, pool = _build_peptide_run()
    for index in range(6):
        pool, _ = uninterrupted_processor.run_round(pool, round_name=f"R{index + 1}")
    expected = _peptide_states(pool)

    interrupted_processor, interrupted_pool = _build_peptide_run()
    for index in range(3):
        interrupted_pool, _ = interrupted_processor.run_round(
            interrupted_pool, round_name=f"R{index + 1}")
    path = str(tmp_path / "study.ckpt")
    interrupted_processor.save_checkpoint(path, interrupted_pool)
    del interrupted_processor, interrupted_pool

    resumed_processor, resumed_pool = _build_peptide_run()
    resumed_processor.load_checkpoint(path, resumed_pool)
    assert resumed_processor.round_counter == 3
    for index in range(3, 6):
        resumed_pool, _ = resumed_processor.run_round(resumed_pool, round_name=f"R{index + 1}")

    assert _peptide_states(resumed_pool) == expected
    assert resumed_processor.round_counter == 6
    assert (resumed_processor.rng.bit_generator.state
            == uninterrupted_processor.rng.bit_generator.state), \
        "the generators must have advanced to the same point"


def test_a_resumed_molecule_run_equals_an_uninterrupted_one(tmp_path):
    """The same guarantee for a molecule pool and a graph operator."""
    uninterrupted, pool = _build_molecule_run()
    for index in range(6):
        pool, _ = uninterrupted.run_round(pool, round_name=f"G{index + 1}")
    expected = _molecule_states(pool)

    interrupted, interrupted_pool = _build_molecule_run()
    for index in range(3):
        interrupted_pool, _ = interrupted.run_round(interrupted_pool, round_name=f"G{index + 1}")
    path = str(tmp_path / "mol.ckpt")
    interrupted.save_checkpoint(path, interrupted_pool)

    resumed, resumed_pool = _build_molecule_run()
    resumed.load_checkpoint(path, resumed_pool)
    assert _molecule_states(resumed_pool) == _molecule_states(interrupted_pool)
    for index in range(3, 6):
        resumed_pool, _ = resumed.run_round(resumed_pool, round_name=f"G{index + 1}")

    assert _molecule_states(resumed_pool) == expected
    assert resumed.rng.bit_generator.state == uninterrupted.rng.bit_generator.state


def test_resuming_without_restoring_the_rng_does_not_reproduce_the_run(tmp_path):
    """
    The negative control: a pool-only resume is *not* a continuation.

    Without this test the one above could pass for the wrong reason -- a
    pipeline deterministic enough that the generator never mattered. Here the
    population is restored but the generator is left at its seeded start, and
    the result must differ.
    """
    uninterrupted, pool = _build_peptide_run()
    for index in range(6):
        pool, _ = uninterrupted.run_round(pool, round_name=f"R{index + 1}")
    expected = _peptide_states(pool)

    interrupted, interrupted_pool = _build_peptide_run()
    for index in range(3):
        interrupted_pool, _ = interrupted.run_round(interrupted_pool, round_name=f"R{index + 1}")
    path = str(tmp_path / "study.ckpt")
    interrupted.save_checkpoint(path, interrupted_pool)

    pool_only_processor, pool_only = _build_peptide_run()
    pool_only.clear_pool()
    pool_only.load_pool(os.path.join(path, "pool.json"), file_format="json")
    for index in range(3, 6):
        pool_only, _ = pool_only_processor.run_round(pool_only, round_name=f"R{index + 1}")

    assert _peptide_states(pool_only) != expected, \
        "if this passes, the run is not actually driven by the generator"


# ---------------------------------------------------------------------------
# Pipeline fingerprinting
# ---------------------------------------------------------------------------

def test_describe_callable_is_stable_across_instances():
    """A bound method must fingerprint identically for two processors."""
    first = RoundProcessor(rng=np.random.default_rng(1))
    second = RoundProcessor(rng=np.random.default_rng(2))
    assert (describe_callable(first._execute_truncation_step)
            == describe_callable(second._execute_truncation_step)
            == "pepflex.core.round.RoundProcessor._execute_truncation_step")


def test_identical_pipelines_fingerprint_identically():
    """Two independently built but identical pipelines must agree."""
    first, _ = _build_peptide_run()
    second, _ = _build_peptide_run()
    assert pipeline_fingerprint(first.round_pipeline) == \
        pipeline_fingerprint(second.round_pipeline)


def test_the_fingerprint_is_json_serializable():
    """It is stored in a JSON manifest, so it must survive JSON."""
    processor, _ = _build_peptide_run()
    fingerprint = pipeline_fingerprint(processor.round_pipeline)
    assert json.loads(json.dumps(fingerprint)) == fingerprint


def test_the_fingerprint_unfolds_operators_and_evaluators():
    """Operator classes, their rules and the evaluator's steps must be visible."""
    processor, _ = _build_peptide_run()
    fingerprint = pipeline_fingerprint(processor.round_pipeline)

    mutation = fingerprint[0]["params"]["mutator"]
    assert mutation["class"] == "pepflex.peptide.mutators.PeptideMutator"
    # The rules are an ordered list of dicts; order is part of the experiment.
    assert len(mutation["mutation_rules"]) == 2
    assert "inter_mutation" in json.dumps(mutation["mutation_rules"])
    assert "c_terminal_addition" in json.dumps(mutation["mutation_rules"])

    evaluation = fingerprint[2]["params"]["evaluator_instance"]
    assert any("add_length_feature" in step for step in evaluation["evaluation_pipeline"])
    assert "rank_by_dummy_score_and_reconstruct" in evaluation["ranker_function"]


def test_a_changed_parameter_is_detected_and_refused(tmp_path):
    """A different mutation probability is a different experiment."""
    processor, pool = _build_peptide_run(mutation_probability=0.8)
    pool, _ = processor.run_round(pool)
    path = str(tmp_path / "study.ckpt")
    processor.save_checkpoint(path, pool)

    other, other_pool = _build_peptide_run(mutation_probability=0.2)
    with pytest.raises(PipelineMismatchError) as excinfo:
        other.load_checkpoint(path, other_pool)

    message = str(excinfo.value)
    assert "probability_of_application" in message
    assert "0.8" in message and "0.2" in message
    assert excinfo.value.expected and excinfo.value.found


def test_a_reordered_or_shortened_pipeline_is_detected(tmp_path):
    """A missing step must be named, not silently tolerated."""
    processor, pool = _build_peptide_run()
    pool, _ = processor.run_round(pool)
    path = str(tmp_path / "study.ckpt")
    processor.save_checkpoint(path, pool)

    other, other_pool = _build_peptide_run()
    other.round_pipeline.pop()  # drop the truncation step
    with pytest.raises(PipelineMismatchError, match="step count"):
        other.load_checkpoint(path, other_pool)


def test_a_different_operator_family_is_detected(tmp_path):
    """Resuming a peptide run into a graph-mutator pipeline must be refused."""
    processor, pool = _build_peptide_run()
    pool, _ = processor.run_round(pool)
    path = str(tmp_path / "study.ckpt")
    processor.save_checkpoint(path, pool)

    other, other_pool = _build_peptide_run()
    other.round_pipeline[0]["params"]["mutator"] = GraphMutator(
        graph_mutate, rng=np.random.default_rng(SEED))
    with pytest.raises(PipelineMismatchError, match="GraphMutator"):
        other.load_checkpoint(path, other_pool)


def test_a_refused_load_restores_nothing(tmp_path):
    """On a raised mismatch the processor and pool must be left untouched."""
    processor, pool = _build_peptide_run()
    pool, _ = processor.run_round(pool)
    path = str(tmp_path / "study.ckpt")
    processor.save_checkpoint(path, pool)

    other, other_pool = _build_peptide_run(mutation_probability=0.2)
    before_size = other_pool.get_pool_size()
    before_state = other.rng.bit_generator.state
    with pytest.raises(PipelineMismatchError):
        other.load_checkpoint(path, other_pool)

    assert other_pool.get_pool_size() == before_size
    assert other.rng.bit_generator.state == before_state
    assert other.round_counter == 0


def test_a_mismatch_can_be_accepted_deliberately(tmp_path, caplog):
    """``on_mismatch='warn'`` restores anyway and names the differences."""
    processor, pool = _build_peptide_run(mutation_probability=0.8)
    pool, _ = processor.run_round(pool)
    path = str(tmp_path / "study.ckpt")
    processor.save_checkpoint(path, pool)

    other, other_pool = _build_peptide_run(mutation_probability=0.2)
    with caplog.at_level("WARNING"):
        other.load_checkpoint(path, other_pool, on_mismatch="warn")

    assert other.round_counter == 1
    assert other_pool.get_pool_size() == pool.get_pool_size()
    assert any("probability_of_application" in record.getMessage()
               for record in caplog.records)


def test_an_unknown_mismatch_policy_is_refused(tmp_path):
    """Only the three documented policies are accepted."""
    processor, pool = _build_peptide_run()
    pool, _ = processor.run_round(pool)
    path = str(tmp_path / "study.ckpt")
    processor.save_checkpoint(path, pool)

    other, other_pool = _build_peptide_run()
    with pytest.raises(ValueError, match="on_mismatch"):
        other.load_checkpoint(path, other_pool, on_mismatch="maybe")


# ---------------------------------------------------------------------------
# Formats, and the parquet extra
# ---------------------------------------------------------------------------

def _parquet_available() -> bool:
    """
    Reports whether a parquet engine is installed.

    Returns:
        bool: True if pyarrow or fastparquet can be imported.
    """
    for module in ("pyarrow", "fastparquet"):
        try:
            __import__(module)
            return True
        except ImportError:
            continue
    return False


def test_the_default_format_needs_no_extra(tmp_path, monkeypatch):
    """
    Checkpointing must work with no parquet engine installed at all.

    ``save_pool``'s own default is parquet, which needs ``pepflex[parquet]``;
    checkpointing deliberately defaults to JSON instead, so this must hold even
    when every parquet engine import is blocked.
    """
    import builtins
    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        """
        Blocks parquet engines, letting everything else import.

        Args:
            name (str): Module being imported.

        Returns:
            module: The imported module.

        Raises:
            ImportError: If a parquet engine is requested.
        """
        if name.split(".")[0] in ("pyarrow", "fastparquet"):
            raise ImportError(f"{name} is blocked for this test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)

    processor, pool = _build_peptide_run()
    pool, _ = processor.run_round(pool)
    path = str(tmp_path / "noextra.ckpt")
    processor.save_checkpoint(path, pool)

    assert (tmp_path / "noextra.ckpt" / "pool.json").exists()
    assert read_manifest(path)["pool_format"] == "json"

    monkeypatch.undo()
    resumed, resumed_pool = _build_peptide_run()
    resumed.load_checkpoint(path, resumed_pool)
    assert _peptide_states(resumed_pool) == _peptide_states(pool)


def test_requesting_parquet_without_the_extra_falls_back_to_json(tmp_path, caplog):
    """
    An explicit ``pool_format='parquet'`` must degrade, never abort a study.

    Losing a 180-generation run because the checkpoint writer wanted an optional
    dependency would be absurd, so the fallback is a warning plus JSON, recorded
    in the manifest.
    """
    processor, pool = _build_peptide_run()
    pool, _ = processor.run_round(pool)

    class _NoParquetPool:
        """Wraps a pool manager and refuses to write parquet."""

        def __init__(self, inner):
            """
            Initializes the wrapper.

            Args:
                inner (PoolManager): The real manager.
            """
            self.inner = inner
            self.individual_cls = inner.individual_cls

        def save_pool(self, file_path, file_format='parquet'):
            """
            Saves the pool, raising for parquet as a missing engine would.

            Args:
                file_path (str): Destination path.
                file_format (str): The requested format.

            Raises:
                ImportError: If parquet is requested.
            """
            if file_format == 'parquet':
                raise ImportError("no parquet engine installed")
            self.inner.save_pool(file_path, file_format=file_format)

        def get_pool_size(self):
            """
            Returns the wrapped pool's size.

            Returns:
                int: The size.
            """
            return self.inner.get_pool_size()

    path = str(tmp_path / "parquet.ckpt")
    with caplog.at_level("WARNING"):
        save_checkpoint(path, processor, _NoParquetPool(pool), pool_format="parquet")

    assert read_manifest(path)["pool_format"] == "json"
    assert (tmp_path / "parquet.ckpt" / "pool.json").exists()
    assert any("parquet" in record.getMessage() for record in caplog.records)


@pytest.mark.skipif(not _parquet_available(), reason="no parquet engine installed")
def test_parquet_is_used_when_the_extra_is_present(tmp_path):
    """With the extra installed, parquet must be honoured and reloadable."""
    processor, pool = _build_peptide_run()
    pool, _ = processor.run_round(pool)
    path = str(tmp_path / "study.ckpt")
    processor.save_checkpoint(path, pool, pool_format="parquet")

    assert (tmp_path / "study.ckpt" / "pool.parquet").exists()
    assert read_manifest(path)["pool_format"] == "parquet"

    resumed, resumed_pool = _build_peptide_run()
    resumed.load_checkpoint(path, resumed_pool)
    assert _peptide_states(resumed_pool) == _peptide_states(pool)


def test_an_unsupported_pool_format_is_refused(tmp_path):
    """A typo in the format must not produce a silent, unreadable checkpoint."""
    processor, pool = _build_peptide_run()
    with pytest.raises(ValueError, match="pool_format"):
        processor.save_checkpoint(str(tmp_path / "x.ckpt"), pool, pool_format="hdf5")


# ---------------------------------------------------------------------------
# Round logs and the counter
# ---------------------------------------------------------------------------

def test_the_round_counter_and_logs_accumulate():
    """The processor must track rounds and keep every log row."""
    processor, pool = _build_peptide_run()
    assert processor.round_counter == 0
    assert processor.get_round_logs().empty

    for index in range(3):
        pool, logs = processor.run_round(pool, round_name=f"R{index + 1}")
        assert processor.round_counter == index + 1
        # The returned frame keeps its historical columns exactly.
        assert "round_index" not in logs.columns

    cumulative = processor.get_round_logs()
    assert sorted(cumulative["round_index"].unique()) == [1, 2, 3]
    assert len(cumulative) == len(processor.round_logs)


def test_cumulative_logs_survive_a_checkpoint(tmp_path):
    """A resumed run must not lose the first half of its own history."""
    processor, pool = _build_peptide_run()
    for index in range(2):
        pool, _ = processor.run_round(pool, round_name=f"R{index + 1}")
    path = str(tmp_path / "study.ckpt")
    processor.save_checkpoint(path, pool)
    rows_before = len(processor.round_logs)

    resumed, resumed_pool = _build_peptide_run()
    resumed.load_checkpoint(path, resumed_pool)
    assert len(resumed.round_logs) == rows_before

    resumed_pool, _ = resumed.run_round(resumed_pool, round_name="R3")
    assert sorted(resumed.get_round_logs()["round_index"].unique()) == [1, 2, 3]


def test_a_checkpoint_before_any_round_has_no_log_file(tmp_path):
    """Nothing has happened yet, so there is nothing to write."""
    processor, pool = _build_peptide_run()
    path = str(tmp_path / "study.ckpt")
    processor.save_checkpoint(path, pool)

    assert not (tmp_path / "study.ckpt" / ROUND_LOG_FILENAME).exists()
    assert read_manifest(path)["round_counter"] == 0
    assert read_manifest(path)["last_selection_scores"] is None

    resumed, resumed_pool = _build_peptide_run()
    resumed.load_checkpoint(path, resumed_pool)
    assert resumed.round_logs == []
    assert resumed._last_selection_scores is None
