# -*- coding: utf-8 -*-

"""
Tests for :mod:`pepflex.molecule.objectives`.

This is the chemistry-aware half of the Pareto feature: the descriptors, the
``DataFrame -> DataFrame`` step that adds them, and the convenience that builds
a ready-made :class:`~pepflex.core.pareto.ParetoRanker` from objective names.
What is asserted here is that the descriptors are the ones
:mod:`~pepflex.molecule.filters` already computes (reused, not recomputed and
not redefined), that an unknown descriptor name or a contradictory direction
fails loudly, and that an unparseable structure becomes NaN rather than an
exception or a silently excellent score.
"""

import numpy as np
import pandas as pd
import pytest

from pepflex.core import Evaluator
from pepflex.core.pareto import MAXIMIZE, MINIMIZE, ParetoRanker
from pepflex.molecule import Molecule
from pepflex.molecule.filters import compute_properties, sa_score
from pepflex.molecule.objectives import (DEFAULT_MOLECULAR_OBJECTIVES, DESCRIPTOR_NAMES,
                                         PREFERRED_DIRECTIONS, PROPERTY_DESCRIPTORS,
                                         compute_objective_values, descriptor_step,
                                         molecular_objectives, molecular_pareto_evaluation,
                                         molecular_pareto_ranker, qed_score)

#: Aspirin, caffeine and paracetamol: three structures every descriptor handles.
PANEL = ["CC(=O)Oc1ccccc1C(=O)O", "Cn1c(=O)c2c(ncn2C)n(C)c1=O", "CC(=O)Nc1ccc(O)cc1"]


def test_descriptor_names_mirror_the_filters_module():
    """
    The property descriptors must be exactly what ``compute_properties`` returns.

    If the filters module gains or renames a descriptor, this test fails and the
    objective layer is updated, rather than the two drifting apart and a user
    asking for a column that no longer exists.
    """
    assert set(PROPERTY_DESCRIPTORS) == set(compute_properties("CCO"))
    assert set(DESCRIPTOR_NAMES) == set(PROPERTY_DESCRIPTORS) | {"sa_score", "qed"}
    assert set(PREFERRED_DIRECTIONS) == set(DESCRIPTOR_NAMES)


def test_qed_is_in_range_and_ordered_sensibly():
    """QED is a desirability on [0, 1]; a drug beats a long fatty acid."""
    for smiles in PANEL:
        assert 0.0 <= qed_score(smiles) <= 1.0
    assert qed_score("CC(=O)Nc1ccc(O)cc1") > qed_score("CCCCCCCCCCCCCCCCCCCC(=O)O")
    assert qed_score("not a molecule") is None


def test_compute_objective_values_reuses_the_filters_descriptors():
    """The values must be the filters module's own, not a reimplementation."""
    values = compute_objective_values("CC(=O)Oc1ccccc1C(=O)O")
    properties = compute_properties("CC(=O)Oc1ccccc1C(=O)O")
    for name in PROPERTY_DESCRIPTORS:
        assert values[name] == pytest.approx(properties[name])
    assert values["sa_score"] == pytest.approx(sa_score("CC(=O)Oc1ccccc1C(=O)O"))


def test_compute_objective_values_computes_only_what_is_asked_for():
    """A narrow request must not carry the rest of the table along."""
    assert set(compute_objective_values("CCO", ["qed"])) == {"qed"}
    assert set(compute_objective_values("CCO", ["clogp", "sa_score"])) == {
        "clogp", "sa_score"}


def test_an_unparseable_structure_becomes_nan_everywhere():
    """
    A broken SMILES must yield NaN, not an exception and not a good score.

    NaN is what ``ParetoRanker``'s ``nan_policy`` is there to handle; a zero or
    a missing key would make a failed parse look like a legitimate extreme.
    """
    values = compute_objective_values("this is not a smiles")
    assert set(values) == set(DESCRIPTOR_NAMES)
    assert all(np.isnan(value) for value in values.values())


def test_unknown_descriptor_names_are_refused():
    """A typo must name the available descriptors rather than ranking on nothing."""
    with pytest.raises(ValueError, match="Unknown molecular descriptor"):
        compute_objective_values("CCO", ["logp"])
    with pytest.raises(ValueError, match="Unknown molecular descriptor"):
        descriptor_step(names=["druglikeness"])
    with pytest.raises(ValueError, match="Unknown molecular descriptor"):
        molecular_objectives(maximize=["qed"], minimize=["nonsense"])


def test_objectives_refuse_a_contradictory_direction():
    """The same descriptor cannot be maximised and minimised at once."""
    with pytest.raises(ValueError, match="both directions"):
        molecular_objectives(maximize=["qed", "clogp"], minimize=["clogp"])
    with pytest.raises(ValueError, match="No objectives requested"):
        molecular_objectives()


def test_objectives_fall_back_to_the_convention_with_a_warning(caplog):
    """A bare descriptor name takes its conventional direction, loudly."""
    with caplog.at_level("WARNING"):
        objectives = molecular_objectives(names=["sa_score", "qed"])
    assert [(o.column, o.direction) for o in objectives] == [
        ("sa_score", MINIMIZE), ("qed", MAXIMIZE)]
    assert "without a direction" in caplog.text


def test_descriptor_step_adds_only_the_requested_columns():
    """The step is additive and leaves everything else as it was."""
    frame = pd.DataFrame({"smiles": PANEL, "existing": [1, 2, 3]})
    out = descriptor_step(names=["qed", "sa_score"])(frame)
    assert list(out.columns) == ["smiles", "existing", "qed", "sa_score"]
    assert out["existing"].tolist() == [1, 2, 3]
    assert out["sa_score"].between(1.0, 10.0).all()


def test_descriptor_step_leaves_an_existing_column_alone_unless_told_to_overwrite():
    """A user-supplied oracle column of the same name must win by default."""
    frame = pd.DataFrame({"smiles": PANEL, "qed": [0.1, 0.2, 0.3]})
    assert descriptor_step(names=["qed"])(frame)["qed"].tolist() == [0.1, 0.2, 0.3]
    overwritten = descriptor_step(names=["qed"], overwrite=True)(frame)["qed"]
    assert overwritten.tolist() != [0.1, 0.2, 0.3]


def test_descriptor_step_requires_its_smiles_column_and_tolerates_emptiness():
    """A missing SMILES column is a configuration error; an empty frame is not."""
    with pytest.raises(KeyError, match="needs column 'smiles'"):
        descriptor_step(names=["qed"])(pd.DataFrame({"structure": PANEL}))
    empty = pd.DataFrame(columns=["smiles"])
    assert descriptor_step(names=["qed"])(empty) is empty


def test_descriptor_step_caches_repeated_structures(monkeypatch):
    """
    A population holding the same structure twice is parsed once.

    A genetic algorithm regenerates identical structures constantly, so this
    cache is most of the step's cost; the test counts the actual calls.
    """
    calls = []
    import pepflex.molecule.objectives as objectives_module
    original = objectives_module.compute_objective_values

    def counting(obj, names=DESCRIPTOR_NAMES):
        calls.append(obj)
        return original(obj, names)

    monkeypatch.setattr(objectives_module, "compute_objective_values", counting)
    frame = pd.DataFrame({"smiles": ["CCO", "CCO", "CCO", "Oc1ccccc1"]})
    out = descriptor_step(names=["qed"])(frame)
    assert len(calls) == 2
    assert out["qed"].nunique() == 2


def test_molecular_pareto_ranker_is_a_configured_pareto_ranker():
    """The convenience must produce a real ranker over the named columns."""
    ranker = molecular_pareto_ranker(maximize=["qed"], minimize=["sa_score", "clogp"])
    assert isinstance(ranker, ParetoRanker)
    assert ranker.columns == ["qed", "sa_score", "clogp"]
    assert ranker.directions == [MAXIMIZE, MINIMIZE, MINIMIZE]
    # A bound classmethod is a fresh object on each access, so compare what it
    # wraps rather than its identity.
    assert ranker.individual_factory.__func__ is Molecule.from_dict.__func__


def test_molecular_pareto_evaluation_defaults_to_the_standard_objective_set():
    """With nothing named, the default three-objective set is used."""
    steps, ranker = molecular_pareto_evaluation()
    assert [(o.column, o.direction) for o in ranker.objectives] == [
        ("qed", MAXIMIZE), ("sa_score", MINIMIZE), ("molecular_weight", MINIMIZE)]
    assert [name for name, _ in DEFAULT_MOLECULAR_OBJECTIVES] == ranker.columns
    assert len(steps) == 1 and steps[0].__name__ == "molecular_descriptors"


def test_molecular_pareto_evaluation_runs_extra_steps_first():
    """Extra steps see the frame before the descriptors are computed."""
    seen = {}

    def record(df):
        seen["columns"] = list(df.columns)
        return df

    steps, ranker = molecular_pareto_evaluation(
        maximize=["qed"], extra_steps=[record])
    molecules = [Molecule(smiles) for smiles in PANEL]
    Evaluator(evaluation_pipeline=steps, ranker_function=ranker).evaluate(molecules)
    assert "qed" not in seen["columns"]
    assert "qed" in ranker.last_frame.columns


def test_the_whole_molecular_pipeline_ranks_real_molecules():
    """End to end: molecules in, Pareto-ordered molecules and scores out."""
    steps, ranker = molecular_pareto_evaluation(
        maximize=["qed"], minimize=["sa_score", "molecular_weight"])
    molecules = [Molecule(smiles) for smiles in PANEL]
    ranked, scores = Evaluator(evaluation_pipeline=steps,
                               ranker_function=ranker).evaluate(molecules)

    assert len(ranked) == len(scores) == len(PANEL)
    assert all(isinstance(individual, Molecule) for individual in ranked)
    assert scores == sorted(scores, reverse=True)
    assert ranker.last_frame["pareto_front"].is_monotonic_increasing


def test_an_invalid_molecule_in_the_population_ranks_last():
    """
    A structure whose descriptors fail must not be ranked as non-dominated.

    The frame is built by hand with an unparseable SMILES so that the descriptor
    step produces NaN for that row, which is exactly what a failed oracle call
    would do in a real run.
    """
    frame = pd.DataFrame({"smiles": PANEL + ["@@@"]})
    steps, ranker = molecular_pareto_evaluation(maximize=["qed"], minimize=["sa_score"])
    enriched = steps[0](frame)
    assert enriched.loc[3, ["qed", "sa_score"]].isna().all()

    _, scores = ranker(enriched)
    annotated = ranker.last_frame
    assert annotated["smiles"].tolist()[-1] == "@@@"
    assert scores[-1] == min(scores)
