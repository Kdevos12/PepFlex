# -*- coding: utf-8 -*-

"""
Tests for the declarative configuration layer.

Four things are asserted here, in increasing order of what they prove:

1. **Validation** accepts every well-formed configuration and rejects every
   malformed one *with a message naming the offending key*, which is the whole
   difference between a usable error and ``KeyError: 'graph_mutat'``.
2. **The trust model** holds: a configuration cannot name an import path, and
   YAML cannot construct a Python object.
3. **Round-tripping** is exact, so a run's record is the run.
4. **Faithfulness**: a run driven entirely from a configuration file produces
   the identical population to the equivalent hand-wired imperative setup from
   the same seed. This is the test that makes the layer trustworthy rather than
   approximately right.
"""

import json
import os
import textwrap

import numpy as np
import pandas as pd
import pytest
import yaml

from pepflex.config import (SCHEMA_VERSION, ConfigError, FiltersConfig, PopulationConfig,
                            Provenance, RankerConfig, RunConfig, ScoringConfig,
                            StepConfig, StoppingConfig,
                            dump_config, dump_config_json, execute_run, load_config,
                            loads_config, operator_catalogue, register_scorer, scorer_names,
                            validate_config)
from pepflex.core.evaluator import Evaluator
from pepflex.core.operators import OPERATOR_REGISTRY
from pepflex.core.pool import PoolManager
from pepflex.core.round import RoundProcessor
from pepflex.molecule import GraphMutator, Molecule, default_filter_steps, graph_mutate
from pepflex.molecule.objectives import qed_score

EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "examples")

#: A minimal configuration that is valid, runs in well under a second, and
#: exercises every block: population, four step types, filters, scoring,
#: ranker and stopping.
MINIMAL_CONFIG = """
schema_version: 1
name: minimal
seed: 1
individual: molecule
population:
  smiles:
    - "CC(=O)Nc1ccc(O)cc1"
    - "c1ccc(-c2ccccc2)cc1"
round:
  steps:
    - type: mutation
      name: Mutate
      operator: graph_mutate
      probability: 1.0
      elitist: true
    - type: evaluation
      name: Score
    - type: truncation
      name: Truncate
      max_size: 4
      elite_size: 1
evaluation:
  filters:
    enabled: false
  scoring:
    - function: constant
      column: score
  ranker:
    kind: top_n
    column: score
    n_to_keep: 4
stopping:
  max_rounds: 1
"""


def write_config(tmp_path, text, name="config.yaml"):
    """
    Writes a configuration document to a temporary file.

    Args:
        tmp_path: pytest's temporary directory fixture.
        text (str): The document body.
        name (str): The file name.

    Returns:
        str: The absolute path written.
    """
    path = os.path.join(str(tmp_path), name)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(textwrap.dedent(text))
    return path


def config_dict(**overrides):
    """
    Returns :data:`MINIMAL_CONFIG` as a mutable mapping, with overrides applied.

    Args:
        **overrides: Top-level keys to replace.

    Returns:
        dict: The parsed configuration.
    """
    data = yaml.safe_load(MINIMAL_CONFIG)
    data.update(overrides)
    return data


# --------------------------------------------------------------------------
# Valid configurations load
# --------------------------------------------------------------------------

class TestValidConfigurations:
    """Well-formed configurations load into the objects they describe."""

    def test_minimal_config_loads(self):
        """A minimal configuration parses into a fully populated RunConfig."""
        config = loads_config(MINIMAL_CONFIG)
        assert config.name == "minimal"
        assert config.seed == 1
        assert config.individual == "molecule"
        assert len(config.population.smiles) == 2
        assert [step.type for step in config.steps] == [
            "mutation", "evaluation", "truncation"]
        assert config.evaluation.scoring[0].function == "constant"
        assert config.stopping.max_rounds == 1

    def test_minimal_config_builds(self):
        """Building a configuration yields a wired pool, processor and evaluator."""
        plan = loads_config(MINIMAL_CONFIG).build()
        assert plan.pool.get_pool_size() == 2
        assert isinstance(plan.processor, RoundProcessor)
        assert isinstance(plan.evaluator, Evaluator)
        assert len(plan.processor.round_pipeline) == 3
        assert plan.processor.generation_function is not None

    def test_json_is_accepted_because_it_is_yaml(self):
        """A JSON document loads, since JSON is a subset of YAML."""
        data = yaml.safe_load(MINIMAL_CONFIG)
        config = loads_config(json.dumps(data))
        assert config == loads_config(MINIMAL_CONFIG)

    def test_defaults_are_filled(self):
        """Omitted optional keys take their documented defaults."""
        data = config_dict()
        del data["evaluation"]["filters"]["enabled"]
        data["evaluation"]["filters"] = {}
        config = RunConfig.from_dict(data)
        filters = config.evaluation.filters
        assert filters.enabled is True
        assert filters.profile == "default"
        assert filters.unique is True
        assert filters.steps is None

    def test_explicit_filter_step_order(self):
        """The explicit filter form builds exactly the steps it names, in order."""
        data = config_dict()
        data["evaluation"]["filters"] = {
            "steps": ["uniqueness", "validity", "heavy_atoms"]}
        config = RunConfig.from_dict(data)
        steps = config.evaluation.filters.build()
        assert len(steps) == 3
        assert steps[0].__name__ == "filter_uniqueness"

    def test_pareto_ranker_builds(self):
        """A pareto ranker needs no scoring entry and builds a real ranker."""
        data = config_dict()
        data["evaluation"]["scoring"] = []
        data["evaluation"]["ranker"] = {"kind": "pareto", "maximize": ["qed"],
                                        "minimize": ["molecular_weight"]}
        plan = RunConfig.from_dict(data).build()
        assert plan.evaluator.ranker_function is not None

    def test_smiles_file_population(self, tmp_path):
        """A smiles_file is read relative to the configuration file."""
        smi = os.path.join(str(tmp_path), "start.smi")
        with open(smi, "w", encoding="utf-8") as handle:
            handle.write("# a comment\n\nCCO ethanol\nc1ccccc1 benzene\n")
        data = config_dict(population={"smiles_file": "start.smi"})
        path = write_config(tmp_path, yaml.safe_dump(data))
        config = load_config(path)
        assert config.population.resolve_smiles(config.base_dir) == ["CCO", "c1ccccc1"]

    def test_operator_params_are_forwarded(self):
        """operator_params reaches the operator through the mutation step."""
        data = config_dict()
        data["round"]["steps"][0] = {
            "type": "mutation", "name": "Decorate",
            "operator": "decorate_scaffold", "probability": 1.0,
            "operator_params": {"n_products": 2},
        }
        plan = RunConfig.from_dict(data).build()
        mutator = plan.processor.round_pipeline[0]["params"]["mutator"]
        assert mutator.params == {"n_products": 2}
        child = mutator.apply_mutations("O=C(Nc1ccccc1)c1ccncc1")
        assert isinstance(child, str)

    def test_registry_singletons_are_not_mutated(self):
        """Building a run copies the registered operator before setting its rng."""
        registered = OPERATOR_REGISTRY.get("graph_mutate")
        before = registered.rng
        plan = loads_config(MINIMAL_CONFIG).build()
        configured = plan.processor.round_pipeline[0]["params"]["mutator"]
        assert configured is not registered
        assert configured.rng is plan.rng
        assert registered.rng is before

    def test_non_elitist_mutation_uses_the_replacing_step(self):
        """elitist: false selects the replacing mutation step, and needs no truncation."""
        data = config_dict()
        data["round"]["steps"] = [
            {"type": "mutation", "name": "Mutate", "operator": "graph_mutate",
             "probability": 1.0, "elitist": False},
        ]
        plan = RunConfig.from_dict(data).build()
        step = plan.processor.round_pipeline[0]
        assert step["function"].__name__ == "_execute_mutation_step"


# --------------------------------------------------------------------------
# Invalid configurations fail with an actionable message
# --------------------------------------------------------------------------

class TestValidationErrors:
    """
    Every category of malformed configuration fails with the key named.

    Each case asserts on the *message*, not merely on the exception type: the
    point of this layer is that a typo tells the user what to fix.
    """

    def test_unknown_root_key_is_named_and_suggested(self):
        """A misspelled root key names itself and suggests the right one."""
        data = config_dict()
        data["evaluationn"] = {}
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        message = str(excinfo.value)
        assert "evaluationn" in message
        assert "Did you mean 'evaluation'?" in message

    def test_missing_seed_explains_why_it_is_required(self):
        """A configuration with no seed is refused, with the reason."""
        data = config_dict()
        del data["seed"]
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        assert "seed is required" in str(excinfo.value)
        assert "reproduce" in str(excinfo.value)

    def test_schema_version_from_the_future_is_refused(self):
        """A newer schema is refused rather than guessed at."""
        data = config_dict(schema_version=SCHEMA_VERSION + 1)
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        assert "schema_version" in str(excinfo.value)
        assert "Upgrade PepFlex" in str(excinfo.value)

    def test_missing_population_is_named(self):
        """A configuration with no starting structures names the key."""
        data = config_dict(population={})
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        assert "population" in str(excinfo.value)
        assert "smiles_file" in str(excinfo.value)

    def test_both_population_sources_is_refused(self):
        """Giving both smiles and smiles_file is an error, not a precedence rule."""
        data = config_dict(population={"smiles": ["CCO"], "smiles_file": "x.smi"})
        with pytest.raises(ConfigError, match="not both"):
            RunConfig.from_dict(data)

    def test_empty_smiles_list_is_refused(self):
        """An empty population list is named."""
        data = config_dict(population={"smiles": []})
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        assert "population.smiles" in str(excinfo.value)

    def test_unknown_operator_lists_the_real_registry_keys(self):
        """
        The headline case: a typo'd operator lists what is actually registered.

        This is the error the whole layer exists to replace.
        """
        data = config_dict()
        data["round"]["steps"][0]["operator"] = "graph_mutat"
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        message = str(excinfo.value)
        assert "round.steps[0].operator" in message
        assert "graph_mutat" in message
        assert "Did you mean 'graph_mutate'?" in message
        for key in OPERATOR_REGISTRY.names():
            assert key in message

    def test_crossover_operator_in_a_mutation_step_is_refused(self):
        """Naming a crossover where a mutator belongs lists the mutators."""
        data = config_dict()
        data["round"]["steps"][0]["operator"] = "graph_crossover"
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        assert "is a crossover, not a mutation operator" in str(excinfo.value)
        assert "graph_mutate" in str(excinfo.value)

    def test_mutation_operator_in_a_crossover_step_is_refused(self):
        """And the reverse, listing the crossovers."""
        data = config_dict()
        data["round"]["steps"].insert(1, {
            "type": "crossover", "name": "X", "operator": "graph_mutate",
            "num_crossovers": 2})
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        assert "not a crossover" in str(excinfo.value)
        assert "graph_crossover" in str(excinfo.value)

    def test_unknown_step_type_lists_the_types(self):
        """An unknown step type names it and lists the five real ones."""
        data = config_dict()
        data["round"]["steps"][0]["type"] = "mutaton"
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        message = str(excinfo.value)
        assert "round.steps[0].type" in message
        assert "Did you mean 'mutation'?" in message

    def test_unknown_step_key_is_named(self):
        """A misspelled step parameter is rejected, not silently ignored."""
        data = config_dict()
        data["round"]["steps"][0]["probabilty"] = 0.5
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        message = str(excinfo.value)
        assert "probabilty" in message
        assert "Did you mean 'probability'?" in message

    def test_missing_required_step_parameter_is_named(self):
        """A crossover step with no num_crossovers names that key."""
        data = config_dict()
        data["round"]["steps"].insert(1, {
            "type": "crossover", "name": "X", "operator": "graph_crossover"})
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        assert "num_crossovers is required" in str(excinfo.value)

    def test_probability_out_of_range_is_named(self):
        """A probability above 1 is refused with its bound."""
        data = config_dict()
        data["round"]["steps"][0]["probability"] = 1.5
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        assert "probability" in str(excinfo.value)
        assert "<= 1.0" in str(excinfo.value)

    def test_non_numeric_where_a_number_belongs(self):
        """A string where a number belongs names the key and the type."""
        data = config_dict()
        data["round"]["steps"][2]["max_size"] = "lots"
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        assert "max_size" in str(excinfo.value)
        assert "expected a number" in str(excinfo.value)

    def test_empty_step_list_is_refused(self):
        """A pipeline with no steps names round.steps and lists the types."""
        data = config_dict()
        data["round"]["steps"] = []
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        assert "round.steps" in str(excinfo.value)

    def test_unknown_filter_profile_lists_the_profiles(self):
        """An unknown physicochemical profile lists the real ones."""
        data = config_dict()
        data["evaluation"]["filters"] = {"profile": "leadlike"}
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        assert "lead_like" in str(excinfo.value)

    def test_unknown_filter_step_lists_the_steps(self):
        """An unknown named filter step lists the six real ones."""
        data = config_dict()
        data["evaluation"]["filters"] = {"steps": ["validity", "sa_scor"]}
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        message = str(excinfo.value)
        assert "evaluation.filters.steps[1]" in message
        assert "Did you mean 'sa_score'?" in message

    def test_inverted_heavy_atom_window_is_refused(self):
        """A window no molecule can pass is caught before the run starts."""
        data = config_dict()
        data["evaluation"]["filters"] = {"min_heavy_atoms": 40,
                                         "max_heavy_atoms": 10}
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        assert "no molecule can pass" in str(excinfo.value)

    def test_catalog_given_as_a_bare_string_is_refused(self):
        """A common YAML mistake gets the corrected spelling in the message."""
        data = config_dict()
        data["evaluation"]["filters"] = {"alert_catalogs": "PAINS"}
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        assert "['PAINS']" in str(excinfo.value)

    def test_unknown_scorer_lists_the_registered_ones(self):
        """An unknown scoring function lists what is registered and how to add one."""
        data = config_dict()
        data["evaluation"]["scoring"] = [{"function": "qedd"}]
        data["evaluation"]["ranker"] = {"kind": "top_n", "column": "qedd"}
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        message = str(excinfo.value)
        assert "Did you mean 'qed'?" in message
        assert "register_scorer" in message
        assert "--plugin" in message

    def test_ranker_column_nothing_produces_is_refused(self):
        """A top_n ranker pointing at a nonexistent column fails before the run."""
        data = config_dict()
        data["evaluation"]["ranker"] = {"kind": "top_n", "column": "docking"}
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        message = str(excinfo.value)
        assert "evaluation.ranker.column" in message
        assert "not produced by any scoring entry" in message

    def test_pareto_without_objectives_is_refused(self):
        """A pareto ranker with no objective lists the valid descriptors."""
        data = config_dict()
        data["evaluation"]["scoring"] = []
        data["evaluation"]["ranker"] = {"kind": "pareto"}
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        assert "at least one objective" in str(excinfo.value)

    def test_unknown_descriptor_lists_the_descriptors(self):
        """An unknown Pareto descriptor names it and lists the real ones."""
        data = config_dict()
        data["evaluation"]["scoring"] = []
        data["evaluation"]["ranker"] = {"kind": "pareto", "maximize": ["qeed"]}
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        assert "evaluation.ranker.maximize[0]" in str(excinfo.value)
        assert "Did you mean 'qed'?" in str(excinfo.value)

    def test_descriptor_in_both_directions_is_refused(self):
        """Asking to maximize and minimize the same descriptor is an error."""
        data = config_dict()
        data["evaluation"]["scoring"] = []
        data["evaluation"]["ranker"] = {"kind": "pareto", "maximize": ["qed"],
                                        "minimize": ["qed"]}
        with pytest.raises(ConfigError, match="both"):
            RunConfig.from_dict(data)

    def test_missing_max_rounds_is_named(self):
        """A stopping block with no round cap names the key."""
        data = config_dict(stopping={})
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        assert "stopping.max_rounds is required" in str(excinfo.value)

    def test_growth_without_truncation_is_refused(self):
        """An elitist pipeline with no truncation would grow without bound."""
        data = config_dict()
        data["round"]["steps"] = [
            {"type": "mutation", "name": "Mutate", "operator": "graph_mutate",
             "elitist": True},
            {"type": "evaluation", "name": "Score"},
        ]
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        message = str(excinfo.value)
        assert "grows the pool" in message
        assert "truncation" in message

    def test_truncation_without_evaluation_is_refused(self):
        """Truncating with no scores would cull at random."""
        data = config_dict()
        data["round"]["steps"] = [
            {"type": "mutation", "name": "Mutate", "operator": "graph_mutate",
             "elitist": True},
            {"type": "truncation", "name": "Truncate", "max_size": 4},
        ]
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        assert "no scores to keep the best by" in str(excinfo.value)

    def test_evaluation_after_truncation_is_refused(self):
        """Evaluating after truncating leaves truncation with stale scores."""
        data = config_dict()
        data["round"]["steps"] = [
            {"type": "mutation", "name": "Mutate", "operator": "graph_mutate",
             "elitist": True},
            {"type": "truncation", "name": "Truncate", "max_size": 4},
            {"type": "evaluation", "name": "Score"},
        ]
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        assert "comes after the 'truncation' step" in str(excinfo.value)

    def test_peptide_individual_is_refused_for_now(self):
        """The unimplemented individual family fails with the valid options."""
        data = config_dict(individual="peptide")
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        assert "individual" in str(excinfo.value)
        assert "molecule" in str(excinfo.value)

    def test_non_mapping_root_is_refused(self):
        """A list at the document root is not a configuration."""
        with pytest.raises(ConfigError, match="expected a mapping"):
            loads_config("- a\n- b\n")

    def test_empty_document_is_refused(self):
        """An empty file is refused rather than treated as all-defaults."""
        with pytest.raises(ConfigError, match="empty"):
            loads_config("# nothing but a comment\n")

    def test_broken_yaml_is_refused(self):
        """Unparseable YAML names itself as such."""
        with pytest.raises(ConfigError, match="not valid YAML"):
            loads_config("key: [unclosed\n")

    def test_missing_file_is_refused(self, tmp_path):
        """A nonexistent configuration path is an actionable error."""
        with pytest.raises(ConfigError, match="not found"):
            load_config(os.path.join(str(tmp_path), "absent.yaml"))

    def test_unparseable_starting_smiles_is_caught_at_build(self):
        """A starting structure RDKit cannot read is a configuration error."""
        data = config_dict(population={"smiles": ["CCO", "not-a-molecule"]})
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data).build()
        assert "population.smiles[1]" in str(excinfo.value)

    def test_missing_smiles_file_is_caught_at_build(self, tmp_path):
        """A smiles_file that does not exist is named with its resolved path."""
        data = config_dict(population={"smiles_file": "nowhere.smi"})
        path = write_config(tmp_path, yaml.safe_dump(data))
        with pytest.raises(ConfigError) as excinfo:
            validate_config(path)
        assert "nowhere.smi" in str(excinfo.value)


# --------------------------------------------------------------------------
# The arbitrary-code-execution question
# --------------------------------------------------------------------------

class TestNoArbitraryCodeExecution:
    """
    A configuration may not cause an import, and YAML may not build objects.

    This is the security model stated in :mod:`pepflex.config`'s docstring,
    asserted rather than merely documented.
    """

    def test_dotted_scoring_path_is_rejected_with_the_reason(self):
        """A dotted scorer path is refused, and the message explains --plugin."""
        data = config_dict()
        data["evaluation"]["scoring"] = [{"function": "my_package.oracles:dock",
                                          "column": "score"}]
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        message = str(excinfo.value)
        assert "looks like a dotted import path" in message
        assert "--plugin" in message
        assert "register_scorer" in message

    def test_dotted_operator_path_is_rejected(self):
        """So is a dotted operator path."""
        data = config_dict()
        data["round"]["steps"][0]["operator"] = "pepflex.molecule.graph_mutate"
        with pytest.raises(ConfigError) as excinfo:
            RunConfig.from_dict(data)
        assert "dotted import path" in str(excinfo.value)

    def test_os_system_cannot_be_smuggled_in_as_a_scorer(self):
        """The obvious attack is refused before anything is imported."""
        data = config_dict()
        data["evaluation"]["scoring"] = [{"function": "os.system", "column": "score"}]
        with pytest.raises(ConfigError, match="dotted import path"):
            RunConfig.from_dict(data)

    def test_a_path_separator_is_refused_too(self):
        """A filesystem path where a key belongs is refused."""
        data = config_dict()
        data["evaluation"]["scoring"] = [{"function": "./evil.py", "column": "score"}]
        with pytest.raises(ConfigError, match="dotted import path"):
            RunConfig.from_dict(data)

    def test_yaml_python_object_tag_is_not_constructed(self):
        """
        ``!!python/object`` is refused, because loading uses safe_load.

        Were this ``yaml.load``, reading a configuration would be equivalent to
        executing it.
        """
        document = MINIMAL_CONFIG + "\nextra: !!python/object/apply:os.system ['true']\n"
        with pytest.raises(ConfigError, match="not valid YAML"):
            loads_config(document)

    def test_register_scorer_refuses_a_dotted_name(self):
        """The registry itself will not accept an import-path-shaped key."""
        with pytest.raises(ValueError, match="import path"):
            register_scorer("pkg.mod:fn", lambda smiles: 1.0)

    def test_register_scorer_refuses_a_non_callable(self):
        """A non-callable scorer is a programming error."""
        with pytest.raises(TypeError):
            register_scorer("not_callable", 42)

    def test_register_scorer_refuses_a_duplicate(self):
        """An accidental clash raises rather than silently replacing."""
        with pytest.raises(ValueError, match="already registered"):
            register_scorer("qed", lambda smiles: 1.0)

    def test_plugin_registered_scorer_becomes_namable(self):
        """
        The supported route works: register, then name it in the config.

        ``overwrite=True`` keeps the test re-runnable within one process.
        """
        register_scorer("test_plugin_scorer", lambda smiles: 0.5, overwrite=True)
        assert "test_plugin_scorer" in scorer_names()
        data = config_dict()
        data["evaluation"]["scoring"] = [{"function": "test_plugin_scorer",
                                          "column": "score"}]
        config = RunConfig.from_dict(data)
        assert config.evaluation.scoring[0].function == "test_plugin_scorer"


# --------------------------------------------------------------------------
# Round-tripping
# --------------------------------------------------------------------------

class TestRoundTrip:
    """A configuration survives serialization unchanged."""

    def test_dict_round_trip_is_exact(self):
        """config -> dict -> config returns an equal configuration."""
        config = loads_config(MINIMAL_CONFIG)
        again = RunConfig.from_dict(config.to_dict())
        assert again == config

    def test_yaml_round_trip_is_exact(self):
        """config -> YAML text -> config returns an equal configuration."""
        config = loads_config(MINIMAL_CONFIG)
        text = dump_config(config, refresh_provenance=False)
        assert loads_config(text) == config

    def test_json_round_trip_is_exact(self):
        """The JSON serialization round-trips too."""
        config = loads_config(MINIMAL_CONFIG)
        assert loads_config(dump_config_json(config, refresh_provenance=False)) == config

    def test_round_trip_is_idempotent_on_the_examples(self):
        """Every shipped example round-trips, defaults and all."""
        for name in ("small_molecule_qed.yaml", "scaffold_constrained.yaml"):
            config = load_config(os.path.join(EXAMPLES_DIR, name))
            assert RunConfig.from_dict(config.to_dict()) == config

    def test_serialization_is_normalized(self):
        """
        The written form states every default explicitly.

        That is what makes the file saved beside a run's results a complete
        record rather than the subset its author happened to type.
        """
        config = loads_config(MINIMAL_CONFIG)
        data = config.to_dict()
        assert set(data) == {"schema_version", "name", "seed", "individual",
                             "population", "round", "evaluation", "stopping",
                             "provenance"}
        filters = data["evaluation"]["filters"]
        for key in ("enabled", "profile", "min_heavy_atoms", "max_heavy_atoms",
                    "max_sa_score", "alert_catalogs", "unique", "smiles_column"):
            assert key in filters
        assert data["stopping"]["patience"] is None

    def test_dumped_file_is_loadable(self, tmp_path):
        """dump_config writes a file load_config accepts."""
        config = loads_config(MINIMAL_CONFIG)
        path = os.path.join(str(tmp_path), "out.yaml")
        dump_config(config, path)
        assert load_config(path).seed == config.seed

    def test_provenance_is_recorded_on_dump(self):
        """A dumped configuration always carries provenance."""
        text = dump_config(loads_config(MINIMAL_CONFIG))
        data = yaml.safe_load(text)
        provenance = data["provenance"]
        assert provenance["pepflex_version"]
        assert provenance["rdkit_version"]
        assert provenance["python_version"]
        assert provenance["created"]

    def test_provenance_drift_warns_rather_than_failing(self, tmp_path, caplog):
        """A configuration recorded under another RDKit loads with a warning."""
        data = config_dict()
        data["provenance"] = {"pepflex_version": "0.0.1",
                              "rdkit_version": "1066.01.1"}
        path = write_config(tmp_path, yaml.safe_dump(data))
        with caplog.at_level("WARNING", logger="pepflex.config"):
            config = load_config(path)
        assert config.provenance.rdkit_version == "1066.01.1"
        assert any("may not reproduce" in record.message for record in caplog.records)

    def test_base_dir_is_not_part_of_the_document(self):
        """Where the file lives is not what it says, so it is excluded."""
        a = loads_config(MINIMAL_CONFIG, base_dir="/one")
        b = loads_config(MINIMAL_CONFIG, base_dir="/two")
        assert a == b
        assert "base_dir" not in a.to_dict()


# --------------------------------------------------------------------------
# Faithfulness: config-driven == imperative, from the same seed
# --------------------------------------------------------------------------

FAITHFULNESS_SMILES = [
    "CC(=O)Nc1ccc(O)cc1",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "O=C(O)c1ccccc1OC(C)=O",
    "c1ccc(-c2ccccc2)cc1",
]

FAITHFULNESS_SEED = 2026

FAITHFULNESS_CONFIG = """
schema_version: 1
name: faithfulness
seed: 2026
individual: molecule
population:
  smiles:
    - "CC(=O)Nc1ccc(O)cc1"
    - "CC(C)Cc1ccc(C(C)C(=O)O)cc1"
    - "O=C(O)c1ccccc1OC(C)=O"
    - "c1ccc(-c2ccccc2)cc1"
round:
  steps:
    - type: mutation
      name: Graph-GA mutation
      operator: graph_mutate
      probability: 0.9
      elitist: true
    - type: crossover
      name: Graph-GA crossover
      operator: graph_crossover
      num_crossovers: 6
      probability_per_pair: 0.8
    - type: evaluation
      name: Filter and score
    - type: replenishment
      name: Replenish
      target_size: 8
    - type: truncation
      name: Keep the best
      max_size: 8
      elite_size: 1
evaluation:
  filters:
    max_sa_score: 4.5
  scoring:
    - function: qed
      column: qed
  ranker:
    kind: top_n
    column: qed
    direction: maximize
    n_to_keep: 8
stopping:
  max_rounds: 3
"""


def _imperative_run():
    """
    Wires and runs the same experiment by hand, the way the README does.

    Nothing from :mod:`pepflex.config` is used here: the pool, the evaluator,
    the mutator, the five pipeline steps and the generation function are all
    built with the plain library API, from the same seed. If the configuration
    layer is faithful, this produces the identical population.

    Returns:
        List[str]: The final pool's SMILES, in pool order.
    """
    rng = np.random.default_rng(FAITHFULNESS_SEED)

    pool = PoolManager(individual_cls=Molecule)
    for index, smiles in enumerate(FAITHFULNESS_SMILES):
        pool.add_individual(Molecule(smiles, source_generation_params={
            "type": "initial", "index": index}))

    def add_qed(df: pd.DataFrame) -> pd.DataFrame:
        """Evaluator step writing the QED column."""
        if df is None or df.empty:
            return df
        df = df.copy()
        values = []
        for smiles in df["smiles"]:
            score = qed_score(smiles)
            values.append(0.0 if score is None else float(score))
        df["qed"] = values
        return df

    def rank_by_qed(df: pd.DataFrame):
        """Ranker keeping the eight best by QED."""
        if df is None or df.empty:
            return [], None
        ordered = df.sort_values("qed", ascending=False, kind="mergesort").head(8)
        return ([Molecule.from_dict(row.to_dict()) for _, row in ordered.iterrows()],
                [float(value) for value in ordered["qed"].tolist()])

    evaluator = Evaluator(
        evaluation_pipeline=list(default_filter_steps(max_sa_score=4.5)) + [add_qed],
        ranker_function=rank_by_qed,
    )

    processor = RoundProcessor(rng=rng)
    processor.set_generation_function(
        lambda count: [
            Molecule(FAITHFULNESS_SMILES[int(rng.integers(len(FAITHFULNESS_SMILES)))],
                     source_generation_params={"type": "replenishment"})
            for _ in range(count)])

    processor.add_pipeline_step(
        "mutation", processor._execute_elitist_mutation_step, "Graph-GA mutation",
        mutator=GraphMutator(graph_mutate, rng=rng), probability_of_application=0.9)
    processor.add_pipeline_step(
        "crossover", processor._execute_crossover_step, "Graph-GA crossover",
        num_crossovers=6, crossover_probability_per_pair=0.8,
        crossover_function=_state_graph_crossover())
    processor.add_pipeline_step(
        "evaluation", processor._execute_evaluation_step, "Filter and score",
        evaluator_instance=evaluator)
    processor.add_pipeline_step(
        "replenishment", processor._execute_replenishment_step, "Replenish",
        target_size=8)
    processor.add_pipeline_step(
        "truncation", processor._execute_truncation_step, "Keep the best",
        max_size=8, elite_size=1)

    for index in range(1, 4):
        pool, _ = processor.run_round(pool, round_name=f"faithfulness_round_{index}")
    return [individual.get_state() for individual in pool.get_all_individuals()]


def _state_graph_crossover():
    """
    Builds the state-level crossover the imperative setup passes by hand.

    The registered ``graph_crossover`` operator takes and returns ``Molecule``
    objects, whereas the round processor's crossover step speaks states, so
    both the configuration layer and this hand-written setup need the same
    two-line adapter. Writing it out here rather than importing the private one
    keeps the comparison honest.

    Returns:
        Callable: ``(state_a, state_b, rng) -> List[state]``.
    """
    operator = OPERATOR_REGISTRY.get("graph_crossover")

    def crossover(state_a, state_b, rng):
        children = operator(Molecule.from_state(state_a),
                            Molecule.from_state(state_b), rng)
        return [child.get_state() for child in children]

    return crossover


class TestFaithfulness:
    """A config-driven run equals the hand-wired one from the same seed."""

    def test_config_driven_run_matches_the_imperative_setup(self):
        """
        The proof that this layer is a faithful front end.

        Three rounds of Graph-GA mutation, crossover, filtering, QED scoring,
        replenishment and elitist truncation, run twice from seed 2026: once
        from a configuration file and once from hand-written library calls. The
        two final populations must be identical, molecule for molecule and in
        the same order.
        """
        plan = loads_config(FAITHFULNESS_CONFIG).build()
        pool, logs, results = execute_run(plan)
        from_config = [individual.get_state()
                       for individual in pool.get_all_individuals()]

        from_code = _imperative_run()

        assert from_config == from_code
        assert len(from_config) == 8
        assert len(results) == 3
        assert not logs.empty

    def test_the_same_config_run_twice_is_identical(self):
        """The seed alone fixes the run, so two runs agree exactly."""
        first = execute_run(loads_config(FAITHFULNESS_CONFIG).build())[0]
        second = execute_run(loads_config(FAITHFULNESS_CONFIG).build())[0]
        assert ([i.get_state() for i in first.get_all_individuals()]
                == [i.get_state() for i in second.get_all_individuals()])

    def test_a_different_seed_gives_a_different_run(self):
        """And a different seed does not, which is what makes the seed load-bearing."""
        data = yaml.safe_load(FAITHFULNESS_CONFIG)
        data["seed"] = 99
        other = execute_run(RunConfig.from_dict(data).build())[0]
        baseline = execute_run(loads_config(FAITHFULNESS_CONFIG).build())[0]
        assert ([i.get_state() for i in other.get_all_individuals()]
                != [i.get_state() for i in baseline.get_all_individuals()])


# --------------------------------------------------------------------------
# Stopping conditions
# --------------------------------------------------------------------------

class TestStopping:
    """The stopping condition is honoured."""

    def test_max_rounds_is_the_cap(self):
        """A run executes exactly max_rounds rounds when nothing stops it early."""
        data = config_dict()
        data["stopping"] = {"max_rounds": 3}
        _, _, results = execute_run(RunConfig.from_dict(data).build())
        assert [r.index for r in results] == [1, 2, 3]

    def test_target_score_stops_early(self):
        """A reachable target score ends the run at the first round that meets it."""
        data = config_dict()
        data["stopping"] = {"max_rounds": 5, "target_score": 0.5}
        _, _, results = execute_run(RunConfig.from_dict(data).build())
        assert len(results) == 1
        assert results[0].best_score == pytest.approx(1.0)

    def test_patience_stops_a_stalled_run(self):
        """A constant scorer never improves, so patience fires on schedule."""
        data = config_dict()
        data["stopping"] = {"max_rounds": 9, "patience": 2}
        _, _, results = execute_run(RunConfig.from_dict(data).build())
        assert len(results) == 3

    def test_a_run_without_scoring_reports_no_best_score(self):
        """With a pareto ranker and no scoring entry, best_score is None."""
        data = config_dict()
        data["evaluation"]["scoring"] = []
        data["evaluation"]["ranker"] = {"kind": "pareto", "maximize": ["qed"]}
        _, _, results = execute_run(RunConfig.from_dict(data).build())
        assert results[0].best_score is None


# --------------------------------------------------------------------------
# The shipped examples
# --------------------------------------------------------------------------

class TestShippedExamples:
    """The examples in ``examples/`` are valid and actually run."""

    @pytest.mark.parametrize("name", ["small_molecule_qed.yaml",
                                      "scaffold_constrained.yaml"])
    def test_example_validates(self, name):
        """Each example loads and builds."""
        config = validate_config(os.path.join(EXAMPLES_DIR, name))
        assert config.seed is not None
        assert config.steps

    def test_small_molecule_example_runs(self):
        """The README's small-molecule run, driven from its configuration."""
        config = load_config(os.path.join(EXAMPLES_DIR, "small_molecule_qed.yaml"))
        pool, _, results = execute_run(config.build())
        assert len(results) == 5
        assert pool.get_pool_size() == 12
        assert results[-1].best_score is not None
        assert all(individual.is_valid for individual in pool.get_all_individuals())

    def test_scaffold_example_runs_and_keeps_the_scaffold(self):
        """
        The scaffold-constrained run holds its constraint.

        ``decorate_scaffold`` freezes the Bemis-Murcko core, so every survivor
        must share the hit's scaffold. Replenishment reintroduces the hit
        itself, which has the same scaffold by definition.
        """
        config = load_config(os.path.join(EXAMPLES_DIR, "scaffold_constrained.yaml"))
        hit_scaffold = Molecule("O=C(Nc1ccccc1)c1ccncc1").scaffold
        pool, _, results = execute_run(config.build())
        assert results
        assert pool.get_pool_size() > 0
        for individual in pool.get_all_individuals():
            assert individual.scaffold == hit_scaffold

    def test_plugin_example_needs_its_plugin(self):
        """The plugin example is rejected without --plugin, and valid with it."""
        path = os.path.join(EXAMPLES_DIR, "plugin_scorer.yaml")
        if "ring_density" not in scorer_names():
            with pytest.raises(ConfigError) as excinfo:
                load_config(path)
            assert "ring_density" in str(excinfo.value)
            assert "--plugin" in str(excinfo.value)
        from pepflex.config import load_plugin
        load_plugin(os.path.join(EXAMPLES_DIR, "custom_scorer.py"))
        config = validate_config(path)
        assert config.evaluation.scoring[0].function == "ring_density"


# --------------------------------------------------------------------------
# The operator catalogue
# --------------------------------------------------------------------------

class TestOperatorCatalogue:
    """``list-operators`` has real data behind it."""

    def test_every_registered_operator_appears_exactly_once(self):
        """The catalogue partitions the registry; nothing is lost or duplicated."""
        catalogue = operator_catalogue()
        listed = [entry["name"] for entries in catalogue.values() for entry in entries]
        assert sorted(listed) == OPERATOR_REGISTRY.names()
        assert len(listed) == len(set(listed))

    def test_optional_families_declare_their_extra(self):
        """The SELFIES and CReM families name the pip extra they need."""
        catalogue = operator_catalogue()
        extras = {entry["name"]: entry["extra"]
                  for entries in catalogue.values() for entry in entries}
        assert extras["selfies_point_mutation"] == "selfies"
        assert extras["crem_mutate"] == "crem"
        assert extras["graph_mutate"] is None

    def test_kinds_match_the_registry(self):
        """Each entry's kind agrees with the registered object's base class."""
        catalogue = operator_catalogue()
        for entries in catalogue.values():
            for entry in entries:
                operator = OPERATOR_REGISTRY.get(entry["name"])
                assert entry["kind"] in ("mutation", "crossover")
                if entry["kind"] == "mutation":
                    assert hasattr(operator, "apply_mutations")


# --------------------------------------------------------------------------
# Dataclass-level details
# --------------------------------------------------------------------------

class TestSchemaObjects:
    """The dataclasses behave as the schema documents them."""

    def test_provenance_current_captures_the_environment(self):
        """Provenance.current() reports real versions."""
        provenance = Provenance.current()
        assert provenance.pepflex_version
        assert provenance.rdkit_version
        assert provenance.python_version.count(".") == 2

    def test_filters_disabled_builds_no_steps(self):
        """A disabled filter block contributes nothing to the pipeline."""
        assert FiltersConfig(enabled=False).build() == []

    def test_filters_preset_builds_the_default_chain(self):
        """The preset form builds the same number of steps as the library helper."""
        built = FiltersConfig().build()
        assert len(built) == len(default_filter_steps())

    def test_max_sa_score_null_skips_the_sa_step(self):
        """Explicitly null max_sa_score drops the SA filter."""
        config = FiltersConfig.from_dict({"max_sa_score": None})
        assert config.max_sa_score is None
        assert len(config.build()) == len(default_filter_steps(max_sa_score=None))

    def test_scoring_column_defaults_to_the_function_name(self):
        """An entry with no column writes to a column named after the function."""
        entry = ScoringConfig.from_dict({"function": "qed"}, "evaluation.scoring[0]")
        assert entry.column == "qed"

    def test_scoring_step_uses_on_error_for_unscorable_rows(self):
        """A molecule the scorer cannot handle gets the configured fallback."""
        entry = ScoringConfig(function="qed", column="qed", on_error=-1.0)
        step = entry.build("smiles")
        frame = step(pd.DataFrame({"smiles": ["CCO", "not-a-molecule"]}))
        assert frame["qed"].tolist()[1] == -1.0

    def test_population_resolve_rejects_an_empty_file(self, tmp_path):
        """A SMILES file of comments only is an error, not an empty population."""
        path = os.path.join(str(tmp_path), "empty.smi")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("# only a comment\n\n")
        config = PopulationConfig(smiles_file="empty.smi")
        with pytest.raises(ConfigError, match="contains no"):
            config.resolve_smiles(str(tmp_path))

    def test_stopping_defaults(self):
        """The stopping block's optional fields default to None."""
        stopping = StoppingConfig.from_dict({"max_rounds": 2})
        assert stopping.target_score is None
        assert stopping.patience is None

    def test_minimizing_ranker_negates_its_scores_for_truncation(self):
        """
        A minimizing run hands negated scores to the truncation step.

        ``_execute_truncation_step`` keeps the *highest* scores, so a run
        minimizing molecular weight must invert them or truncation would keep
        the heaviest molecules.
        """
        data = config_dict()
        data["evaluation"]["scoring"] = [{"function": "molecular_weight",
                                          "column": "mw"}]
        data["evaluation"]["ranker"] = {"kind": "top_n", "column": "mw",
                                        "direction": "minimize", "n_to_keep": 4}
        ranker = RunConfig.from_dict(data).evaluation.ranker.build()
        frame = pd.DataFrame({"smiles": ["CCO", "c1ccccc1"], "mw": [46.0, 78.0]})
        individuals, scores = ranker(frame)
        assert [i.get_state() for i in individuals] == ["CCO", "c1ccccc1"]
        assert scores == [-46.0, -78.0]


# --------------------------------------------------------------------------
# Faithfulness again, with the keys the schema used to reject
# --------------------------------------------------------------------------

QUOTA_FAITHFULNESS_CONFIG = """
schema_version: 1
name: quota-faithfulness
seed: 2026
individual: molecule
population:
  smiles:
    - "CC(=O)Nc1ccc(O)cc1"
    - "CC(C)Cc1ccc(C(C)C(=O)O)cc1"
    - "O=C(O)c1ccccc1OC(C)=O"
    - "c1ccc(-c2ccccc2)cc1"
round:
  steps:
    - type: mutation
      name: Graph-GA mutation
      operator: graph_mutate
      probability: 0.9
      elitist: true
    - type: crossover
      name: Graph-GA crossover
      operator: graph_crossover
      num_crossovers: 6
      probability_per_pair: 0.8
    - type: evaluation
      name: Filter and score
    - type: truncation
      name: Keep the best, two per scaffold
      max_size: 8
      elite_size: 1
      diversity_quota: 2
      diversity_key: scaffold
      diversity_backfill: round_robin
evaluation:
  filters:
    max_sa_score: 4.5
  scoring:
    - function: qed
      column: qed
    - function: sa_score
      column: sa_score
  ranker:
    kind: pareto
    maximize:
      - qed
    minimize:
      - sa_score
    n_to_keep: 16
    score_mode: fitness
    nan_policy: worst
stopping:
  max_rounds: 3
"""


def _imperative_quota_run():
    """
    The hand-wired twin of :data:`QUOTA_FAITHFULNESS_CONFIG`.

    Same seed, same four steps, same scaffold quota and same Pareto ranker with
    the same ``nan_policy``, built from the plain library API.

    Returns:
        List[str]: The final pool's SMILES, in pool order.
    """
    from pepflex.molecule.diversity_keys import scaffold_key
    from pepflex.molecule.objectives import molecular_pareto_ranker

    rng = np.random.default_rng(FAITHFULNESS_SEED)

    pool = PoolManager(individual_cls=Molecule)
    for index, smiles in enumerate(FAITHFULNESS_SMILES):
        pool.add_individual(Molecule(smiles, source_generation_params={
            "type": "initial", "index": index}))

    def add_columns(df: pd.DataFrame) -> pd.DataFrame:
        """Evaluator step writing the two objective columns."""
        if df is None or df.empty:
            return df
        df = df.copy()
        from pepflex.molecule.filters import sa_score as compute_sa

        qed_values = []
        sa_values = []
        for smiles in df["smiles"]:
            score = qed_score(smiles)
            qed_values.append(0.0 if score is None else float(score))
            sa = compute_sa(smiles)
            sa_values.append(0.0 if sa is None else float(sa))
        df["qed"] = qed_values
        df["sa_score"] = sa_values
        return df

    evaluator = Evaluator(
        evaluation_pipeline=list(default_filter_steps(max_sa_score=4.5)) + [add_columns],
        ranker_function=molecular_pareto_ranker(
            maximize=("qed",), minimize=("sa_score",), n_to_keep=16,
            score_mode="fitness", nan_policy="worst"),
    )

    processor = RoundProcessor(rng=rng)
    processor.add_pipeline_step(
        "mutation", processor._execute_elitist_mutation_step, "Graph-GA mutation",
        mutator=GraphMutator(graph_mutate, rng=rng), probability_of_application=0.9)
    processor.add_pipeline_step(
        "crossover", processor._execute_crossover_step, "Graph-GA crossover",
        num_crossovers=6, crossover_probability_per_pair=0.8,
        crossover_function=_state_graph_crossover())
    processor.add_pipeline_step(
        "evaluation", processor._execute_evaluation_step, "Filter and score",
        evaluator_instance=evaluator)
    processor.add_pipeline_step(
        "truncation", processor._execute_truncation_step, "Keep the best, two per scaffold",
        max_size=8, elite_size=1, diversity_quota=2,
        diversity_key=scaffold_key, diversity_backfill="round_robin")

    for index in range(1, 4):
        pool, _ = processor.run_round(pool, round_name=f"quota_round_{index}")
    return [individual.get_state() for individual in pool.get_all_individuals()]


class TestDiversityQuotaAndNanPolicyInConfig:
    """
    The schema gaps of item 5, closed and exercised end to end.

    Both of these were *verified* rejections before: a truncation step raised
    ``unknown key 'diversity_quota'`` and listed only ``['elite_size',
    'max_size', 'name', 'type']``, and a Pareto ranker block accepted no
    ``nan_policy``. The first is the single feature with the strongest measured
    evidence behind it and the first thing a reader of the README's validation
    section tries; the second is what a user needs the moment a similarity or a
    descriptor can come back NaN.
    """

    def test_the_truncation_keys_are_accepted_and_normalised(self):
        """Accepted, defaulted and round-tripped."""
        step = StepConfig.from_dict(
            {"type": "truncation", "max_size": 50, "diversity_quota": 2},
            "round.steps[4]")
        assert step.params["diversity_quota"] == 2
        assert step.params["diversity_key"] == "scaffold"
        assert step.params["diversity_backfill"] == "score"
        assert StepConfig.from_dict(step.to_dict(), "round.steps[4]") == step

    def test_an_unknown_diversity_key_lists_the_valid_ones(self):
        """An unknown value must name the alternatives, as everywhere here."""
        with pytest.raises(ConfigError) as excinfo:
            StepConfig.from_dict(
                {"type": "truncation", "max_size": 50, "diversity_quota": 2,
                 "diversity_key": "murcko"}, "round.steps[4]")
        message = str(excinfo.value)
        assert "diversity_key" in message
        assert "scaffold" in message and "generic_scaffold" in message

    def test_a_diversity_key_cannot_be_an_import_path(self):
        """
        The trust boundary is not negotiable.

        ``diversity_key`` is a callable, and a configuration file may not name
        a callable to import -- the same rule that makes a dotted scorer path a
        ``ConfigError``. A path is therefore simply not a member of the closed
        set, and fails with the same message as any other unknown value.
        """
        for attempt in ("my_pkg.keys:scaffold", "pepflex.molecule.diversity_keys.scaffold_key"):
            with pytest.raises(ConfigError, match="diversity_key"):
                StepConfig.from_dict(
                    {"type": "truncation", "max_size": 50, "diversity_quota": 2,
                     "diversity_key": attempt}, "round.steps[4]")

    def test_an_unknown_backfill_mode_lists_the_valid_ones(self):
        """The third key, same treatment."""
        with pytest.raises(ConfigError) as excinfo:
            StepConfig.from_dict(
                {"type": "truncation", "max_size": 50, "diversity_backfill": "best"},
                "round.steps[4]")
        assert "round_robin" in str(excinfo.value)

    def test_the_nan_policy_is_accepted_and_round_trips(self):
        """A user who wants failures handled needs this key to exist."""
        ranker = RankerConfig.from_dict(
            {"kind": "pareto", "maximize": ["qed"], "nan_policy": "drop"})
        assert ranker.nan_policy == "drop"
        assert RankerConfig.from_dict(ranker.to_dict()) == ranker
        assert RankerConfig.from_dict(
            {"kind": "pareto", "maximize": ["qed"]}).nan_policy == "worst"

    def test_an_unknown_nan_policy_lists_the_valid_ones(self):
        """And an unknown one is rejected eagerly, naming the alternatives."""
        with pytest.raises(ConfigError) as excinfo:
            RankerConfig.from_dict(
                {"kind": "pareto", "maximize": ["qed"], "nan_policy": "best"})
        message = str(excinfo.value)
        assert "nan_policy" in message and "worst" in message and "drop" in message

    def test_the_nan_policy_reaches_the_built_ranker(self):
        """A key that validates but is not wired through is worse than absent."""
        ranker = RankerConfig.from_dict(
            {"kind": "pareto", "maximize": ["qed"], "nan_policy": "drop"}).build()
        assert ranker.nan_policy == "drop"

    def test_the_whole_config_round_trips_with_the_new_keys(self):
        """``from_dict(to_dict(cfg)) == cfg`` must still hold."""
        pytest.importorskip("yaml", reason="PyYAML not installed")
        config = loads_config(QUOTA_FAITHFULNESS_CONFIG)
        assert RunConfig.from_dict(config.to_dict()) == config
        truncation = config.steps[-1]
        assert truncation.params["diversity_quota"] == 2
        assert truncation.params["diversity_key"] == "scaffold"
        assert truncation.params["diversity_backfill"] == "round_robin"
        assert config.evaluation.ranker.nan_policy == "worst"

    def test_a_config_run_using_the_new_keys_matches_the_imperative_one(self):
        """
        Faithfulness, with the new keys actually exercised.

        A key that validates and round-trips but builds a different run than
        the hand-wired equivalent would be the worst of the three outcomes, so
        the quota, the diversity key, the backfill mode and the ``nan_policy``
        are all compared by running them.
        """
        pytest.importorskip("yaml", reason="PyYAML not installed")
        plan = loads_config(QUOTA_FAITHFULNESS_CONFIG).build()
        pool, _, results = execute_run(plan)
        from_config = [individual.get_state()
                       for individual in pool.get_all_individuals()]

        assert from_config == _imperative_quota_run()
        assert len(results) == 3
        assert from_config
