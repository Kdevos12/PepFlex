# -*- coding: utf-8 -*-

"""
Tests for the ``pepflex`` command-line interface.

Most cases call :func:`pepflex.cli.main` in-process, which is fast and lets
``capsys`` read the output. Several deliberately go through
``python -m pepflex`` as a **subprocess**, because that is the only way to test
the real entry point: argument dispatch, exit codes as the shell sees them,
logging going to stderr while progress goes to stdout, and output surviving a
pipe into a file.
"""

import json
import os
import subprocess
import sys
import textwrap

import pytest
import yaml

from pepflex import __version__
from pepflex.cli import build_parser, main
from pepflex.config import ConfigError
from pepflex.core.operators import OPERATOR_REGISTRY

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES_DIR = os.path.join(REPO_ROOT, "examples")

#: A configuration small enough to run inside a test: one round, no filters,
#: a constant score, two starting molecules.
TINY_CONFIG = """
schema_version: 1
name: tiny
seed: 3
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

#: A configuration whose operator key is misspelled.
BAD_CONFIG = TINY_CONFIG.replace("operator: graph_mutate",
                                 "operator: graph_mutat")


@pytest.fixture
def tiny_config(tmp_path):
    """
    Writes :data:`TINY_CONFIG` to a temporary file.

    Args:
        tmp_path: pytest's temporary directory fixture.

    Returns:
        str: The path written.
    """
    path = os.path.join(str(tmp_path), "tiny.yaml")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(textwrap.dedent(TINY_CONFIG))
    return path


@pytest.fixture
def bad_config(tmp_path):
    """
    Writes :data:`BAD_CONFIG` to a temporary file.

    Args:
        tmp_path: pytest's temporary directory fixture.

    Returns:
        str: The path written.
    """
    path = os.path.join(str(tmp_path), "bad.yaml")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(textwrap.dedent(BAD_CONFIG))
    return path


def run_cli(*args, cwd=None):
    """
    Invokes the real entry point as a subprocess.

    Args:
        *args: The command-line arguments after ``python -m pepflex``.
        cwd (Optional[str]): Working directory. Defaults to the repository root.

    Returns:
        subprocess.CompletedProcess: The finished process, output captured.
    """
    return subprocess.run(
        [sys.executable, "-m", "pepflex", *args],
        cwd=cwd or REPO_ROOT, capture_output=True, text=True, timeout=900,
    )


# --------------------------------------------------------------------------
# --version, --help and dispatch
# --------------------------------------------------------------------------

class TestEntryPoint:
    """The console script itself: version, help and exit codes."""

    def test_version_as_a_subprocess(self):
        """``python -m pepflex --version`` prints the package version, exit 0."""
        result = run_cli("--version")
        assert result.returncode == 0
        assert result.stdout.strip() == f"pepflex {__version__}"

    def test_version_in_process(self, capsys):
        """argparse's version action exits 0 through SystemExit."""
        with pytest.raises(SystemExit) as excinfo:
            main(["--version"])
        assert excinfo.value.code == 0
        assert __version__ in capsys.readouterr().out

    def test_no_command_prints_help(self, capsys):
        """Invoked bare, the CLI prints its help and succeeds."""
        assert main([]) == 0
        output = capsys.readouterr().out
        assert "run" in output
        assert "validate" in output
        assert "list-operators" in output

    def test_help_mentions_the_plugin_trust_model(self):
        """The top-level help states that a config cannot name an import path."""
        result = run_cli("--help")
        assert result.returncode == 0
        assert "--plugin" in result.stdout
        assert "import path" in result.stdout

    def test_unknown_command_is_a_usage_error(self):
        """An unknown subcommand exits 2, argparse's usage code."""
        result = run_cli("frobnicate")
        assert result.returncode == 2
        assert "usage:" in result.stderr

    def test_missing_required_argument_is_a_usage_error(self):
        """``run`` with no configuration path exits 2."""
        result = run_cli("run")
        assert result.returncode == 2

    def test_every_subcommand_has_help(self):
        """Each subcommand documents itself, which is this layer's only doc."""
        parser = build_parser()
        actions = [a for a in parser._actions if hasattr(a, "choices") and a.choices]
        subparsers = actions[0].choices
        assert set(subparsers) == {"run", "validate", "list-operators", "list-scorers"}
        for name, subparser in subparsers.items():
            text = subparser.format_help()
            assert "-v, --verbose" in text or "--verbose" in text
            assert text.strip()


# --------------------------------------------------------------------------
# validate
# --------------------------------------------------------------------------

class TestValidate:
    """``pepflex validate`` on good and bad configurations."""

    def test_valid_config_exits_zero(self, tiny_config, capsys):
        """A good configuration validates and summarizes itself."""
        assert main(["validate", tiny_config]) == 0
        output = capsys.readouterr().out
        assert "valid." in output
        assert "seed            : 3" in output
        assert "2 starting structures" in output

    def test_invalid_config_exits_three(self, bad_config, capsys):
        """A bad configuration exits 3, with the key and the real keys named."""
        assert main(["validate", bad_config]) == 3
        error = capsys.readouterr().err
        assert "configuration error" in error
        assert "graph_mutat" in error
        assert "graph_mutate" in error

    def test_missing_file_exits_three(self, tmp_path, capsys):
        """A nonexistent path is a configuration error, not a crash."""
        assert main(["validate", os.path.join(str(tmp_path), "nope.yaml")]) == 3
        assert "not found" in capsys.readouterr().err

    def test_validate_as_a_subprocess_good_and_bad(self, tiny_config, bad_config):
        """The real entry point returns the documented codes to the shell."""
        assert run_cli("validate", tiny_config).returncode == 0
        bad = run_cli("validate", bad_config)
        assert bad.returncode == 3
        assert "graph_mutate" in bad.stderr

    def test_validate_does_not_run_anything(self, tiny_config, tmp_path):
        """Validation writes no files and executes no round."""
        before = set(os.listdir(str(tmp_path)))
        assert main(["validate", tiny_config]) == 0
        assert set(os.listdir(str(tmp_path))) == before

    def test_print_resolved_emits_a_loadable_document(self, tiny_config, capsys):
        """--print-resolved prints the normalized configuration."""
        assert main(["validate", tiny_config, "--print-resolved"]) == 0
        output = capsys.readouterr().out
        document = output[output.index("schema_version:"):]
        data = yaml.safe_load(document)
        assert data["name"] == "tiny"
        assert data["evaluation"]["filters"]["enabled"] is False

    def test_quiet_validate_prints_nothing(self, tiny_config, capsys):
        """-q suppresses the summary but keeps the exit code."""
        assert main(["validate", tiny_config, "-q"]) == 0
        assert capsys.readouterr().out == ""

    @pytest.mark.parametrize("name", ["small_molecule_qed.yaml",
                                      "scaffold_constrained.yaml"])
    def test_shipped_examples_validate_through_the_cli(self, name):
        """Each shipped example passes ``pepflex validate``."""
        result = run_cli("validate", os.path.join("examples", name))
        assert result.returncode == 0, result.stderr
        assert "valid." in result.stdout

    def test_plugin_example_validates_only_with_its_plugin(self):
        """The plugin example needs --plugin, and the error says so."""
        without = run_cli("validate", "examples/plugin_scorer.yaml")
        assert without.returncode == 3
        assert "ring_density" in without.stderr
        assert "--plugin" in without.stderr

        with_plugin = run_cli("validate", "examples/plugin_scorer.yaml",
                              "--plugin", "examples/custom_scorer.py")
        assert with_plugin.returncode == 0, with_plugin.stderr


# --------------------------------------------------------------------------
# list-operators and list-scorers
# --------------------------------------------------------------------------

class TestListOperators:
    """``pepflex list-operators`` makes the registry discoverable."""

    def test_groups_by_family_and_marks_extras(self, capsys):
        """The output groups the families and names the optional extras."""
        assert main(["list-operators"]) == 0
        output = capsys.readouterr().out
        assert "graph (Graph-GA)" in output
        assert "scaffold (scaffold hopping)" in output
        assert "selfies (STONED)" in output
        assert "crem (CReM)" in output
        assert "graph_mutate" in output
        assert "extra: selfies" in output
        assert "extra: crem" in output

    def test_lists_every_registered_key(self, capsys):
        """Nothing in the registry is hidden from the catalogue."""
        assert main(["list-operators"]) == 0
        output = capsys.readouterr().out
        for key in OPERATOR_REGISTRY.names():
            assert key in output

    def test_marks_mutation_and_crossover(self, capsys):
        """Each entry says which kind of step it may be used in."""
        assert main(["list-operators"]) == 0
        output = capsys.readouterr().out
        assert "mutation" in output
        assert "crossover" in output

    def test_json_output_is_machine_readable(self, capsys):
        """--json emits the catalogue as parseable JSON."""
        assert main(["list-operators", "--json"]) == 0
        catalogue = json.loads(capsys.readouterr().out)
        names = [entry["name"] for entries in catalogue.values() for entry in entries]
        assert sorted(names) == OPERATOR_REGISTRY.names()

    def test_as_a_subprocess(self):
        """The real entry point prints the catalogue and exits 0."""
        result = run_cli("list-operators")
        assert result.returncode == 0
        assert "graph_mutate" in result.stdout

    def test_output_survives_a_pipe_to_a_file(self, tmp_path):
        """
        Redirecting the listing to a file keeps every line.

        Progress and listings go to stdout with no escape codes, so a pipe sees
        exactly what a terminal does.
        """
        path = os.path.join(str(tmp_path), "ops.txt")
        with open(path, "w", encoding="utf-8") as handle:
            completed = subprocess.run(
                [sys.executable, "-m", "pepflex", "list-operators"],
                cwd=REPO_ROOT, stdout=handle, stderr=subprocess.PIPE,
                text=True, timeout=900)
        assert completed.returncode == 0
        with open(path, "r", encoding="utf-8") as handle:
            content = handle.read()
        assert "graph_mutate" in content
        assert "\r" not in content


class TestListScorers:
    """``pepflex list-scorers`` documents what a config may name."""

    def test_lists_the_builtin_scorers(self, capsys):
        """The built-in descriptor scorers are listed."""
        assert main(["list-scorers"]) == 0
        output = capsys.readouterr().out
        assert "qed" in output
        assert "sa_score" in output
        assert "dotted import path" in output

    def test_plugin_scorers_appear(self, capsys):
        """A --plugin module's scorer shows up in the listing."""
        assert main(["list-scorers", "--plugin",
                     os.path.join(EXAMPLES_DIR, "custom_scorer.py")]) == 0
        assert "ring_density" in capsys.readouterr().out

    def test_json_output(self, capsys):
        """--json emits a JSON array of names."""
        assert main(["list-scorers", "--json"]) == 0
        names = json.loads(capsys.readouterr().out)
        assert "qed" in names

    def test_a_missing_plugin_is_a_configuration_error(self, capsys):
        """Pointing --plugin at nothing exits 3 with the path named."""
        assert main(["list-scorers", "--plugin", "/nonexistent/plugin.py"]) == 3
        assert "Plugin file not found" in capsys.readouterr().err


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------

class TestRun:
    """``pepflex run`` executes a configuration end to end."""

    def test_dry_run_builds_without_executing(self, tiny_config, capsys):
        """--dry-run proves the configuration builds and stops there."""
        assert main(["run", tiny_config, "--dry-run"]) == 0
        output = capsys.readouterr().out
        assert "Dry run" in output
        assert "no round was executed" in output
        assert "round   1/1" not in output
        assert "Finished after" not in output

    def test_run_writes_every_artefact(self, tiny_config, tmp_path):
        """A run with an output directory writes four named files."""
        out = os.path.join(str(tmp_path), "results")
        assert main(["run", tiny_config, "-o", out]) == 0
        for name in ("config.resolved.yaml", "final_pool.csv", "round_logs.csv",
                     "summary.json"):
            path = os.path.join(out, name)
            assert os.path.isfile(path), name
            assert os.path.getsize(path) > 0

    def test_resolved_config_reproduces_the_run(self, tiny_config, tmp_path):
        """
        The record written beside the results is itself a runnable configuration.

        This is what makes a run reportable: the output directory contains
        everything needed to repeat it.
        """
        first = os.path.join(str(tmp_path), "first")
        assert main(["run", tiny_config, "-o", first]) == 0
        resolved = os.path.join(first, "config.resolved.yaml")

        second = os.path.join(str(tmp_path), "second")
        assert main(["run", resolved, "-o", second]) == 0

        with open(os.path.join(first, "summary.json"), encoding="utf-8") as handle:
            summary_a = json.load(handle)
        with open(os.path.join(second, "summary.json"), encoding="utf-8") as handle:
            summary_b = json.load(handle)
        assert summary_a["seed"] == summary_b["seed"]
        assert summary_a["final_pool_size"] == summary_b["final_pool_size"]
        assert summary_a["best_score"] == summary_b["best_score"]

    def test_summary_records_the_run(self, tiny_config, tmp_path):
        """summary.json carries the seed, the version and the per-round trace."""
        out = os.path.join(str(tmp_path), "results")
        assert main(["run", tiny_config, "-o", out]) == 0
        with open(os.path.join(out, "summary.json"), encoding="utf-8") as handle:
            summary = json.load(handle)
        assert summary["seed"] == 3
        assert summary["pepflex_version"] == __version__
        assert summary["rounds_executed"] == 1
        assert len(summary["per_round"]) == 1

    def test_seed_override_is_recorded(self, tiny_config, tmp_path):
        """--seed changes the run and the record states the seed actually used."""
        out = os.path.join(str(tmp_path), "results")
        assert main(["run", tiny_config, "-o", out, "--seed", "99"]) == 0
        with open(os.path.join(out, "config.resolved.yaml"), encoding="utf-8") as handle:
            recorded = yaml.safe_load(handle)
        assert recorded["seed"] == 99

    def test_run_without_output_dir_writes_nothing(self, tiny_config, tmp_path, capsys):
        """Omitting -o runs but leaves the filesystem alone."""
        before = set(os.listdir(str(tmp_path)))
        assert main(["run", tiny_config]) == 0
        assert set(os.listdir(str(tmp_path))) == before
        assert "Finished after 1 round" in capsys.readouterr().out

    def test_progress_lines_are_plain_and_flushed(self, tiny_config, capsys):
        """Progress is one plain line per round, with no escape codes."""
        assert main(["run", tiny_config]) == 0
        output = capsys.readouterr().out
        assert "round   1/1" in output
        assert "\r" not in output
        assert "\x1b" not in output

    def test_quiet_run_prints_nothing_but_still_works(self, tiny_config, tmp_path, capsys):
        """-q silences progress while still writing the artefacts."""
        out = os.path.join(str(tmp_path), "results")
        assert main(["run", tiny_config, "-o", out, "-q"]) == 0
        assert capsys.readouterr().out == ""
        assert os.path.isfile(os.path.join(out, "summary.json"))

    def test_invalid_config_run_exits_three(self, bad_config, capsys):
        """A bad configuration fails before any round, with code 3."""
        assert main(["run", bad_config]) == 3
        assert "graph_mutate" in capsys.readouterr().err

    def test_json_pool_format(self, tiny_config, tmp_path):
        """--format json writes the pool as JSON."""
        out = os.path.join(str(tmp_path), "results")
        assert main(["run", tiny_config, "-o", out, "--format", "json"]) == 0
        with open(os.path.join(out, "final_pool.json"), encoding="utf-8") as handle:
            pool = json.load(handle)
        assert isinstance(pool, list) and pool

    def test_end_to_end_as_a_subprocess(self, tiny_config, tmp_path):
        """
        The real entry point, start to finish.

        Progress on stdout, logs on stderr, artefacts on disk, exit 0.
        """
        out = os.path.join(str(tmp_path), "subprocess-results")
        result = run_cli("run", tiny_config, "-o", out, "-v")
        assert result.returncode == 0, result.stderr
        assert "PepFlex" in result.stdout
        assert "round   1/1" in result.stdout
        assert "Finished after 1 round" in result.stdout
        # -v turns on INFO logging, which the CLI sends to stderr so that a
        # redirected stdout stays a clean progress trace.
        assert "pepflex.core.round" in result.stderr
        assert os.path.isfile(os.path.join(out, "final_pool.csv"))

    def test_shipped_example_runs_as_a_subprocess(self, tmp_path):
        """The scaffold example runs through the real entry point."""
        out = os.path.join(str(tmp_path), "scaffold")
        result = run_cli("run", os.path.join("examples", "scaffold_constrained.yaml"),
                         "-o", out)
        assert result.returncode == 0, result.stderr
        assert os.path.isfile(os.path.join(out, "summary.json"))

    def test_plugin_run(self, tmp_path):
        """A run scored by a plugin function works end to end."""
        out = os.path.join(str(tmp_path), "plugin")
        result = run_cli("run", os.path.join("examples", "plugin_scorer.yaml"),
                         "--plugin", os.path.join("examples", "custom_scorer.py"),
                         "-o", out)
        assert result.returncode == 0, result.stderr
        assert os.path.isfile(os.path.join(out, "summary.json"))


# --------------------------------------------------------------------------
# Logging discipline
# --------------------------------------------------------------------------

class TestLoggingDiscipline:
    """
    The CLI configures logging; the library never does.

    ``pepflex`` installs a ``NullHandler`` and never calls ``basicConfig``, so
    importing the library must stay silent. These assertions are what keep that
    true while this module, the application, does configure logging.
    """

    def test_importing_the_library_configures_nothing(self):
        """A bare import adds no handler to the root logger."""
        code = textwrap.dedent("""
            import logging
            import pepflex
            import pepflex.config
            root = logging.getLogger()
            assert not root.handlers, root.handlers
            print("silent")
        """)
        result = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT,
                                capture_output=True, text=True, timeout=900)
        assert result.returncode == 0, result.stderr
        assert "silent" in result.stdout

    def test_importing_the_cli_module_configures_nothing(self):
        """Importing pepflex.cli is not the same as running it."""
        code = textwrap.dedent("""
            import logging
            import pepflex.cli
            assert not logging.getLogger().handlers
            print("silent")
        """)
        result = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT,
                                capture_output=True, text=True, timeout=900)
        assert result.returncode == 0, result.stderr
        assert "silent" in result.stdout

    def test_default_verbosity_hides_info_logs(self, tiny_config):
        """Without -v, the round milestones stay out of the way."""
        result = run_cli("run", tiny_config)
        assert result.returncode == 0
        assert "Pipeline step" not in result.stderr

    def test_verbose_shows_round_milestones(self, tiny_config):
        """-v turns on the INFO traces, on stderr."""
        result = run_cli("run", tiny_config, "-v")
        assert result.returncode == 0
        assert "INFO" in result.stderr

    def test_very_verbose_shows_debug_traces(self, tiny_config):
        """-vv turns on DEBUG."""
        result = run_cli("run", tiny_config, "-vv")
        assert result.returncode == 0
        assert "DEBUG" in result.stderr

    def test_quiet_suppresses_logs(self, tiny_config):
        """-q leaves only errors."""
        result = run_cli("run", tiny_config, "-q")
        assert result.returncode == 0
        assert result.stdout == ""
        assert "INFO" not in result.stderr


# --------------------------------------------------------------------------
# Error propagation
# --------------------------------------------------------------------------

class TestErrorPropagation:
    """Errors reach the shell as the documented exit codes."""

    def test_config_error_from_a_handler_becomes_exit_three(self, monkeypatch,
                                                            tiny_config, capsys):
        """Any ConfigError raised inside a handler is caught and reported."""
        def boom(path):
            raise ConfigError("evaluation.scoring[0].function: deliberate failure")

        monkeypatch.setattr("pepflex.cli.load_config", boom)
        assert main(["validate", tiny_config]) == 3
        error = capsys.readouterr().err
        assert "configuration error" in error
        assert "deliberate failure" in error

    def test_runtime_failure_exits_one(self, monkeypatch, tiny_config, capsys):
        """A round that raises gives exit code 1, distinct from a bad config."""
        def explode(plan, on_round=None):
            raise RuntimeError("the oracle went down")

        monkeypatch.setattr("pepflex.cli.execute_run", explode)
        assert main(["run", tiny_config]) == 1
        assert "the oracle went down" in capsys.readouterr().err
