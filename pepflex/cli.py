# -*- coding: utf-8 -*-

"""
The ``pepflex`` command-line interface.

A run becomes one command::

    pepflex run examples/small_molecule_qed.yaml --output-dir results/

Four subcommands:

``run``
    Builds and executes a configuration, writing the final pool, the round
    logs, a summary and -- importantly -- the *resolved* configuration, with
    every default made explicit and the provenance of this machine recorded.
    That last file is the run's record: it reproduces the run on its own.
``validate``
    Loads and fully validates a configuration, including building its objects,
    without running a single round. Exit code 0 means the file is usable.
``list-operators``
    Prints :data:`~pepflex.core.operators.OPERATOR_REGISTRY` grouped by family,
    marking the operators that need an optional extra and whether that extra is
    importable right now. The registry has always been string-keyed and has
    never been discoverable; this is how you find out what you may write in a
    configuration.
``list-scorers``
    Prints the scoring functions a configuration may name, plugins included.

Logging
-------

The library installs a ``NullHandler`` and never calls ``basicConfig``: that is
the correct discipline for a library, and it means nothing is printed unless an
*application* asks for it. This module is that application, so configuring
logging happens here and nowhere else -- :func:`_configure_logging` is called
once, from :func:`main`, and library modules keep their hands off.

Exit codes
----------

===  ==================================================================
  0  Success.
  1  The run failed at execution time (an unexpected error).
  2  Command-line usage error (argparse's own code).
  3  The configuration is invalid; the message names the offending key.
===  ==================================================================

Progress reporting is plain lines on stdout, flushed as they are written, with
no carriage returns or escape codes, so ``pepflex run ... | tee log.txt`` and
redirection to a file behave exactly like a terminal.
"""

import argparse
import json
import logging
import os
import sys
from typing import List, Optional, Sequence

from . import __version__
from .config import (ConfigError, RoundResult, dump_config, execute_run, load_config,
                     load_plugin, operator_catalogue, scorer_names)

logger = logging.getLogger(__name__)

__all__ = ["main", "build_parser"]

#: Exit code for an invalid configuration, distinct from a usage error (2) and
#: from a failed run (1) so a wrapper script can tell them apart.
EXIT_CONFIG_ERROR = 3

#: Exit code for a run that was built but failed while executing.
EXIT_RUNTIME_ERROR = 1


def _configure_logging(verbosity: int, quiet: bool) -> None:
    """
    Configures logging for this process. The CLI is the application.

    Args:
        verbosity (int): How many times ``-v`` was given. 0 shows warnings,
            1 shows the round-level milestones (INFO), 2 or more shows the
            per-operator traces (DEBUG).
        quiet (bool): Suppress everything below ERROR, for a scripted run that
            only cares about the exit code.
    """
    if quiet:
        level = logging.ERROR
    elif verbosity >= 2:
        level = logging.DEBUG
    elif verbosity == 1:
        level = logging.INFO
    else:
        level = logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    logging.getLogger("pepflex").setLevel(level)


def _say(message: str, quiet: bool = False) -> None:
    """
    Writes one line of progress to stdout, flushed.

    Args:
        message (str): The line to write.
        quiet (bool): When True, nothing is written.
    """
    if quiet:
        return
    print(message, flush=True)


# --------------------------------------------------------------------------
# Subcommands
# --------------------------------------------------------------------------

def _command_validate(args: argparse.Namespace) -> int:
    """
    Implements ``pepflex validate``.

    Args:
        args (argparse.Namespace): The parsed arguments.

    Returns:
        int: 0 when the configuration is valid, :data:`EXIT_CONFIG_ERROR`
            otherwise.
    """
    for plugin in args.plugin or ():
        load_plugin(plugin)
    config = load_config(args.config)
    config.build()
    _say(f"{args.config}: valid.", args.quiet)
    _say(f"  name            : {config.name}", args.quiet)
    _say(f"  seed            : {config.seed}", args.quiet)
    _say(f"  population      : {len(config.population.resolve_smiles(config.base_dir))} "
         f"starting structures", args.quiet)
    _say(f"  round steps     : "
         f"{', '.join(f'{s.type}({s.name})' for s in config.steps)}", args.quiet)
    _say(f"  scoring         : "
         f"{', '.join(e.function for e in config.evaluation.scoring) or '(none)'}",
         args.quiet)
    _say(f"  ranker          : {config.evaluation.ranker.kind}", args.quiet)
    _say(f"  max rounds      : {config.stopping.max_rounds}", args.quiet)
    if args.print_resolved:
        _say("", args.quiet)
        _say(dump_config(config, refresh_provenance=False).rstrip(), args.quiet)
    return 0


def _command_run(args: argparse.Namespace) -> int:
    """
    Implements ``pepflex run``.

    Args:
        args (argparse.Namespace): The parsed arguments.

    Returns:
        int: 0 on success, :data:`EXIT_RUNTIME_ERROR` if a round raised.
    """
    for plugin in args.plugin or ():
        load_plugin(plugin)

    config = load_config(args.config)
    if args.seed is not None:
        config = _with_seed(config, args.seed)

    output_dir = args.output_dir
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    plan = config.build(output_dir=output_dir)
    quiet = args.quiet

    _say(f"PepFlex {__version__}  run '{config.name}'", quiet)
    _say(f"  config      : {args.config}", quiet)
    _say(f"  seed        : {config.seed}", quiet)
    _say(f"  population  : {plan.pool.get_pool_size()} molecules", quiet)
    _say(f"  max rounds  : {config.stopping.max_rounds}", quiet)
    if output_dir:
        _say(f"  output      : {output_dir}", quiet)
    if args.dry_run:
        _say("Dry run: the configuration builds; no round was executed.", quiet)
        return 0

    def report(result: RoundResult) -> None:
        """
        Prints one progress line per finished round.

        Args:
            result (RoundResult): The round that just finished.
        """
        best = ("     -" if result.best_score is None
                else f"{result.best_score:6.3f}")
        _say(f"  round {result.index:3d}/{config.stopping.max_rounds:<3d} "
             f"pool={result.pool_size:4d}  best={best}", quiet)

    try:
        pool, logs, results = execute_run(plan, on_round=report)
    except Exception as exc:
        logger.exception("Run failed: %s", exc)
        print(f"pepflex: run failed: {exc}", file=sys.stderr)
        return EXIT_RUNTIME_ERROR

    best = results[-1].best_score if results else None
    _say(f"Finished after {len(results)} round(s); final pool "
         f"{pool.get_pool_size()} molecules" +
         ("" if best is None else f", best score {best:.4f}") + ".", quiet)

    if output_dir:
        _write_outputs(output_dir, config, pool, logs, results, args.format, quiet)
    return 0


def _with_seed(config, seed: int):
    """
    Returns a copy of a configuration with its seed replaced.

    The override is recorded in the resolved configuration written beside the
    results, so the run's record still states the seed that was actually used.

    Args:
        config (RunConfig): The loaded configuration.
        seed (int): The replacement seed.

    Returns:
        RunConfig: The copy.
    """
    from dataclasses import replace
    return replace(config, seed=seed)


def _write_outputs(output_dir: str, config, pool, logs, results: List[RoundResult],
                   pool_format: str, quiet: bool) -> None:
    """
    Writes the run's artefacts, the resolved configuration first.

    Args:
        output_dir (str): The directory to write into; already created.
        config (RunConfig): The configuration that was run.
        pool (PoolManager): The final pool.
        logs (pandas.DataFrame): Every round's logs.
        results (List[RoundResult]): The per-round results.
        pool_format (str): ``csv``, ``json`` or ``parquet``.
        quiet (bool): Suppress the "wrote" lines.
    """
    resolved = os.path.join(output_dir, "config.resolved.yaml")
    dump_config(config, resolved, refresh_provenance=True)

    pool_path = os.path.join(output_dir, f"final_pool.{pool_format}")
    pool.save_pool(pool_path, file_format=pool_format)

    logs_path = os.path.join(output_dir, "round_logs.csv")
    logs.to_csv(logs_path, index=False)

    summary = {
        "name": config.name,
        "pepflex_version": __version__,
        "seed": config.seed,
        "rounds_executed": len(results),
        "max_rounds": config.stopping.max_rounds,
        "final_pool_size": pool.get_pool_size(),
        "best_score": results[-1].best_score if results else None,
        "per_round": [{"round": r.index, "pool_size": r.pool_size,
                       "best_score": r.best_score} for r in results],
    }
    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    for path in (resolved, pool_path, logs_path, summary_path):
        _say(f"  wrote {path}", quiet)


def _command_list_operators(args: argparse.Namespace) -> int:
    """
    Implements ``pepflex list-operators``.

    Args:
        args (argparse.Namespace): The parsed arguments.

    Returns:
        int: Always 0.
    """
    catalogue = operator_catalogue()
    if args.json:
        print(json.dumps(catalogue, indent=2))
        return 0

    total = sum(len(entries) for entries in catalogue.values())
    print(f"PepFlex {__version__}: {total} registered operators, by family.")
    print("Use any 'name' below as the 'operator' key of a mutation or "
          "crossover step.")
    for family, entries in catalogue.items():
        if not entries:
            continue
        print()
        print(f"{family}")
        for entry in entries:
            if entry["extra"] is None:
                note = ""
            elif entry["available"]:
                note = f"  [extra: {entry['extra']}, installed]"
            else:
                note = (f"  [extra: {entry['extra']}, NOT installed: "
                        f"pip install pepflex[{entry['extra']}]]")
            print(f"  {entry['name']:<24s} {entry['kind']:<10s}{note}".rstrip())
    return 0


def _command_list_scorers(args: argparse.Namespace) -> int:
    """
    Implements ``pepflex list-scorers``.

    Args:
        args (argparse.Namespace): The parsed arguments.

    Returns:
        int: Always 0.
    """
    for plugin in args.plugin or ():
        load_plugin(plugin)
    names = scorer_names()
    if args.json:
        print(json.dumps(names, indent=2))
        return 0
    print(f"PepFlex {__version__}: {len(names)} registered scoring functions.")
    print("Use any name below as 'function' in an evaluation.scoring entry.")
    print()
    for name in names:
        print(f"  {name}")
    print()
    print("A configuration may not name a dotted import path. To add your own "
          "scorer, call")
    print("pepflex.config.register_scorer() in a module and pass it with "
          "--plugin.")
    return 0


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """
    Builds the argument parser.

    Returns:
        argparse.ArgumentParser: The parser, with every subcommand attached.
    """
    parser = argparse.ArgumentParser(
        prog="pepflex",
        description=(
            "Run a PepFlex evolutionary screening campaign from a declarative "
            "configuration file."),
        epilog=(
            "A configuration names operators, filters and scoring functions by "
            "registered key; it can never name a Python import path. To use "
            "your own scoring function, register it in a module and pass that "
            "module with --plugin. See 'pepflex list-operators' and "
            "'pepflex list-scorers' for the valid keys."),
    )
    parser.add_argument("--version", action="version",
                        version=f"pepflex {__version__}")

    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    def add_common(subparser: argparse.ArgumentParser) -> None:
        """
        Adds the options every subcommand shares.

        Args:
            subparser (argparse.ArgumentParser): The subcommand's parser.
        """
        subparser.add_argument(
            "-v", "--verbose", action="count", default=0, dest="verbose",
            help=("Raise the log level: -v for round milestones, -vv for "
                  "per-operator traces. Logs go to stderr, progress to "
                  "stdout."))
        subparser.add_argument(
            "-q", "--quiet", action="store_true",
            help="Print no progress and log only errors.")

    # -- run ------------------------------------------------------------
    run_parser = subparsers.add_parser(
        "run", help="Run a configuration file.",
        description=("Build and execute a run from a configuration file. The "
                     "resolved configuration, with provenance, is written "
                     "beside the results so the run reproduces from its own "
                     "output."))
    run_parser.add_argument("config", metavar="CONFIG",
                            help="Path to the YAML or JSON configuration.")
    run_parser.add_argument(
        "-o", "--output-dir", metavar="DIR", default=None,
        help=("Directory for final_pool.*, round_logs.csv, summary.json and "
              "config.resolved.yaml. Created if absent. Without it the run "
              "writes nothing to disk."))
    run_parser.add_argument(
        "--format", choices=("csv", "json", "parquet"), default="csv",
        help=("Format of the final pool. Defaults to csv; parquet needs "
              "pip install pepflex[parquet]."))
    run_parser.add_argument(
        "--seed", type=int, default=None,
        help=("Override the configuration's seed. The override is recorded in "
              "the resolved configuration, so the run stays reproducible."))
    run_parser.add_argument(
        "--plugin", action="append", metavar="MODULE",
        help=("Import a module (or .py file) that registers scoring functions, "
              "before loading the configuration. Repeatable. This is the only "
              "import a run performs on your behalf, and it is named here "
              "rather than in the configuration on purpose."))
    run_parser.add_argument(
        "--dry-run", action="store_true",
        help="Build everything and stop before the first round.")
    add_common(run_parser)
    run_parser.set_defaults(handler=_command_run)

    # -- validate --------------------------------------------------------
    validate_parser = subparsers.add_parser(
        "validate", help="Validate a configuration without running it.",
        description=("Load and fully validate a configuration, building its "
                     "objects, without executing a round. Exit code 0 means "
                     "the file is usable; 3 means it is not, and the message "
                     "names the offending key."))
    validate_parser.add_argument("config", metavar="CONFIG",
                                 help="Path to the YAML or JSON configuration.")
    validate_parser.add_argument(
        "--plugin", action="append", metavar="MODULE",
        help="Import a module that registers scoring functions. Repeatable.")
    validate_parser.add_argument(
        "--print-resolved", action="store_true",
        help=("Also print the normalized configuration, every default made "
              "explicit."))
    add_common(validate_parser)
    validate_parser.set_defaults(handler=_command_validate)

    # -- list-operators ---------------------------------------------------
    operators_parser = subparsers.add_parser(
        "list-operators", help="List the registered operators by family.",
        description=("Print every operator key a configuration may name, "
                     "grouped by family, marking which need an optional "
                     "extra and whether it is installed."))
    operators_parser.add_argument("--json", action="store_true",
                                  help="Print the catalogue as JSON.")
    add_common(operators_parser)
    operators_parser.set_defaults(handler=_command_list_operators)

    # -- list-scorers -----------------------------------------------------
    scorers_parser = subparsers.add_parser(
        "list-scorers", help="List the registered scoring functions.",
        description=("Print every scoring function a configuration may name "
                     "in evaluation.scoring, including any added by a "
                     "--plugin module."))
    scorers_parser.add_argument("--json", action="store_true",
                                help="Print the names as JSON.")
    scorers_parser.add_argument(
        "--plugin", action="append", metavar="MODULE",
        help="Import a module that registers scoring functions. Repeatable.")
    add_common(scorers_parser)
    scorers_parser.set_defaults(handler=_command_list_scorers)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    Entry point of the ``pepflex`` console script.

    Args:
        argv (Optional[Sequence[str]]): Arguments to parse. Defaults to
            ``sys.argv[1:]``.

    Returns:
        int: The process exit code; see this module's docstring.
    """
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if getattr(args, "handler", None) is None:
        parser.print_help()
        return 0

    _configure_logging(getattr(args, "verbose", 0), getattr(args, "quiet", False))

    try:
        return args.handler(args)
    except ConfigError as exc:
        print(f"pepflex: configuration error: {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR
    except BrokenPipeError:                                 # pragma: no cover
        # `pepflex list-operators | head` closes the pipe early. Silence the
        # interpreter's own shutdown complaint and exit as the shell expects.
        try:
            sys.stdout.close()
        finally:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return EXIT_RUNTIME_ERROR
    except KeyboardInterrupt:                               # pragma: no cover
        print("pepflex: interrupted.", file=sys.stderr)
        return EXIT_RUNTIME_ERROR
    except Exception as exc:                                # pragma: no cover
        logger.exception("Unexpected failure: %s", exc)
        print(f"pepflex: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_RUNTIME_ERROR


if __name__ == "__main__":                                  # pragma: no cover
    sys.exit(main())
