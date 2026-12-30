# -*- coding: utf-8 -*-

"""
Command-line entry point: ``python -m benchmarks``.

Three subcommands, and no more, because a benchmark runner that grows options
grows ways to produce a number nobody can reproduce::

    python -m benchmarks list
    python -m benchmarks probe
    python -m benchmarks run celecoxib_rediscovery --preset measured -o results/

``run`` accepts several oracle slugs and runs them in sequence, writing one
self-contained JSON file per task into ``-o``. It prints a summary table to
stdout; the files are the record.
"""

import argparse
import logging
import sys
from typing import List, Optional

from .configs import MEASURED_TASKS, PRESETS, build_preset
from .harness import run_benchmark, write_result
from .oracles import ORACLES, guacamol_available, guacamol_unavailable_reason


def _cmd_list(args: argparse.Namespace) -> int:
    """
    Prints the oracle registry.

    Args:
        args (argparse.Namespace): Parsed arguments.

    Returns:
        int: Exit status, always 0.
    """
    print(f"{'slug':<28} {'family':<12} {'source':<10} description")
    print("-" * 100)
    for key, spec in ORACLES.items():
        print(f"{key:<28} {spec.kind:<12} {spec.source:<10} {spec.description}")
    print()
    print("Presets:")
    for name, description in PRESETS.items():
        print(f"  {name:<10} {description}")
    print()
    print(f"Measured here, one per family: {', '.join(MEASURED_TASKS)}")
    return 0


def _cmd_probe(args: argparse.Namespace) -> int:
    """
    Reports whether the reference GuacaMol oracles are usable here.

    Args:
        args (argparse.Namespace): Parsed arguments.

    Returns:
        int: 0 if available, 1 if not.
    """
    if guacamol_available():
        import guacamol
        print(f"guacamol OK (version {getattr(guacamol, '__version__', '?')}); "
              "the reference goal-directed oracles are available offline -- "
              "they need no ChEMBL dataset and no trained model.")
        return 0
    # guacamol_unavailable_reason() already ends with GUACAMOL_INSTALL_HINT,
    # so printing the hint again would merely repeat itself.
    print("guacamol NOT available.")
    print(f"  reason: {guacamol_unavailable_reason()}")
    print("Local oracles (qed_local, aspirin_tanimoto_local) still work; they "
          "are NOT GuacaMol oracles and produce no comparable number.")
    return 1


def _cmd_run(args: argparse.Namespace) -> int:
    """
    Runs one or more benchmarks and writes their results.

    Args:
        args (argparse.Namespace): Parsed arguments.

    Returns:
        int: 0 on success, 1 if any task could not be run.
    """
    failures = 0
    rows = []
    for oracle in args.oracles:
        config = build_preset(args.preset, oracle, seed=args.seed,
                              budget=args.budget)
        try:
            result = run_benchmark(config, progress_every=args.progress_every)
        except ImportError as exc:
            print(f"{oracle}: SKIPPED -- {exc}", file=sys.stderr)
            failures += 1
            continue
        if args.output:
            write_result(result, args.output)
        rows.append((oracle, result))

    if rows:
        print()
        print(f"{'task':<28} {'top-1':>7} {'top-10':>7} {'top-100':>8} "
              f"{'mean':>7} {'AUC':>7} {'calls':>8} {'rounds':>7} {'secs':>8}")
        print("-" * 96)
        for oracle, result in rows:
            q = result.quality
            print(f"{oracle:<28} {q['top_1']:>7.4f} {q['top_10']:>7.4f} "
                  f"{q['top_100']:>8.4f} {result.headline:>7.4f} "
                  f"{result.auc:>7.4f} "
                  f"{result.accounting['calls']:>8} {result.rounds_run:>7} "
                  f"{result.wall_clock_seconds:>8.1f}")
        print()
        print("One seed, starting pool is not ChEMBL. Not comparable to the "
              "published table without the caveats in the JSON records.")
    return 1 if failures else 0


def main(argv: Optional[List[str]] = None) -> int:
    """
    Parses arguments and dispatches.

    Args:
        argv (Optional[List[str]]): Argument vector. Defaults to ``sys.argv``.

    Returns:
        int: Process exit status.
    """
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks",
        description="Goal-directed benchmarking of PepFlex's molecule operators.")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="log at INFO rather than WARNING.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list the registered oracles and presets.")
    sub.add_parser("probe", help="report whether guacamol is usable here.")

    run = sub.add_parser("run", help="run one or more benchmarks.")
    run.add_argument("oracles", nargs="+", help="oracle slugs; see 'list'.")
    run.add_argument("--preset", default="measured", choices=sorted(PRESETS),
                     help="configuration preset. Default: measured.")
    run.add_argument("--seed", type=int, default=20261226,
                     help="the single seed the run derives from.")
    run.add_argument("--budget", type=int, default=2000,
                     help="oracle-call budget; honoured by --preset measured.")
    run.add_argument("-o", "--output", default=None,
                     help="directory for the JSON result records.")
    run.add_argument("--progress-every", type=int, default=None,
                     help="log a line every N oracle calls.")

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.command == "list":
        return _cmd_list(args)
    if args.command == "probe":
        return _cmd_probe(args)
    return _cmd_run(args)


if __name__ == "__main__":
    sys.exit(main())
