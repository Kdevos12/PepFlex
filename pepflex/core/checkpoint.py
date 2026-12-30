# -*- coding: utf-8 -*-

"""
Checkpointing and resumption of an evolutionary run.

A 200-generation run against a docking oracle takes days. If it dies at
generation 180 the whole study is lost, and restarting it from a saved *pool*
alone is not the same run: the random generator restarts from a different point,
so the sequence of mutations after the restart is not the sequence the
uninterrupted run would have produced, and the study is no longer reproducible
from its seed.

This module therefore checkpoints the **evolving state** of a run:

* the population, through ``PoolManager``'s own serialization;
* the exact state of ``RoundProcessor.rng``, via
  ``numpy.random.Generator.bit_generator.state``, restored **in place** so that
  every component sharing that generator object (mutators, generators,
  crossovers) resumes with it;
* the round counter and the scores the last evaluation step produced;
* the cumulative round logs.

What a checkpoint does **not** restore, and why
-----------------------------------------------

**The pipeline.** A round pipeline holds *callables* -- bound methods, operator
instances carrying RDKit reaction objects, evaluator steps, ranker functions and
user lambdas. A lambda is not picklable, an RDKit reaction is not something we
want on disk, and a pickled bound method silently embeds a whole object graph
that will not survive a library upgrade. Pretending otherwise would make
checkpoints that load and are wrong.

So the contract is explicit:

    **The user reconstructs the same pipeline; the checkpoint restores the
    population and the generator into it.**

A resume is therefore three lines: build the processor and pipeline exactly as
the original script did, build an empty pool manager, call
:func:`load_checkpoint`.

Because that contract is only as good as the user's memory, a checkpoint also
stores a **fingerprint** of the pipeline it was written from -- step types,
names, the qualified names of the step functions, and a description of each
step's parameters including operator classes, operator names and mutation rules.
:func:`load_checkpoint` compares it with the pipeline it is resuming into and,
by default, **refuses** to load on a mismatch. A study corrupted by resuming a
``GraphMutator`` run into a ``SelfiesPointMutator`` pipeline is exactly the
failure this prevents.

Format
------

A checkpoint is a **directory**, not a single binary blob:

===================  ====================================================
``manifest.json``    Format version, timestamp, round counter, RNG state,
                     last selection scores, the pipeline fingerprint, the
                     pool file name and format, and the individual class
                     to rebuild with. Plain JSON, so a failed run can be
                     inspected with ``cat`` and a corrupted field fixed by
                     hand.
``pool.<ext>``       The population, written by
                     ``PoolManager.save_pool``.
``round_logs.csv``   The cumulative per-step round logs, if any.
===================  ====================================================

JSON and CSV are chosen deliberately: ``save_pool`` defaults to parquet, which
needs the ``pepflex[parquet]`` extra, and **checkpointing must not depend on an
extra**. ``pool_format`` therefore defaults to ``"json"``, which pandas writes
with no extra dependency at all; pass ``pool_format="parquet"`` when the extra is
installed and the pools are large enough to care. No pickle is used anywhere, so
a checkpoint is readable by anything, is not a code-execution hazard, and does
not break when PepFlex's classes change shape.
"""

import json
import logging
import os
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "CHECKPOINT_FORMAT_VERSION",
    "MANIFEST_FILENAME",
    "ROUND_LOG_FILENAME",
    "PipelineMismatchError",
    "pipeline_fingerprint",
    "describe_callable",
    "rng_state",
    "restore_rng_state",
    "save_checkpoint",
    "load_checkpoint",
    "read_manifest",
]

#: Version of the on-disk layout. Bumped whenever a field changes meaning;
#: :func:`load_checkpoint` refuses a version it does not know.
CHECKPOINT_FORMAT_VERSION: str = "1"

#: Name of the JSON manifest inside a checkpoint directory.
MANIFEST_FILENAME: str = "manifest.json"

#: Name of the cumulative round-log CSV inside a checkpoint directory.
ROUND_LOG_FILENAME: str = "round_logs.csv"

#: Extension used for the pool file, per format.
_POOL_EXTENSIONS: Dict[str, str] = {"json": "json", "csv": "csv", "parquet": "parquet"}


class PipelineMismatchError(RuntimeError):
    """
    Raised when a checkpoint is resumed into a pipeline it was not written from.

    Carries the two fingerprints so a caller that wants to inspect rather than
    abort can do so.

    Attributes:
        expected (list): The fingerprint stored in the checkpoint.
        found (list): The fingerprint of the pipeline being resumed into.
    """

    def __init__(self, message: str, expected: Any = None, found: Any = None):
        """
        Initializes the error.

        Args:
            message (str): The human-readable explanation.
            expected (Any): The fingerprint stored in the checkpoint.
            found (Any): The fingerprint of the pipeline being resumed into.
        """
        super().__init__(message)
        self.expected = expected
        self.found = found


def describe_callable(obj: Any) -> str:
    """
    Describes a callable by qualified name, stably across processes.

    A bound method is described by its owner's class and its own name, so
    ``RoundProcessor._execute_mutation_step`` fingerprints identically whichever
    processor instance it belongs to. ``id()`` is never used: it would differ
    between the run that wrote the checkpoint and the run resuming it.

    Args:
        obj (Any): The object to describe, typically a function, bound method or
            operator instance.

    Returns:
        str: ``"module.qualname"``, with ``"<lambda>"`` left as is -- two
            different lambdas are indistinguishable by name, which is a real
            limitation of the fingerprint and is documented as such.
    """
    owner = getattr(obj, "__self__", None)
    qualname = getattr(obj, "__qualname__", None)
    if qualname is None:
        qualname = type(obj).__qualname__
        module = type(obj).__module__
    else:
        module = getattr(obj, "__module__", None)
    if owner is not None:
        module = type(owner).__module__
    return f"{module}.{qualname}"


def _describe_value(value: Any) -> Any:
    """
    Describes one pipeline-step parameter for the fingerprint.

    Scalars are kept verbatim, because a change from
    ``probability_of_application=0.9`` to ``0.1`` is a different experiment and
    should be visible. Operators are described by class *and* configured name,
    and by their mutation rules when they expose any, since swapping a rule
    table changes the chemistry without changing the class. Anything else falls
    back to its class name.

    Args:
        value (Any): The parameter value.

    Returns:
        Any: A JSON-serializable description.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_describe_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _describe_value(v)
                for k, v in sorted(value.items(), key=lambda x: str(x[0]))}

    described: Dict[str, Any] = {"class": f"{type(value).__module__}.{type(value).__qualname__}"}

    name = getattr(value, "name", None)
    if isinstance(name, str):
        described["name"] = name

    rules = getattr(value, "mutation_rules", None)
    if isinstance(rules, dict):
        described["mutation_rules"] = {str(k): _describe_value(v)
                                       for k, v in sorted(rules.items(), key=lambda x: str(x[0]))}
    elif isinstance(rules, (list, tuple)):
        # PeptideMutator keeps its rules as an ordered list of dicts, and the
        # order is part of the experiment: rules apply in the order added.
        described["mutation_rules"] = [_describe_value(rule) for rule in rules]

    # An Evaluator is the one composite worth unfolding: its pipeline and its
    # ranker are where a silently different experiment hides.
    pipeline = getattr(value, "evaluation_pipeline", None)
    if isinstance(pipeline, (list, tuple)):
        described["evaluation_pipeline"] = [describe_callable(step) for step in pipeline]
    ranker = getattr(value, "ranker_function", None)
    if callable(ranker):
        described["ranker_function"] = describe_callable(ranker)

    if callable(value) and "name" not in described and "evaluation_pipeline" not in described:
        described["callable"] = describe_callable(value)
    return described


def pipeline_fingerprint(round_pipeline: List[dict]) -> List[Dict[str, Any]]:
    """
    Builds a JSON-serializable fingerprint of a round pipeline.

    The fingerprint captures what identifies an *experiment*: the ordered step
    types, their names, which function implements each step, and a description
    of every configured parameter, operators and evaluator steps unfolded.

    Its known limitation is lambdas and locally defined closures, which all
    describe as ``<lambda>`` or by their local qualified name: two different
    lambdas at the same place in the same module are indistinguishable. The
    fingerprint is a guard against the common mistake -- a reordered, renamed or
    re-parameterized pipeline -- not a cryptographic proof of identity, and
    :func:`load_checkpoint` says so when it refuses.

    Args:
        round_pipeline (List[dict]): ``RoundProcessor.round_pipeline``.

    Returns:
        List[Dict[str, Any]]: One dictionary per step, in pipeline order.
    """
    fingerprint: List[Dict[str, Any]] = []
    for step in round_pipeline:
        fingerprint.append({
            "type": step.get("type"),
            "name": step.get("name"),
            "function": describe_callable(step.get("function")),
            "params": {str(key): _describe_value(val)
                       for key, val in sorted(step.get("params", {}).items())},
        })
    return fingerprint


def rng_state(rng: np.random.Generator) -> Dict[str, Any]:
    """
    Captures a generator's state as a JSON-serializable dictionary.

    Args:
        rng (numpy.random.Generator): The generator to capture.

    Returns:
        Dict[str, Any]: ``rng.bit_generator.state``, made JSON-safe. PCG64, the
            numpy default, stores plain Python ints and strings, so its 128-bit
            state survives JSON exactly as a decimal integer with no rounding.
            Bit generators that store numpy arrays (Philox, SFC64) have those
            arrays converted to lists of ints, which
            :func:`restore_rng_state` converts back, so they round-trip exactly
            too.
    """
    return _jsonable(rng.bit_generator.state)


def _jsonable(value: Any) -> Any:
    """
    Converts a bit-generator state into JSON-safe primitives.

    Args:
        value (Any): A state, or any part of one.

    Returns:
        Any: The same structure with numpy arrays turned into lists and numpy
            scalars into Python ints, so nothing is lost and nothing is
            approximated.
    """
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _match_shape(restored: Any, reference: Any) -> Any:
    """
    Re-creates the numpy arrays a bit generator expects in its state.

    JSON has no arrays of fixed dtype, so a Philox counter comes back as a list.
    numpy's state setter wants the original dtype back, so each value is shaped
    after the corresponding value in the generator's *current* state.

    Args:
        restored (Any): The value read from JSON.
        reference (Any): The corresponding value in the live state.

    Returns:
        Any: ``restored``, with lists turned back into arrays of the reference's
            dtype wherever the reference holds an array.
    """
    if isinstance(reference, dict) and isinstance(restored, dict):
        return {key: _match_shape(restored[key], reference[key]) if key in reference
                else restored[key] for key in restored}
    if isinstance(reference, np.ndarray) and isinstance(restored, (list, tuple)):
        return np.asarray(restored, dtype=reference.dtype)
    return restored


def restore_rng_state(rng: np.random.Generator, state: Dict[str, Any]) -> np.random.Generator:
    """
    Restores a generator's state **in place**.

    Restoring in place rather than returning a fresh generator is deliberate and
    load-bearing: in a typical PepFlex script a single ``Generator`` object is
    shared by the processor, the mutators and the peptide generator, so writing
    the state into that object is what makes the *whole run* resume, not just
    the processor's own draws.

    Args:
        rng (numpy.random.Generator): The generator to restore into.
        state (Dict[str, Any]): A state captured by :func:`rng_state`.

    Returns:
        numpy.random.Generator: The same generator object, restored.

    Raises:
        ValueError: If the state was produced by a different bit generator than
            the one in use -- resuming a PCG64 run into a Philox generator would
            produce a different sequence, so it is refused rather than
            approximated.
    """
    expected = state.get("bit_generator")
    found = rng.bit_generator.state.get("bit_generator")
    if expected != found:
        raise ValueError(
            f"This checkpoint was written with a {expected} bit generator but the "
            f"processor is using {found}. Resuming would not reproduce the "
            f"original sequence. Rebuild the processor with "
            f"np.random.Generator(np.random.{expected}()) and load again."
        )
    rng.bit_generator.state = _match_shape(state, rng.bit_generator.state)
    return rng


def _pool_filename(pool_format: str) -> str:
    """
    Returns the pool file name for a format.

    Args:
        pool_format (str): 'json', 'csv' or 'parquet'.

    Returns:
        str: The file name.

    Raises:
        ValueError: If the format is not supported.
    """
    key = pool_format.lower()
    if key not in _POOL_EXTENSIONS:
        raise ValueError(
            f"Unsupported pool_format {pool_format!r}; expected one of "
            f"{sorted(_POOL_EXTENSIONS)}.")
    return f"pool.{_POOL_EXTENSIONS[key]}"


def save_checkpoint(path: str, processor: Any, pool_manager: Any, *,
                    pool_format: str = "json",
                    metadata: Optional[Dict[str, Any]] = None) -> str:
    """
    Writes a checkpoint directory for a run in progress.

    Args:
        path (str): The directory to write. Created if missing; an existing
            checkpoint at the same path is overwritten, so a long run can keep
            one rolling checkpoint without accumulating gigabytes.
        processor (RoundProcessor): The processor whose state is saved: its
            generator, round counter, last selection scores, cumulative logs and
            pipeline fingerprint.
        pool_manager (PoolManager): The *current* population. It is the caller's
            business to pass the pool as it stands after the last completed
            round -- the processor does not hold it.
        pool_format (str): 'json' (default, no extra dependency), 'csv' or
            'parquet'. Parquet needs the ``pepflex[parquet]`` extra; if it is
            missing, the pool is written as JSON instead and the fallback is
            recorded in the manifest and logged, so checkpointing never fails
            because of a missing extra.
        metadata (Optional[Dict[str, Any]]): Arbitrary JSON-serializable extras
            to store alongside, such as the study's seed or the oracle's
            version. Returned untouched by :func:`load_checkpoint`.

    Returns:
        str: The path of the manifest that was written.

    Raises:
        ValueError: If ``pool_format`` is not supported.
    """
    os.makedirs(path, exist_ok=True)
    pool_format = pool_format.lower()
    pool_name = _pool_filename(pool_format)

    try:
        pool_manager.save_pool(os.path.join(path, pool_name), file_format=pool_format)
    except ImportError as exc:
        logger.warning(
            "Checkpoint pool could not be written as parquet (%s). Falling back "
            "to JSON, which needs no extra dependency; install pepflex[parquet] "
            "if you want the parquet layout.", type(exc).__name__)
        pool_format = "json"
        pool_name = _pool_filename(pool_format)
        pool_manager.save_pool(os.path.join(path, pool_name), file_format=pool_format)

    round_logs = getattr(processor, "round_logs", None)
    log_rows = 0
    if isinstance(round_logs, list) and round_logs:
        pd.DataFrame(round_logs).to_csv(os.path.join(path, ROUND_LOG_FILENAME), index=False)
        log_rows = len(round_logs)

    individual_cls = getattr(pool_manager, "individual_cls", None)
    manifest: Dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "written_at": datetime.now().isoformat(),
        "round_counter": int(getattr(processor, "round_counter", 0)),
        "rng_state": rng_state(processor.rng),
        "last_selection_scores": (list(processor._last_selection_scores)
                                  if getattr(processor, "_last_selection_scores", None) is not None
                                  else None),
        "pipeline_fingerprint": pipeline_fingerprint(getattr(processor, "round_pipeline", [])),
        "pool_file": pool_name,
        "pool_format": pool_format,
        "pool_size": pool_manager.get_pool_size(),
        "pool_manager_class": (f"{type(pool_manager).__module__}."
                               f"{type(pool_manager).__qualname__}"),
        "individual_class": (f"{individual_cls.__module__}.{individual_cls.__qualname__}"
                             if individual_cls is not None else None),
        "round_log_rows": log_rows,
        "metadata": metadata or {},
    }

    manifest_path = os.path.join(path, MANIFEST_FILENAME)
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=False)
    logger.info("Checkpoint written to %s (round %d, %d individuals, pool as %s).",
                path, manifest["round_counter"], manifest["pool_size"], pool_format)
    return manifest_path


def read_manifest(path: str) -> Dict[str, Any]:
    """
    Reads a checkpoint's manifest without restoring anything.

    Useful to decide *whether* to resume: the round counter, the pool size and
    the pipeline fingerprint are all readable without building a processor.

    Args:
        path (str): The checkpoint directory, or the manifest file itself.

    Returns:
        Dict[str, Any]: The manifest.

    Raises:
        FileNotFoundError: If no manifest is there.
    """
    manifest_path = path if os.path.isfile(path) else os.path.join(path, MANIFEST_FILENAME)
    with open(manifest_path, encoding="utf-8") as handle:
        return json.load(handle)


def load_checkpoint(path: str, processor: Any, pool_manager: Any, *,
                    on_mismatch: str = "raise",
                    individual_cls: Optional[type] = None) -> Dict[str, Any]:
    """
    Restores a checkpoint into a freshly reconstructed processor and pool.

    The caller must have rebuilt the pipeline exactly as the interrupted run had
    it; see this module's documentation for why that cannot be automated. This
    function restores, in order: the pipeline fingerprint check, the population,
    the generator state, the round counter, the last selection scores and the
    cumulative round logs.

    Args:
        path (str): The checkpoint directory written by :func:`save_checkpoint`.
        processor (RoundProcessor): The processor to restore into. Its
            ``round_pipeline`` must already be configured, because that is what
            the fingerprint is checked against. Its ``rng`` is restored in place.
        pool_manager (PoolManager): An (ordinarily empty) manager to load the
            population into. Its contents are replaced.
        on_mismatch (str): What to do when the pipeline fingerprint differs:
            ``"raise"`` (default) raises :class:`PipelineMismatchError` and
            restores *nothing*, ``"warn"`` logs the differing steps and restores
            anyway, ``"ignore"`` restores silently. Default to raising: a study
            that resumed into the wrong pipeline produces plausible numbers that
            mean nothing.
        individual_cls (Optional[type]): Class to rebuild individuals with,
            forwarded to ``load_pool``. Defaults to the manager's own, which is
            what a typed manager such as ``PeptidePoolManager`` already carries.

    Returns:
        Dict[str, Any]: The manifest, so the caller can read the round counter
            and its own ``metadata`` back.

    Raises:
        PipelineMismatchError: If the fingerprint differs and
            ``on_mismatch='raise'``.
        ValueError: If ``on_mismatch`` is unknown, if the format version is not
            understood, or if the bit generator differs.
        FileNotFoundError: If the checkpoint is incomplete.
    """
    if on_mismatch not in ("raise", "warn", "ignore"):
        raise ValueError(
            f"on_mismatch must be 'raise', 'warn' or 'ignore', got {on_mismatch!r}")

    manifest = read_manifest(path)
    version = str(manifest.get("format_version"))
    if version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Checkpoint at {path} declares format version {version!r}, but this "
            f"PepFlex understands version {CHECKPOINT_FORMAT_VERSION!r}.")

    stored = manifest.get("pipeline_fingerprint") or []
    current = pipeline_fingerprint(getattr(processor, "round_pipeline", []))
    if stored != current:
        differences = _fingerprint_differences(stored, current)
        message = (
            f"The pipeline this checkpoint was written from differs from the one "
            f"being resumed into ({len(differences)} difference(s)):\n  "
            + "\n  ".join(differences)
            + "\nA checkpoint restores the population and the random generator, "
              "never the pipeline, so the pipeline must be rebuilt identically. "
              "Fix the pipeline, or pass on_mismatch='warn' if the difference is "
              "deliberate. Note that lambdas and locally defined functions all "
              "fingerprint by name, so an unchanged-looking fingerprint is not "
              "proof of an identical pipeline."
        )
        if on_mismatch == "raise":
            raise PipelineMismatchError(message, expected=stored, found=current)
        if on_mismatch == "warn":
            logger.warning("%s", message)

    pool_path = os.path.join(path, str(manifest.get("pool_file", "pool.json")))
    pool_manager.load_pool(pool_path, file_format=str(manifest.get("pool_format", "json")),
                           individual_cls=individual_cls)

    restore_rng_state(processor.rng, manifest["rng_state"])
    processor.round_counter = int(manifest.get("round_counter", 0))
    scores = manifest.get("last_selection_scores")
    processor._last_selection_scores = list(scores) if scores is not None else None

    log_path = os.path.join(path, ROUND_LOG_FILENAME)
    if os.path.exists(log_path):
        processor.round_logs = pd.read_csv(log_path).to_dict("records")
    else:
        processor.round_logs = []

    logger.info("Checkpoint %s restored: round %d, %d individuals, %d log row(s).",
                path, processor.round_counter, pool_manager.get_pool_size(),
                len(processor.round_logs))
    return manifest


def _fingerprint_differences(expected: List[Dict[str, Any]],
                             found: List[Dict[str, Any]]) -> List[str]:
    """
    Describes, step by step, how two pipeline fingerprints differ.

    Args:
        expected (List[Dict[str, Any]]): The fingerprint stored in the checkpoint.
        found (List[Dict[str, Any]]): The fingerprint of the current pipeline.

    Returns:
        List[str]: One human-readable line per difference, in pipeline order.
    """
    differences: List[str] = []
    if len(expected) != len(found):
        differences.append(
            f"step count: checkpoint has {len(expected)}, current pipeline has {len(found)}")
    for index in range(max(len(expected), len(found))):
        old = expected[index] if index < len(expected) else None
        new = found[index] if index < len(found) else None
        if old == new:
            continue
        if old is None:
            differences.append(f"step {index + 1}: absent from the checkpoint, "
                               f"current pipeline has {new.get('name')!r}")
            continue
        if new is None:
            differences.append(f"step {index + 1}: {old.get('name')!r} is missing "
                               f"from the current pipeline")
            continue
        for field in ("type", "name", "function"):
            if old.get(field) != new.get(field):
                differences.append(
                    f"step {index + 1} {field}: {old.get(field)!r} -> {new.get(field)!r}")
        old_params = old.get("params", {}) or {}
        new_params = new.get("params", {}) or {}
        for key in sorted(set(old_params) | set(new_params)):
            if old_params.get(key) != new_params.get(key):
                differences.append(
                    f"step {index + 1} ({old.get('name')!r}) param {key!r}: "
                    f"{old_params.get(key)!r} -> {new_params.get(key)!r}")
    return differences
