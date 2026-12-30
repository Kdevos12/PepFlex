# -*- coding: utf-8 -*-

"""
Opt-in process parallelism for scoring and for the operators.

The objective function is almost always the bottleneck of an evolutionary
screen, and :class:`~pepflex.core.evaluator.Evaluator` is already
DataFrame-shaped -- that is, already batch-shaped -- so the whole population is
available at once. Generating offspring is not free either: an RDKit crossover
costs milliseconds per child, and a few hundred children per generation adds up.
This module parallelizes both, over processes, with ``joblib``.

**Serial is the default, everywhere.** Spawning two processes to run a fast
oracle costs more than it saves: every call pays interpreter startup, pickling
and queue transit. On the two-core machine this module was written on, a
microsecond-scale oracle runs roughly an order of magnitude *slower* with
``n_jobs=2`` than with ``n_jobs=1``. Parallelism pays only when a single call is
expensive -- a docking run, a neural network, a conformer search -- and the
honest advice is to measure before switching it on.

The problems parallelism creates here, and what this module does about them
----------------------------------------------------------------------------

**RDKit ``Mol`` objects and pickling.** A ``Mol`` pickles only through RDKit's
own serializer, drops properties and conformers unless they are explicitly
enabled, and is expensive to move. Nothing in this module ever sends one to a
worker. Every parallel entry point ships the **evolvable state** -- a SMILES
string, a list of residue SMILES -- and the worker parses it locally. That is
not a workaround: it is why ``Molecule`` keeps the canonical SMILES as the truth
and the ``Mol`` as a lazy cache in the first place. Operators are likewise built
*inside* the worker from a factory, so a mutator holding a CReM database handle
or a loaded model never has to cross a process boundary.

**The random stream.** Seeding every worker with the same value makes every
worker draw the same numbers, which is a silent, catastrophic loss of diversity:
a population of n children becomes n copies of the same few. Handing each worker
a live ``Generator`` is no better, since each process would get a copy of the
*same* state. The correct tool is :meth:`numpy.random.SeedSequence.spawn`, which
derives provably independent child streams from one parent seed; see
:func:`spawn_child_seeds`. Each unit of work gets its own child stream, keyed to
its **position in the population**, so the streams do not depend on which worker
picked the item up or in what order.

**Reproducibility.** Because the child streams are derived from the position and
not from the worker, a parallel run and a serial run with the same seed produce
bit-identical results, and ``n_jobs=2`` and ``n_jobs=8`` agree as well. The one
configuration where that cannot hold is a step handed a live ``Generator``
instead of an integer seed: the draws would then depend on consumption order.
That configuration is **refused**, loudly, with
:class:`IrreproducibleParallelError`, rather than quietly producing a number
nobody can reproduce.

**Functions a worker cannot see.** A lambda, a closure, or a function defined
inside another function cannot be pickled, and the stock failure is an
inscrutable ``PicklingError`` raised from deep inside joblib after the pool has
started. Every parallel entry point here checks the callable *before* dispatch
and raises :class:`UnpicklableFunctionError`, which names the offending object
and says what to do about it.

References:
    Tripp, A.; Hernandez-Lobato, J. M. Genetic algorithms are strong baselines
    for molecule generation. *arXiv* 2023, arXiv:2310.09267. (``mol_ga``, whose
    joblib-based parallel offspring generation this module follows.)
    Polishchuk, P. CReM: chemically reasonable mutations framework for structure
    generation. *J. Cheminform.* 2020, 12, 28. DOI: 10.1186/s13321-020-00431-w
    (``ncores``, the precedent for exposing a worker count at all.)
"""

import logging
import os
import pickle
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "JOBLIB_AVAILABLE",
    "UnpicklableFunctionError",
    "IrreproducibleParallelError",
    "require_joblib",
    "check_picklable",
    "effective_n_jobs",
    "spawn_child_seeds",
    "parallel_map",
    "parallel_mutation_step",
    "DEFAULT_BACKEND",
]

try:
    import joblib

    JOBLIB_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without joblib
    joblib = None
    JOBLIB_AVAILABLE = False

#: joblib backend used by default. ``loky`` is joblib's own process pool: it
#: survives a worker crash, does not inherit the parent's signal handlers, and
#: unlike ``multiprocessing`` it does not fork a process that has already
#: imported RDKit, which is the configuration most likely to deadlock.
DEFAULT_BACKEND = "loky"


class UnpicklableFunctionError(TypeError):
    """
    Raised when a callable cannot reach a worker process.

    Carries the actionable message rather than letting joblib raise a pickling
    traceback from inside its own machinery, where the user's lambda is nowhere
    to be seen.
    """


class IrreproducibleParallelError(ValueError):
    """
    Raised when a parallel configuration could not be reproduced from a seed.

    Publishing an irreproducible number is a worse outcome than a run that
    refuses to start, so this is an error and not a warning.
    """


# --------------------------------------------------------------------------
# Availability and sizing
# --------------------------------------------------------------------------

def require_joblib(feature: str = "parallel execution") -> None:
    """
    Raises a clear error if ``joblib`` is not importable.

    ``joblib`` is **not** a declared dependency of PepFlex. It arrives
    transitively (``crem`` and ``scikit-learn`` both require it) and is present
    in the usual environment, but a minimal install may not have it. Parallelism
    is opt-in, so the import is deliberately lazy and only this path fails.

    Args:
        feature (str): What was being attempted, named in the message.

    Raises:
        ImportError: If joblib is missing.
    """
    if not JOBLIB_AVAILABLE:
        raise ImportError(
            f"{feature} needs joblib, which is not installed. It is not a "
            "declared PepFlex dependency: install it with "
            "`pip install joblib`, or keep the default n_jobs=1, which never "
            "imports it."
        )


def effective_n_jobs(n_jobs: Optional[int]) -> int:
    """
    Resolves a requested worker count to the number of processes actually used.

    Args:
        n_jobs (Optional[int]): The request. ``1`` or None means serial, which
            is the default throughout PepFlex. ``-1`` means every detected core,
            ``-2`` every core but one, as in joblib and scikit-learn. A value
            above the core count is clamped, with a warning: oversubscribing
            processes on a machine with two cores only adds context switching.

    Returns:
        int: The number of processes, at least 1. A result of 1 means the caller
            must take the serial path and never import joblib.
    """
    if n_jobs is None:
        return 1
    n_jobs = int(n_jobs)
    if n_jobs == 1:
        return 1

    detected = os.cpu_count() or 1
    if n_jobs < 0:
        resolved = max(1, detected + 1 + n_jobs)
    elif n_jobs == 0:
        raise ValueError(
            "n_jobs=0 is meaningless. Use 1 for serial (the default), -1 for "
            "every core, or a positive worker count."
        )
    else:
        resolved = n_jobs

    if resolved > detected:
        logger.warning(
            "n_jobs=%d exceeds the %d detected cores; using %d. More processes "
            "than cores cannot make a CPU-bound oracle faster.",
            n_jobs, detected, detected)
        resolved = detected
    return max(1, resolved)


# --------------------------------------------------------------------------
# Picklability
# --------------------------------------------------------------------------

def check_picklable(function: Callable, role: str = "function") -> None:
    """
    Verifies that a callable can be sent to a worker process, before dispatch.

    This is the classic multiprocessing failure in this codebase: a user writes
    their scoring function as a lambda or defines it inside their run function,
    switches ``n_jobs`` on, and gets a ``PicklingError`` raised from inside
    joblib's reducer with no indication of which of their objects is at fault.
    Checking here turns that into one sentence naming the object and the fix.

    Args:
        function (Callable): The callable about to be dispatched.
        role (str): What it is, used in the message (``"scoring function"``,
            ``"mutator factory"``).

    Raises:
        UnpicklableFunctionError: If the callable cannot be pickled, with a
            message naming the likely cause.
        TypeError: If ``function`` is not callable at all.
    """
    if not callable(function):
        raise TypeError(f"The {role} must be callable, got {type(function).__name__}.")

    qualname = getattr(function, "__qualname__", getattr(function, "__name__", ""))
    is_lambda = "<lambda>" in qualname
    is_local = "<locals>" in qualname

    try:
        pickle.dumps(function)
        return
    except Exception as exc:
        if is_lambda:
            hint = (
                "It is a lambda. A lambda has no importable name, so a worker "
                "process cannot find it. Define it with `def` at module level, "
                "or use functools.partial over a module-level function."
            )
        elif is_local:
            hint = (
                f"It is defined inside another function ({qualname}), so a "
                "worker process cannot import it. Move it to module level and "
                "pass any captured values with functools.partial, or make it a "
                "callable class instance whose attributes are picklable."
            )
        else:
            hint = (
                "It closes over, or holds, something that cannot be pickled -- "
                "an open file, a database connection, a thread lock, an RDKit "
                "Mol, a compiled model handle. Load such a resource lazily "
                "inside the function, on first call, so each worker builds its "
                "own instead of receiving one."
            )
        raise UnpicklableFunctionError(
            f"The {role} {qualname or function!r} cannot be sent to a worker "
            f"process. {hint}\n"
            f"Underlying error: {type(exc).__name__}: {exc}\n"
            "Alternatively keep n_jobs=1, the default, which never pickles "
            "anything and is faster for a cheap objective anyway."
        ) from exc


# --------------------------------------------------------------------------
# Random streams
# --------------------------------------------------------------------------

def spawn_child_seeds(seed: Union[int, np.random.SeedSequence, None],
                      count: int) -> List[np.random.SeedSequence]:
    """
    Derives independent child random streams from one parent seed.

    This is the correct primitive, and the only one that gives both properties a
    parallel GA needs at once:

    * **Independence.** The children are derived by hashing distinct spawn keys
      into the parent entropy, so their streams are statistically independent.
      Seeding every worker with the same integer -- the usual mistake -- makes
      every worker draw the *same* numbers, so a parallel mutation step produces
      n copies of one child instead of n different children, and the diversity
      the population depends on is gone without any error being raised.
    * **Reproducibility.** Child ``i`` depends only on the parent seed and on
      ``i``, never on how many workers there are, which worker took the item, or
      what order results came back in. One seed therefore reproduces the whole
      run, serial or parallel, at any ``n_jobs``.

    A ``SeedSequence`` is cheap and picklable, so it is what crosses the process
    boundary; each worker turns its own into a ``Generator`` locally.

    Args:
        seed (Union[int, numpy.random.SeedSequence, None]): The parent seed. An
            integer or a ``SeedSequence`` makes the run reproducible; None draws
            fresh entropy from the OS and does not.
        count (int): How many child streams to derive.

    Returns:
        List[numpy.random.SeedSequence]: ``count`` independent child sequences,
            in order. Index them by position in the population, not by worker.

    Raises:
        TypeError: If ``seed`` is a ``numpy.random.Generator``. A live generator
            cannot be spawned from reproducibly -- its state depends on how much
            has already been drawn from it -- so this names the mistake instead
            of silently reading entropy out of it.
    """
    if isinstance(seed, np.random.Generator):
        raise TypeError(
            "spawn_child_seeds needs an integer seed or a SeedSequence, not a "
            "live numpy.random.Generator. A Generator's state depends on how "
            "much has already been drawn from it, so streams derived from it "
            "are not reproducible from the seed alone. Pass the integer you "
            "seeded the run with."
        )
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}.")
    parent = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    return list(parent.spawn(count))


# --------------------------------------------------------------------------
# Mapping
# --------------------------------------------------------------------------

def parallel_map(function: Callable[..., Any],
                 items: Sequence[Any],
                 n_jobs: Optional[int] = 1,
                 backend: str = DEFAULT_BACKEND,
                 batch_size: Union[int, str] = "auto",
                 verbose: int = 0,
                 check: bool = True,
                 role: str = "function") -> List[Any]:
    """
    Applies a function to every item, serially by default or over processes.

    Results are returned **in the order of the input**, whatever order the
    workers finished in, so a caller can zip them straight back onto a
    DataFrame. With ``n_jobs=1`` this is a plain loop: joblib is not imported,
    nothing is pickled, and the result is by construction identical to the
    parallel one for a deterministic function.

    Args:
        function (Callable[..., Any]): Applied to each item. Must be importable
            from a worker process when ``n_jobs != 1``; see
            :func:`check_picklable`.
        items (Sequence[Any]): The items. Must themselves be picklable when
            parallel -- ship states, not RDKit ``Mol`` objects.
        n_jobs (Optional[int]): Worker count, resolved by
            :func:`effective_n_jobs`. Defaults to 1, serial.
        backend (str): joblib backend. Defaults to ``"loky"``. Use
            ``"threading"`` only for a function that releases the GIL.
        batch_size (Union[int, str]): joblib's dispatch batch size. ``"auto"``
            lets joblib adapt; a fixed integer is worth setting when individual
            calls are uniformly expensive.
        verbose (int): joblib verbosity. 0 is silent.
        check (bool): Verify picklability before dispatch. Defaults to True.
            Only switch it off in a hot loop that has already checked.
        role (str): Name used in error messages.

    Returns:
        List[Any]: One result per item, in input order.
    """
    items = list(items)
    if not items:
        return []

    workers = effective_n_jobs(n_jobs)
    if workers == 1:
        return [function(item) for item in items]

    require_joblib(f"parallel_map over {len(items)} items")
    if check:
        check_picklable(function, role)

    logger.info("parallel_map: dispatching %d items over %d %s workers.",
                len(items), workers, backend)
    with joblib.Parallel(n_jobs=workers, backend=backend,
                         batch_size=batch_size, verbose=verbose) as parallel:
        return list(parallel(joblib.delayed(function)(item) for item in items))


# --------------------------------------------------------------------------
# Parallel operators
# --------------------------------------------------------------------------

def _mutate_one(payload: Tuple[int, Any, np.random.SeedSequence, Callable, float]
                ) -> Tuple[int, Any, bool]:
    """
    Applies one mutation in a worker process.

    Module-level on purpose: this is the function joblib pickles, so it must be
    importable by name. Everything variable travels in ``payload``, and the
    mutator is **built here**, inside the worker, from the factory -- so an
    operator holding a CReM database handle or a loaded model is constructed
    once per worker rather than shipped.

    Args:
        payload (Tuple): ``(position, state, child_seed, mutator_factory,
            probability)``.

    Returns:
        Tuple[int, Any, bool]: The position, the resulting state, and whether
            the mutator was applied and changed it. The position is returned so
            results can be reordered deterministically even though the work was
            not.
    """
    position, state, child_seed, mutator_factory, probability = payload
    rng = np.random.default_rng(child_seed)

    if rng.random() >= probability:
        return position, state, False

    mutator = mutator_factory(rng)
    try:
        new_state = mutator.apply_mutations(state)
    except Exception as exc:  # pragma: no cover - operator-specific
        logger.error("Parallel mutation failed at position %d: %s", position, exc)
        return position, state, False
    return position, new_state, new_state != state


def parallel_mutation_step(mutator_factory: Callable[[np.random.Generator], Any],
                           probability_of_application: float = 1.0,
                           seed: Optional[int] = None,
                           n_jobs: Optional[int] = 1,
                           elitist: bool = True,
                           backend: str = DEFAULT_BACKEND,
                           name: str = "parallel_mutation"
                           ) -> Callable[[List[Any]], List[Any]]:
    """
    Returns a round-pipeline mutation step that can run over processes.

    Register it exactly like the built-in mutation steps::

        processor.add_pipeline_step(
            'mutation',
            parallel_mutation_step(make_graph_mutator, probability_of_application=0.9,
                                   seed=20261226, n_jobs=2),
            'Mutate in parallel')

    where ``make_graph_mutator`` is a **module-level** function taking an ``rng``
    and returning a mutator. The factory indirection is what keeps RDKit out of
    the pickle stream: only states (strings) and the factory's import path
    travel, and each worker builds its own operator.

    Reproducibility
    ---------------
    Child stream ``i`` is derived from ``seed`` and from individual ``i``'s
    position, so this step gives bit-identical output at ``n_jobs=1``,
    ``n_jobs=2`` and ``n_jobs=8``. That makes the serial path a genuine
    reference implementation rather than an approximation of the parallel one.

    Note that it does **not** reproduce
    ``RoundProcessor._execute_mutation_step`` draw for draw: that step consumes
    the processor's own generator sequentially, so its stream depends on how
    many individuals preceded each decision, which is precisely the dependency
    that cannot be parallelized. Both are reproducible; they are reproducible to
    different sequences. Pick one per study and stay with it.

    Args:
        mutator_factory (Callable[[numpy.random.Generator], Any]): Builds the
            mutator, given that unit's generator. Must be importable from a
            worker when ``n_jobs != 1``. Any object exposing
            ``apply_mutations(state) -> state`` works, which is every PepFlex
            operator family.
        probability_of_application (float): Probability, per individual, that
            the mutator is applied at all. Drawn from that individual's own
            child stream.
        seed (Optional[int]): Parent seed. **Required when ``n_jobs != 1``**:
            without it the run cannot be reproduced, and this step refuses
            rather than let an irreproducible number be published. Serial runs
            may leave it None and get fresh entropy.
        n_jobs (Optional[int]): Worker count. Defaults to 1, serial.
        elitist (bool): When True (the default) parents are kept and children
            appended after them, matching
            ``RoundProcessor._execute_elitist_mutation_step``: a mutation can
            then only add information, and truncation decides who survives.
            **This grows the pool**, so the round needs a truncation step after
            its evaluation. When False the mutant replaces its parent in place.
        backend (str): joblib backend. Defaults to ``"loky"``.
        name (str): ``__name__`` given to the returned step, which the round
            processor and the evaluator use in their logs.

    Returns:
        Callable[[List[Any]], List[Any]]: The pipeline step, taking and
            returning a list of individuals.

    Raises:
        IrreproducibleParallelError: If ``n_jobs != 1`` and no seed was given.
        TypeError: If ``mutator_factory`` is not callable.
    """
    if not callable(mutator_factory):
        raise TypeError("mutator_factory must be callable, taking an rng and "
                        "returning an object with apply_mutations(state).")

    workers = effective_n_jobs(n_jobs)
    if workers > 1 and seed is None:
        raise IrreproducibleParallelError(
            f"parallel_mutation_step was asked for {workers} workers with no "
            "seed. Each unit of work needs its own random stream derived from a "
            "parent seed; with no parent seed the streams come from OS entropy "
            "and the run cannot be reproduced. Pass seed=<int>, or keep "
            "n_jobs=1 if you genuinely want an unseeded serial run."
        )
    if workers > 1:
        check_picklable(mutator_factory, "mutator factory")

    def mutation_step(individuals: List[Any]) -> List[Any]:
        if not individuals:
            return list(individuals)

        child_seeds = spawn_child_seeds(seed, len(individuals))
        payloads = [
            (position, individual.get_state(), child_seeds[position],
             mutator_factory, probability_of_application)
            for position, individual in enumerate(individuals)
        ]

        results = parallel_map(_mutate_one, payloads, n_jobs=workers,
                               backend=backend, check=False)
        by_position = {position: (state, changed) for position, state, changed in results}

        output: List[Any] = []
        n_children = 0
        for position, individual in enumerate(individuals):
            new_state, changed = by_position[position]
            if not changed:
                output.append(individual)
                continue
            child = type(individual).from_state(new_state, source_generation_params={
                "type": "mutation",
                "parent_id": individual.individual_id,
                "mutator_applied": name,
            })
            child.add_history_entry("round_mutation", {
                "mutator_applied": name,
                "parent_id": individual.individual_id,
            })
            if elitist:
                # The parent stays in the pool next to its child; truncation
                # after the evaluation step decides which of the two survives.
                output.append(individual)
            output.append(child)
            n_children += 1

        logger.info("%s: %d of %d individuals mutated (%d workers, elitist=%s).",
                    name, n_children, len(individuals), workers, elitist)
        return output

    mutation_step.__name__ = name
    return mutation_step
