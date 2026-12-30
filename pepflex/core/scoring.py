# -*- coding: utf-8 -*-

"""
Scoring steps: batch-native oracles, caching and parallel dispatch.

An ``Evaluator`` pipeline step is a ``DataFrame -> DataFrame`` function, and the
frame holds the whole population. A scoring step built here exploits that in
three ways, each independently opt-in:

#. **Caching.** Identical structures are looked up in a
   :class:`~pepflex.core.cache.ScoreCache` and never re-scored. See that module
   for the key strategy, the bound and the staleness guard.
#. **Batch-native oracles.** A step may declare that it wants *all* the inputs
   at once and returns *all* the scores, instead of being mapped row by row. An
   ML model is many times faster per molecule in a batch of 500 than in 500
   calls, and the pipeline already has the batch in hand.
#. **Parallelism.** Expensive oracles can be dispatched across processes. Serial
   by default; see :mod:`pepflex.core.parallel` for why.

The three compose in the order that saves the most work: the cache is consulted
first, duplicates *within* the batch are collapsed second, and only the
remaining distinct unknown structures reach the oracle -- once each, in one
batch, optionally in parallel.

Relationship to the uniqueness filters
--------------------------------------
``pepflex.molecule.filters.UniquenessFilter`` and ``uniqueness_step``
deduplicate *within* one pool: they **drop rows**, so a population of 500 with
120 repeats becomes 380 individuals and the repeats are gone from the run. This
module deduplicates *across time*: it **keeps every row** and its score, and
merely declines to call the oracle twice for the same structure, whether the
repeat is in this generation or was first seen forty generations ago. They
compose cleanly and are both worth having: put ``uniqueness_step`` early to stop
the pool filling with clones, and cache the scoring step to stop paying for the
clones that remain and for every structure a later generation rediscovers.
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Sequence

import pandas as pd

from .cache import MISS, ScoreCache
from .parallel import check_picklable, effective_n_jobs, parallel_map

logger = logging.getLogger(__name__)

__all__ = [
    "BATCH_NATIVE_ATTRIBUTE",
    "batch_native",
    "is_batch_native",
    "resolve_scores",
    "scoring_step",
]


#: Attribute marking a callable as batch-native. Set by :func:`batch_native`.
BATCH_NATIVE_ATTRIBUTE = "pepflex_batch_native"


def batch_native(function: Callable[[Sequence[Any]], Sequence[float]]
                 ) -> Callable[[Sequence[Any]], Sequence[float]]:
    """
    Marks a scoring function as taking all inputs at once.

    A batch-native oracle has signature ``(inputs) -> scores``: it receives a
    list of SMILES (or whatever the input column holds) and must return a
    sequence of exactly the same length, in the same order. A row-wise oracle
    has signature ``(input) -> score`` and is mapped.

    The marker is an attribute rather than signature introspection, because a
    function taking one argument is indistinguishable either way and guessing
    wrong is a confusing failure -- a row-wise oracle handed a list usually
    returns one number for the whole population rather than raising.

    Usage::

        @batch_native
        def score_all(smiles_list):
            return model.predict(featurize(smiles_list))

    Args:
        function (Callable[[Sequence[Any]], Sequence[float]]): The batch oracle.

    Returns:
        Callable[[Sequence[Any]], Sequence[float]]: The same function, marked.
            It is returned unwrapped, so it stays picklable and keeps its name.
    """
    setattr(function, BATCH_NATIVE_ATTRIBUTE, True)
    return function


def is_batch_native(function: Callable) -> bool:
    """
    Returns whether a callable declared itself batch-native.

    Args:
        function (Callable): The callable to inspect.

    Returns:
        bool: True if :func:`batch_native` marked it.
    """
    return bool(getattr(function, BATCH_NATIVE_ATTRIBUTE, False))


def _call_oracle(score_function: Callable, inputs: List[Any], batch: bool,
                 n_jobs: Optional[int], backend: str) -> List[Any]:
    """
    Calls the oracle over a list of inputs and returns one score per input.

    Args:
        score_function (Callable): The oracle.
        inputs (List[Any]): The distinct inputs still needing a score.
        batch (bool): Whether the oracle is batch-native.
        n_jobs (Optional[int]): Worker count for the row-wise path.
        backend (str): joblib backend.

    Returns:
        List[Any]: One score per input, in input order.

    Raises:
        ValueError: If a batch-native oracle returns the wrong number of scores,
            which would otherwise misalign every score in the population with
            the wrong molecule -- a silent, total corruption.
    """
    if not inputs:
        return []

    if batch:
        workers = effective_n_jobs(n_jobs)
        if workers > 1:
            check_picklable(score_function, "batch scoring function")
            chunk_size = (len(inputs) + workers - 1) // workers
            chunks = [inputs[start:start + chunk_size]
                      for start in range(0, len(inputs), chunk_size)]
            scored: List[Any] = []
            for chunk, chunk_scores in zip(
                    chunks, parallel_map(score_function, chunks, n_jobs=workers,
                                         backend=backend, check=False,
                                         role="batch scoring function")):
                chunk_scores = list(chunk_scores)
                if len(chunk_scores) != len(chunk):
                    raise ValueError(
                        f"Batch scoring function '{getattr(score_function, '__name__', '?')}' "
                        f"returned {len(chunk_scores)} scores for a chunk of "
                        f"{len(chunk)} inputs. A batch-native oracle must return "
                        "exactly one score per input, in the same order."
                    )
                scored.extend(chunk_scores)
            return scored

        scores = list(score_function(inputs))
        if len(scores) != len(inputs):
            raise ValueError(
                f"Batch scoring function '{getattr(score_function, '__name__', '?')}' "
                f"returned {len(scores)} scores for {len(inputs)} inputs. A "
                "batch-native oracle must return exactly one score per input, "
                "in the same order; otherwise every score in the population is "
                "attached to the wrong molecule."
            )
        return scores

    return parallel_map(score_function, inputs, n_jobs=n_jobs, backend=backend,
                        role="scoring function")


def resolve_scores(inputs: Sequence[Any],
                   keys: Sequence[Any],
                   score_function: Callable,
                   cache: Optional[ScoreCache] = None,
                   batch: Optional[bool] = None,
                   n_jobs: Optional[int] = 1,
                   backend: str = "loky") -> List[Any]:
    """
    Returns one score per input, calling the oracle once per distinct unknown key.

    This is the whole saving, in one function, and it is what makes "the oracle
    is called exactly once per distinct structure" a property rather than an
    aspiration:

    #. every key is looked up in the cache;
    #. the misses are collapsed by key, so a population holding the same
       structure eleven times produces **one** oracle call, not eleven;
    #. the distinct unknowns are scored, in one batch if the oracle is
       batch-native, optionally across processes;
    #. the results are written back to the cache and broadcast to every position
       that shares the key.

    Positions are preserved throughout, so the returned list lines up with
    ``inputs`` exactly.

    Args:
        inputs (Sequence[Any]): What the oracle consumes, usually SMILES, one
            per row, in population order.
        keys (Sequence[Any]): The exact cache key of each input, same length and
            order. Two rows with the same key must be the same structure: that
            is the contract the cache's correctness rests on.
        score_function (Callable): The oracle.
        cache (Optional[ScoreCache]): The cache. None, or a cache with
            ``enabled=False``, means every key misses and nothing is stored --
            and the code path is otherwise *the same path*, which is what makes
            the cached and uncached results provably equal rather than merely
            believed equal.
        batch (Optional[bool]): Whether the oracle is batch-native. None (the
            default) asks the function itself, through :func:`is_batch_native`.
        n_jobs (Optional[int]): Worker count. Defaults to 1, serial.
        backend (str): joblib backend.

    Returns:
        List[Any]: One score per input, in input order.

    Raises:
        ValueError: If ``inputs`` and ``keys`` have different lengths.
    """
    if len(inputs) != len(keys):
        raise ValueError(
            f"resolve_scores got {len(inputs)} inputs and {len(keys)} keys; "
            "they must line up one-to-one, since the key is what decides "
            "whether an input is re-scored."
        )
    if not inputs:
        return []

    if batch is None:
        batch = is_batch_native(score_function)

    scores: List[Any] = [None] * len(inputs)
    unknown_positions_by_key: Dict[Any, List[int]] = {}

    for position, key in enumerate(keys):
        cached = cache.get(key) if cache is not None else MISS
        if cached is not MISS:
            scores[position] = cached
            continue
        unknown_positions_by_key.setdefault(key, []).append(position)

    if unknown_positions_by_key:
        distinct_keys = list(unknown_positions_by_key.keys())
        distinct_inputs = [inputs[unknown_positions_by_key[key][0]] for key in distinct_keys]

        logger.debug("resolve_scores: %d rows, %d distinct unknown structures "
                     "to score (batch=%s, n_jobs=%s).",
                     len(inputs), len(distinct_inputs), batch, n_jobs)

        computed = _call_oracle(score_function, distinct_inputs, batch, n_jobs, backend)

        for key, value in zip(distinct_keys, computed):
            if cache is not None:
                cache.put(key, value)
            for position in unknown_positions_by_key[key]:
                scores[position] = value

    return scores


def scoring_step(score_function: Callable,
                 input_column: str,
                 output_column: str = "score",
                 key_column: Optional[str] = None,
                 cache: Optional[ScoreCache] = None,
                 batch: Optional[bool] = None,
                 n_jobs: Optional[int] = 1,
                 backend: str = "loky",
                 name: Optional[str] = None
                 ) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """
    Returns an ``Evaluator`` pipeline step that scores a population.

    The step reads ``input_column``, writes ``output_column``, and leaves every
    other column and every row untouched -- it scores, it does not filter. Rows
    are never reordered, so a ranker downstream sees the frame it expects.

    Chemistry-agnostic, like everything in ``core``: it names columns, and the
    domain decides what they hold. A molecule run passes
    ``input_column="smiles"`` and ``key_column="inchikey"``, both of which
    ``Molecule._state_dict`` already exports. A peptide run passes
    ``input_column="smiles_sequence"``; a ``Peptide`` has no InChIKey, so its key
    is its residue sequence, which is exact and is what the default keying
    produces from that same column.

    Args:
        score_function (Callable): The oracle. Row-wise ``(input) -> score`` by
            default, or batch-native ``(inputs) -> scores`` when decorated with
            :func:`batch_native`.
        input_column (str): Column handed to the oracle. Required: there is no
            safe default, since guessing it wrong would score the wrong thing.
        output_column (str): Column the scores are written to. Defaults to
            ``"score"``. Overwritten if it already exists.
        key_column (Optional[str]): Column holding the exact cache key, such as
            ``"inchikey"``. Defaults to None, which keys on the input column
            itself -- correct whenever the input is already a canonical
            representation, which is true of ``Molecule``'s canonical SMILES and
            of a ``Peptide``'s residue list. A value in the key column that is
            empty or missing falls back to the input, so an invalid structure
            with no InChIKey is still scored exactly once rather than sharing a
            bogus empty key with every other invalid structure.
        cache (Optional[ScoreCache]): The score cache. Defaults to None, no
            caching.
        batch (Optional[bool]): Override the batch-native marker.
        n_jobs (Optional[int]): Worker count. Defaults to 1, serial.
        backend (str): joblib backend.
        name (Optional[str]): ``__name__`` of the returned step, which the
            evaluator uses in its logs and in the names of saved frames.
            Defaults to ``"score_<output_column>"``.

    Returns:
        Callable[[pandas.DataFrame], pandas.DataFrame]: The pipeline step.

    Raises:
        TypeError: If ``score_function`` is not callable.
    """
    if not callable(score_function):
        raise TypeError("score_function must be callable.")

    step_name = name or f"score_{output_column}"

    def score_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return df
        if input_column not in df.columns:
            raise KeyError(
                f"Scoring step '{step_name}' needs column '{input_column}'; the "
                f"frame has {list(df.columns)}. Molecule populations export "
                "'smiles' and 'inchikey'; peptide populations export "
                "'smiles_sequence'."
            )

        # The oracle receives the column's values exactly as they are; only the
        # *keys* are coerced to something hashable, so a peptide oracle still
        # gets the list it expects rather than a tuple.
        inputs = df[input_column].tolist()
        fallback_keys = [_hashable(value) for value in inputs]

        if key_column and key_column in df.columns:
            raw_keys = df[key_column].tolist()
            keys = [
                raw if isinstance(raw, str) and raw else fallback_keys[position]
                for position, raw in enumerate(raw_keys)
            ]
        else:
            if key_column:
                logger.debug(
                    "Scoring step '%s': key column '%s' is absent; keying on "
                    "'%s' instead, which is exact as long as it is canonical.",
                    step_name, key_column, input_column)
            keys = fallback_keys

        scores = resolve_scores(inputs, keys, score_function, cache=cache,
                                batch=batch, n_jobs=n_jobs, backend=backend)

        result = df.copy()
        result[output_column] = scores
        if cache is not None:
            cache.log_stats(context=step_name, level=logging.DEBUG)
        return result

    score_dataframe.__name__ = step_name
    return score_dataframe


def _hashable(value: Any) -> Any:
    """
    Returns a hashable, exact stand-in for a cell value.

    A ``Peptide`` exports its state as a *list* of residue SMILES, and a list
    cannot be a dict key. A tuple of the same strings can, and it is exactly as
    exact.

    Args:
        value (Any): A cell from the input column.

    Returns:
        Any: ``value`` itself when already hashable, a tuple when it is a list,
            and its ``repr`` as a last resort -- never a lossy digest.
    """
    if isinstance(value, list):
        return tuple(_hashable(item) for item in value)
    try:
        hash(value)
        return value
    except TypeError:
        return repr(value)
