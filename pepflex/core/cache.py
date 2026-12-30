# -*- coding: utf-8 -*-

"""
An exact, bounded, optionally persistent cache for oracle scores.

A genetic algorithm rediscovers the same structures over and over: crossover
recombines two parents into a child one of them already was, and a mutation that
deletes the atom another mutation just added hands the parent straight back.
Every one of those duplicates is currently scored again from scratch. When the
objective is a docking run or an ML model that is the dominant cost of the whole
search, and it is pure waste.

This module keys scores on the **structure**, never on the object::

    >>> from pepflex.core.cache import ScoreCache, attribute_key
    >>> cache = ScoreCache(max_size=50_000, key_function=attribute_key("inchikey"))

Two ``Molecule`` instances with different ``individual_id`` values and the same
graph produce the same key and hit the same entry, which is the entire point.

Design commitments
------------------

**The key is exact.** It is an InChIKey, a residue sequence or a canonical
SMILES state -- never a fingerprint, never a rounded property. A cache that
returns a near-miss silently corrupts a whole study, and the failure is
invisible: the run completes and the numbers are wrong. Nothing in this module
ever compares keys approximately.

**The bound is explicit.** ``max_size`` entries, least-recently-used eviction.
An unbounded dict over a 200-generation run is a memory leak; see
:attr:`ScoreCache.max_size` for the memory arithmetic.

**Staleness is refused, not survived.** A cache file carries a fingerprint of
the scoring function that filled it. Reusing it with a different scoring
function raises :class:`StaleCacheError` by default, because a silently stale
cache is worse than no cache at all.

**``core`` stays chemistry-agnostic.** Nothing here imports RDKit or knows what
an InChIKey is. The key function is a plug, exactly as ``Mutator.individual_cls``
is the plug that keeps the operator layer agnostic: the default
:func:`state_key` serializes whatever ``get_state()`` returns, and
:func:`attribute_key` reads a named identity attribute that a domain class
chooses to expose (``Molecule.inchikey`` exists for precisely this).

References:
    Jensen, J. H. A graph-based genetic algorithm and generative model/Monte
    Carlo tree search for the exploration of chemical space. *Chem. Sci.* 2019,
    10, 3567-3572. DOI: 10.1039/C8SC05372C
    Tripp, A.; Hernandez-Lobato, J. M. Genetic algorithms are strong baselines
    for molecule generation. *arXiv* 2023, arXiv:2310.09267.
"""

import hashlib
import inspect
import json
import logging
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Hashable, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

__all__ = [
    "MISS",
    "CacheStats",
    "ScoreCache",
    "StaleCacheError",
    "CacheFormatError",
    "state_key",
    "attribute_key",
    "oracle_fingerprint",
    "DEFAULT_CACHE_SIZE",
    "CACHE_FORMAT",
    "CACHE_FORMAT_VERSION",
]


#: Default entry bound. See :attr:`ScoreCache.max_size` for the arithmetic.
DEFAULT_CACHE_SIZE: int = 100_000

#: Magic string written into every cache file, so a wrong file is rejected.
CACHE_FORMAT: str = "pepflex-score-cache"

#: Version of the on-disk layout. Bumped only on an incompatible change.
CACHE_FORMAT_VERSION: int = 1


class _Miss:
    """The sentinel returned by :meth:`ScoreCache.get` on a miss.

    A dedicated singleton rather than ``None``, because ``None`` is a perfectly
    legitimate score for an oracle that failed on one molecule, and conflating
    the two would re-run that oracle forever.
    """

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return "MISS"

    def __bool__(self) -> bool:
        return False


#: Sentinel distinguishing "not cached" from a cached ``None``.
MISS = _Miss()


class StaleCacheError(RuntimeError):
    """
    Raised when a cache file was filled by a different scoring function.

    The whole value of a cache is that its answers are the answers the oracle
    would have given. A file written by yesterday's scoring function does not
    satisfy that, so reusing it is refused rather than warned about.
    """


class CacheFormatError(ValueError):
    """Raised when a file is not a PepFlex cache file, or is of a future version."""


# --------------------------------------------------------------------------
# Key functions -- the chemistry plug
# --------------------------------------------------------------------------

def state_key(individual: Any) -> str:
    """
    Returns an exact key built from an individual's evolvable state.

    This is the chemistry-agnostic default: it asks the individual for its state
    through the protocol every ``Individual`` subclass implements, and
    serializes it deterministically. It is exact for both shipped domains --
    ``Peptide`` state is its residue SMILES list, ``Molecule`` state is its
    *canonical* SMILES -- and it is the right key for any future individual that
    has no cheaper identity.

    The class name is part of the key, so two unrelated individual types can
    never collide inside one shared cache.

    Args:
        individual (Any): An object exposing ``get_state()``. A bare string,
            list or tuple is accepted too and keyed on itself, which is what the
            DataFrame-level helpers hand in.

    Returns:
        str: A deterministic, exact key. Deterministic across processes: it is a
            JSON serialization, never Python's ``hash``, which is randomized by
            ``PYTHONHASHSEED``.
    """
    getter = getattr(individual, "get_state", None)
    if callable(getter):
        state = getter()
        prefix = type(individual).__name__
    else:
        state = individual
        prefix = type(individual).__name__
    try:
        payload = json.dumps(state, sort_keys=True, default=str, separators=(",", ":"))
    except (TypeError, ValueError):
        payload = repr(state)
    return f"{prefix}:{payload}"


def attribute_key(attribute: str,
                  fallback: Optional[Callable[[Any], str]] = state_key
                  ) -> Callable[[Any], str]:
    """
    Returns a key function reading a precomputed identity attribute.

    This is how a domain class supplies a cheaper exact key without ``core``
    learning any chemistry: ``attribute_key("inchikey")`` keys a ``Molecule`` on
    ``Molecule.inchikey``, the cached property that was added as the
    deduplication key and that nothing used until now. This function names a
    string attribute; it imports nothing and knows nothing about what the string
    means.

    Args:
        attribute (str): Name of an attribute holding a non-empty string that
            identifies the structure exactly, such as ``"inchikey"``.
        fallback (Optional[Callable[[Any], str]]): Key function used when the
            attribute is missing or empty -- an invalid structure has no
            InChIKey, and a ``Peptide`` has none at all. Defaults to
            :func:`state_key`, so one cache can hold mixed populations. Pass
            None to refuse instead.

    Returns:
        Callable[[Any], str]: The key function.

    Raises:
        ValueError: At call time, if the attribute is unusable and ``fallback``
            is None.
    """
    def key_function(individual: Any) -> str:
        value = getattr(individual, attribute, None)
        if isinstance(value, str) and value:
            return value
        if fallback is None:
            raise ValueError(
                f"Cannot key {individual!r} on attribute '{attribute}': it is "
                f"{value!r}. An invalid structure has no such identity. Pass a "
                "fallback= key function to attribute_key, or exclude invalid "
                "individuals with a validity filter before the scoring step."
            )
        return fallback(individual)

    key_function.__name__ = f"{attribute}_key"
    key_function.__doc__ = f"Keys an individual on its '{attribute}' attribute."
    return key_function


# --------------------------------------------------------------------------
# Scoring-function identity
# --------------------------------------------------------------------------

def oracle_fingerprint(scoring_function: Optional[Callable] = None,
                       version: Optional[str] = None,
                       extra: Any = None) -> str:
    """
    Returns a stamp identifying the scoring function that fills a cache.

    This is the answer to the worst failure mode a persistent cache has: a user
    edits their scoring function, reruns, and silently gets yesterday's numbers.
    The stamp goes into the cache file and is checked on load.

    The stamp combines the function's module and qualified name with a digest of
    its **source text**, so editing the body changes it. ``version`` and
    ``extra`` are mixed in for everything source text cannot see.

    **What this cannot detect.** A function whose source is unchanged but whose
    behaviour is not: new model weights on disk, a different docking grid, a
    changed environment variable, an upgraded dependency. Source text is a
    necessary check, not a sufficient one. When any of that is in play, pass an
    explicit ``version=`` (a model hash, a config digest, a date) -- that is the
    only honest way to stamp it, and the reason the parameter exists.

    Args:
        scoring_function (Optional[Callable]): The oracle. Its source is read
            with ``inspect.getsource`` where available; a builtin or a C
            extension has none, in which case only its name is used and a debug
            line says so.
        version (Optional[str]): An explicit version the caller controls. Use it
            for anything the source text does not capture.
        extra (Any): Any further JSON-serializable material to mix in, such as
            the oracle's keyword arguments.

    Returns:
        str: A 32-character hexadecimal digest.
    """
    parts: List[str] = [f"format={CACHE_FORMAT_VERSION}"]

    if scoring_function is not None:
        module = getattr(scoring_function, "__module__", "?")
        qualname = getattr(scoring_function, "__qualname__",
                           getattr(scoring_function, "__name__", repr(scoring_function)))
        parts.append(f"name={module}.{qualname}")
        try:
            parts.append("source=" + inspect.getsource(scoring_function))
        except (OSError, TypeError, IndentationError):
            logger.debug(
                "oracle_fingerprint: no source available for %s.%s; the stamp "
                "rests on its name alone. Pass version= if its behaviour can "
                "change without its name changing.", module, qualname)
            parts.append("source=<unavailable>")

    if version is not None:
        parts.append(f"version={version}")
    if extra is not None:
        try:
            parts.append("extra=" + json.dumps(extra, sort_keys=True, default=str))
        except (TypeError, ValueError):
            parts.append(f"extra={extra!r}")

    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()[:32]


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------

@dataclass
class CacheStats:
    """
    Counters describing whether a cache is earning its keep.

    Without these nobody can tell a cache that saves 90% of an expensive run
    from one that adds overhead and never hits, so they are not optional and
    they are not sampled.

    Attributes:
        hits (int): Lookups answered from the cache.
        misses (int): Lookups that had to call the oracle.
        evictions (int): Entries dropped to respect the bound.
        stores (int): Entries written, insertions and overwrites together.
        invalidations (int): Times the cache was cleared wholesale.
        size (int): Entries currently held.
        max_size (int): The configured bound.
    """

    hits: int = 0
    misses: int = 0
    evictions: int = 0
    stores: int = 0
    invalidations: int = 0
    size: int = 0
    max_size: int = DEFAULT_CACHE_SIZE

    @property
    def lookups(self) -> int:
        """Returns the total number of lookups, hits plus misses."""
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        """
        Returns the fraction of lookups answered from the cache.

        Returns:
            float: ``hits / (hits + misses)``, or 0.0 before any lookup, so that
                reporting code never has to guard against a division by zero.
        """
        total = self.lookups
        return (self.hits / total) if total else 0.0

    def as_dict(self) -> Dict[str, Any]:
        """
        Returns the counters as a plain dictionary, hit rate included.

        Returns:
            Dict[str, Any]: Suitable for logging or for a DataFrame row.
        """
        return {
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "stores": self.stores,
            "invalidations": self.invalidations,
            "size": self.size,
            "max_size": self.max_size,
            "lookups": self.lookups,
            "hit_rate": self.hit_rate,
        }

    def __str__(self) -> str:
        return (f"{self.hits} hits / {self.misses} misses "
                f"({self.hit_rate:.1%}), {self.size}/{self.max_size} entries, "
                f"{self.evictions} evictions")


# --------------------------------------------------------------------------
# The cache
# --------------------------------------------------------------------------

class ScoreCache:
    """
    A bounded, exact, optionally persistent map from structure to score.

    Eviction policy
    ---------------
    **Least recently used.** The cache holds at most :attr:`max_size` entries.
    Every :meth:`get` that hits and every :meth:`put` moves its key to the most
    recent end; an insertion that would exceed the bound drops the key at the
    least recent end and increments ``stats.evictions``. LRU is the right policy
    for a genetic algorithm: a population carries its elite structures from one
    generation to the next, so the useful keys are exactly the recently touched
    ones, while a structure last seen forty generations ago is unlikely to come
    back. Eviction never changes an answer -- it only costs a future oracle
    call -- which is why a bound is safe where an approximate key would not be.

    Memory bound
    ------------
    An entry is a key string plus a score object. With InChIKeys (27 characters,
    about 100 bytes as a Python string) and float scores, measured overhead in
    CPython is roughly 200-250 bytes per entry including the ``OrderedDict``
    node. The default bound of 100,000 entries is therefore about **20-25 MB**,
    chosen to be irrelevant next to RDKit and a scoring model while still
    covering a 200-generation run at 500 individuals per generation (100,000
    evaluations) without a single eviction. Caching a vector rather than a float
    scales that linearly; size the bound to the payload.

    Thread safety
    -------------
    Every mutation is guarded by a lock, so a cache may be shared by threads.
    It is **not** shared across processes: a ``joblib`` worker gets a copy, and
    its hits are its own. The parallel scoring path in
    :mod:`pepflex.core.parallel` therefore consults the cache in the parent and
    dispatches only the misses, which is both correct and the arrangement that
    actually saves work.

    Attributes:
        max_size (int): The entry bound. See above.
        key_function (Callable[[Any], str]): How an individual becomes a key.
        enabled (bool): When False every lookup misses and nothing is stored,
            so the cached and uncached code paths stay a single code path.
        oracle_id (Optional[str]): Identity stamp of the scoring function that
            fills this cache, checked on load.
        path (Optional[str]): Default file for :meth:`save` and :meth:`flush`.
        stats (CacheStats): The live counters.
    """

    def __init__(self, max_size: int = DEFAULT_CACHE_SIZE,
                 key_function: Callable[[Any], str] = state_key,
                 enabled: bool = True,
                 oracle_id: Optional[str] = None,
                 path: Optional[str] = None):
        """
        Initializes an empty cache.

        Args:
            max_size (int): Maximum number of entries. Must be at least 1;
                to disable caching use ``enabled=False``, which is explicit,
                rather than a bound of zero, which would thrash.
            key_function (Callable[[Any], str]): Maps an individual to an exact
                key. Defaults to :func:`state_key`. Use
                ``attribute_key("inchikey")`` for molecules.
            enabled (bool): Whether the cache does anything. Defaults to True.
            oracle_id (Optional[str]): Identity stamp of the scoring function,
                from :func:`oracle_fingerprint`. Written to disk by
                :meth:`save` and verified by :meth:`load`.
            path (Optional[str]): Default file path used by :meth:`save` and
                :meth:`flush` when they are called without one.

        Raises:
            ValueError: If ``max_size`` is below 1.
            TypeError: If ``key_function`` is not callable.
        """
        if max_size < 1:
            raise ValueError(
                f"max_size must be at least 1, got {max_size}. To run without a "
                "cache pass enabled=False, which keeps the statistics and the "
                "code path and simply never hits."
            )
        if not callable(key_function):
            raise TypeError("key_function must be callable.")

        self.max_size = int(max_size)
        self.key_function = key_function
        self.enabled = bool(enabled)
        self.oracle_id = oracle_id
        self.path = path
        self._entries: "OrderedDict[str, Any]" = OrderedDict()
        self._lock = threading.RLock()
        self.stats = CacheStats(max_size=self.max_size)

    # --- Keys ------------------------------------------------------------

    def key_for(self, individual: Any) -> str:
        """
        Returns the cache key of an individual.

        Args:
            individual (Any): The individual, or anything the configured key
                function accepts.

        Returns:
            str: The exact key.
        """
        return self.key_function(individual)

    # --- Lookup ------------------------------------------------------------

    def get(self, key: Hashable) -> Any:
        """
        Looks a key up, recording a hit or a miss.

        Args:
            key (Hashable): A key from :meth:`key_for`.

        Returns:
            Any: The cached value, or :data:`MISS` if absent or if the cache is
                disabled. ``MISS`` is a sentinel, not None, because None is a
                legitimate cached score for a molecule the oracle choked on.
        """
        if not self.enabled:
            self.stats.misses += 1
            return MISS
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                self.stats.hits += 1
                return self._entries[key]
            self.stats.misses += 1
            return MISS

    def get_individual(self, individual: Any) -> Any:
        """
        Looks an individual up through the configured key function.

        Args:
            individual (Any): The individual to look up.

        Returns:
            Any: The cached value, or :data:`MISS`.
        """
        return self.get(self.key_for(individual))

    def __contains__(self, key: object) -> bool:
        """Returns whether a key is held, without touching the statistics or LRU order."""
        with self._lock:
            return key in self._entries

    def __len__(self) -> int:
        """Returns the number of entries currently held."""
        return len(self._entries)

    def peek(self, key: Hashable, default: Any = MISS) -> Any:
        """
        Reads a key without counting a hit or a miss and without reordering.

        Args:
            key (Hashable): The key to read.
            default (Any): Returned when the key is absent.

        Returns:
            Any: The value, or ``default``. For tests and introspection.
        """
        with self._lock:
            return self._entries.get(key, default)

    def keys(self) -> List[str]:
        """
        Returns the keys held, least recently used first.

        Returns:
            List[str]: A snapshot, safe to iterate while the cache mutates.
        """
        with self._lock:
            return list(self._entries.keys())

    # --- Insertion ----------------------------------------------------------

    def put(self, key: Hashable, value: Any) -> None:
        """
        Stores a value, evicting the least recently used entry if necessary.

        Args:
            key (Hashable): The exact key.
            value (Any): The value to cache, typically a score.
        """
        if not self.enabled:
            return
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
            self._entries[key] = value
            self.stats.stores += 1
            while len(self._entries) > self.max_size:
                evicted_key, _ = self._entries.popitem(last=False)
                self.stats.evictions += 1
                logger.debug("ScoreCache: evicted %r to respect max_size=%d.",
                             evicted_key, self.max_size)
            self.stats.size = len(self._entries)

    def put_individual(self, individual: Any, value: Any) -> None:
        """
        Stores a value under an individual's key.

        Args:
            individual (Any): The individual.
            value (Any): The value to cache.
        """
        self.put(self.key_for(individual), value)

    def update(self, mapping: Iterable[Tuple[Hashable, Any]]) -> None:
        """
        Stores many key/value pairs, in order.

        Args:
            mapping (Iterable[Tuple[Hashable, Any]]): The pairs, or a dict,
                stored oldest first so that the last pair is the most recent.
        """
        items = mapping.items() if isinstance(mapping, dict) else mapping
        for key, value in items:
            self.put(key, value)

    def lookup_many(self, keys: Iterable[Hashable]
                    ) -> Tuple[Dict[int, Any], List[int]]:
        """
        Looks many keys up at once, which is the shape a batch oracle needs.

        Args:
            keys (Iterable[Hashable]): The keys, in population order.

        Returns:
            Tuple[Dict[int, Any], List[int]]: A mapping from position to cached
                value for the hits, and the positions of the misses in their
                original order. Duplicate keys *within* one batch resolve to a
                single miss position; the rest are reported as hits only after
                the oracle has run, so a batch containing the same structure
                twice calls the oracle once. That is the caller's job -- see
                :func:`pepflex.core.scoring.resolve_scores`.
        """
        hits: Dict[int, Any] = {}
        missing: List[int] = []
        for position, key in enumerate(keys):
            value = self.get(key)
            if value is MISS:
                missing.append(position)
            else:
                hits[position] = value
        return hits, missing

    # --- Invalidation -------------------------------------------------------

    def clear(self) -> None:
        """
        Drops every entry, keeping the configuration and the counters.

        ``stats.invalidations`` is incremented so that a run log shows the cache
        was emptied rather than merely never filled.
        """
        with self._lock:
            self._entries.clear()
            self.stats.invalidations += 1
            self.stats.size = 0
        logger.info("ScoreCache invalidated (%d invalidations so far).",
                    self.stats.invalidations)

    def invalidate(self) -> None:
        """Alias of :meth:`clear`, for callers who think in cache vocabulary."""
        self.clear()

    def reset_stats(self) -> None:
        """Zeroes the counters without touching the entries."""
        with self._lock:
            self.stats = CacheStats(max_size=self.max_size, size=len(self._entries))

    # --- Persistence ---------------------------------------------------------

    def to_payload(self) -> Dict[str, Any]:
        """
        Returns the serializable representation of this cache.

        The on-disk format is **JSON**, deliberately: a cache that decides
        whether an expensive study is reproducible should be readable with
        ``cat`` and diffable, and it must never be a pickle, because loading a
        pickle executes code and a cache file is exactly the kind of artifact
        that gets copied between machines and shared with collaborators.

        Layout, version 1::

            {
              "format": "pepflex-score-cache",
              "version": 1,
              "oracle_id": "9f2c...",      # or null
              "max_size": 100000,
              "n_entries": 1234,
              "entries": [["INCHIKEY-A", 1.5], ["INCHIKEY-B", 2.0]]
            }

        ``entries`` is a list of pairs rather than an object, so insertion order
        -- which is the LRU order -- survives the round trip, and so that a key
        is never constrained to be a valid JSON member name. Values must be
        JSON-serializable; a float, an int, a string, or a list of them. A
        non-serializable value raises on :meth:`save` rather than being silently
        dropped.

        Returns:
            Dict[str, Any]: The payload, ready for ``json.dump``.
        """
        with self._lock:
            return {
                "format": CACHE_FORMAT,
                "version": CACHE_FORMAT_VERSION,
                "oracle_id": self.oracle_id,
                "max_size": self.max_size,
                "n_entries": len(self._entries),
                "entries": [[key, value] for key, value in self._entries.items()],
            }

    def save(self, path: Optional[str] = None) -> str:
        """
        Writes the cache to disk, atomically.

        The file is written to a sibling temporary path and then renamed, so an
        interrupted save cannot leave a half-written cache that a later run
        would load as authoritative.

        Args:
            path (Optional[str]): Destination. Defaults to :attr:`path`.

        Returns:
            str: The path written.

        Raises:
            ValueError: If no path is available, or a value is not
                JSON-serializable.
        """
        target = path or self.path
        if not target:
            raise ValueError(
                "ScoreCache.save needs a path: pass one, or set path= on the "
                "cache so that flush() can be called without arguments."
            )
        payload = self.to_payload()
        try:
            text = json.dumps(payload)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "ScoreCache.save cannot serialize this cache to JSON: "
                f"{exc}. Cached values must be JSON-serializable (a number, a "
                "string, or a list of them). Cache the number your ranker "
                "needs, not a model object."
            ) from exc

        directory = os.path.dirname(os.path.abspath(target))
        os.makedirs(directory, exist_ok=True)
        temporary = f"{target}.tmp.{os.getpid()}"
        with open(temporary, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temporary, target)
        logger.info("ScoreCache: wrote %d entries to '%s'.",
                    payload["n_entries"], target)
        return target

    def flush(self) -> Optional[str]:
        """
        Saves to :attr:`path` if one is configured, otherwise does nothing.

        Returns:
            Optional[str]: The path written, or None when no path is set.
        """
        if not self.path:
            return None
        return self.save(self.path)

    def load(self, path: str, oracle_id: Optional[str] = None,
             on_oracle_mismatch: str = "raise", merge: bool = False) -> int:
        """
        Loads entries from a cache file into this cache.

        **This is where a changed scoring function is caught.** The file records
        the ``oracle_id`` of the function that filled it. If the expected stamp
        differs, the file was filled by different code and its answers are not
        the answers the current oracle would give.

        Args:
            path (str): The file to read.
            oracle_id (Optional[str]): The stamp the file is expected to carry.
                Defaults to this cache's :attr:`oracle_id`. When both are None
                no check is possible and a warning says so: an unstamped cache
                is trusted blindly, which is why :func:`oracle_fingerprint`
                exists.
            on_oracle_mismatch (str): What to do when the stamps differ.

                * ``"raise"`` (default): raise :class:`StaleCacheError` and load
                  nothing. Refusing is the safe default, because the failure
                  this guards against is silent and ruins a whole study.
                * ``"discard"``: log a warning, load nothing, continue with an
                  empty cache. For a long unattended run that would rather lose
                  the cache than die.
                * ``"ignore"``: load anyway. Only for a caller who knows the
                  difference is cosmetic, such as a renamed wrapper.
            merge (bool): Keep the entries already held and add the file's on
                top. Defaults to False, which replaces them.

        Returns:
            int: The number of entries loaded.

        Raises:
            StaleCacheError: On a stamp mismatch with ``on_oracle_mismatch="raise"``.
            CacheFormatError: If the file is not a PepFlex cache, or its version
                is newer than this code understands.
            FileNotFoundError: If the file does not exist.
            ValueError: If ``on_oracle_mismatch`` is not one of the three values.
        """
        if on_oracle_mismatch not in ("raise", "discard", "ignore"):
            raise ValueError(
                "on_oracle_mismatch must be 'raise', 'discard' or 'ignore', "
                f"got {on_oracle_mismatch!r}."
            )

        with open(path, "r", encoding="utf-8") as handle:
            try:
                payload = json.load(handle)
            except json.JSONDecodeError as exc:
                raise CacheFormatError(
                    f"'{path}' is not readable as JSON: {exc}. A PepFlex score "
                    "cache is a JSON document; this file is something else, or "
                    "it was truncated."
                ) from exc

        if not isinstance(payload, dict) or payload.get("format") != CACHE_FORMAT:
            raise CacheFormatError(
                f"'{path}' is not a PepFlex score cache (expected a JSON object "
                f"with format={CACHE_FORMAT!r}, found "
                f"{payload.get('format') if isinstance(payload, dict) else type(payload).__name__!r})."
            )
        version = payload.get("version")
        if not isinstance(version, int) or version > CACHE_FORMAT_VERSION:
            raise CacheFormatError(
                f"'{path}' is a version {version} cache file but this PepFlex "
                f"understands up to version {CACHE_FORMAT_VERSION}. Upgrade "
                "PepFlex, or delete the file and let it be rebuilt."
            )

        expected = oracle_id if oracle_id is not None else self.oracle_id
        found = payload.get("oracle_id")
        if expected is None and found is None:
            logger.warning(
                "ScoreCache: '%s' carries no scoring-function stamp and none "
                "was expected, so staleness cannot be checked. If you change "
                "your scoring function this cache will silently return the old "
                "function's scores. Build the cache with "
                "oracle_id=oracle_fingerprint(my_score_function).", path)
        elif expected != found:
            message = (
                f"'{path}' was filled by a different scoring function "
                f"(file stamp {found!r}, expected {expected!r}). Its scores are "
                "not the scores your current scoring function would return, so "
                "reusing them would silently corrupt this run. Delete the file "
                "to rebuild it, or pass on_oracle_mismatch='ignore' if you know "
                "the difference is cosmetic."
            )
            if on_oracle_mismatch == "raise":
                raise StaleCacheError(message)
            if on_oracle_mismatch == "discard":
                logger.warning("ScoreCache: %s Continuing with an empty cache.", message)
                if not merge:
                    with self._lock:
                        self._entries.clear()
                        self.stats.size = 0
                return 0
            logger.warning("ScoreCache: %s Loading it anyway as instructed.", message)

        entries = payload.get("entries", [])
        if not isinstance(entries, list):
            raise CacheFormatError(
                f"'{path}' has a malformed 'entries' field: expected a list of "
                f"[key, value] pairs, found {type(entries).__name__}."
            )

        with self._lock:
            if not merge:
                self._entries.clear()
            loaded = 0
            for entry in entries:
                if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                    logger.warning("ScoreCache: skipping malformed entry %r in '%s'.",
                                   entry, path)
                    continue
                key, value = entry
                self._entries[key] = value
                self._entries.move_to_end(key)
                loaded += 1
            while len(self._entries) > self.max_size:
                self._entries.popitem(last=False)
                self.stats.evictions += 1
            self.stats.size = len(self._entries)

        logger.info("ScoreCache: loaded %d entries from '%s' (%d held).",
                    loaded, path, len(self._entries))
        return loaded

    @classmethod
    def from_file(cls, path: str, key_function: Callable[[Any], str] = state_key,
                  oracle_id: Optional[str] = None,
                  max_size: Optional[int] = None,
                  on_oracle_mismatch: str = "raise",
                  missing_ok: bool = True) -> "ScoreCache":
        """
        Builds a cache from a file, or an empty one if it does not exist yet.

        This is the constructor a run script wants: the first run finds no file
        and starts empty, every later run picks up where the last stopped.

        Args:
            path (str): The cache file, also used as the default save path.
            key_function (Callable[[Any], str]): As in the constructor.
            oracle_id (Optional[str]): The expected scoring-function stamp.
            max_size (Optional[int]): The entry bound. Defaults to the bound
                recorded in the file, or :data:`DEFAULT_CACHE_SIZE`.
            on_oracle_mismatch (str): As in :meth:`load`.
            missing_ok (bool): Return an empty cache when the file is absent.
                Defaults to True. Pass False to insist the file exists.

        Returns:
            ScoreCache: The cache, loaded if the file was there.

        Raises:
            FileNotFoundError: If the file is absent and ``missing_ok`` is False.
        """
        bound = max_size
        exists = os.path.exists(path)
        if exists and bound is None:
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    bound = json.load(handle).get("max_size")
            except Exception:
                bound = None
        cache = cls(max_size=int(bound) if bound else DEFAULT_CACHE_SIZE,
                    key_function=key_function, oracle_id=oracle_id, path=path)
        if exists:
            cache.load(path, oracle_id=oracle_id,
                       on_oracle_mismatch=on_oracle_mismatch)
        elif not missing_ok:
            raise FileNotFoundError(path)
        else:
            logger.info("ScoreCache: '%s' does not exist yet; starting empty.", path)
        return cache

    # --- Reporting ------------------------------------------------------------

    def log_stats(self, context: str = "", level: int = logging.INFO) -> None:
        """
        Logs the current statistics on one line.

        Args:
            context (str): A prefix identifying the run or round.
            level (int): The logging level. Defaults to ``logging.INFO``.
        """
        prefix = f"{context}: " if context else ""
        logger.log(level, "%sScoreCache %s", prefix, self.stats)

    def __repr__(self) -> str:
        state = "enabled" if self.enabled else "disabled"
        return (f"ScoreCache({state}, {len(self._entries)}/{self.max_size} entries, "
                f"key={getattr(self.key_function, '__name__', '?')}, "
                f"hit_rate={self.stats.hit_rate:.1%})")
