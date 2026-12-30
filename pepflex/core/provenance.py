# -*- coding: utf-8 -*-

"""
Provenance: reading back what a run recorded about itself.

Every PepFlex individual already records where it came from.
:meth:`pepflex.core.round.RoundProcessor._execute_mutation_step` and its elitist
counterpart write a ``round_mutation`` history entry naming the ``parent_id``
and the ``mutator_applied``; ``_execute_crossover_step`` writes a ``crossover``
entry naming both parents, the operator that recombined them, and a
``source_generation_params`` carrying ``operator``, ``parent1_id`` and
``parent2_id``; replenishment stamps ``reason=replenishment``.
Until this module, **nothing read any of it**. A user who had just burned a
week of GPU time on 200 generations could not answer the questions a paper
requires: which starting molecule did the winner descend from, which of the
twelve configured operators actually contributed anything, how did score and
diversity move, what did the search explore.

This module is that reading layer. It writes nothing new into an individual and
changes nothing about what a round records; it only reconstructs, summarises and
exports.

Chemistry-agnostic, like the rest of ``core``
---------------------------------------------

Nothing here knows what a peptide or a molecule is. Where a grouping is needed,
it takes a *diversity key* -- the same ``individual -> hashable`` callable
:mod:`pepflex.core.diversity` defines -- and it counts distinct groups by
calling :func:`pepflex.core.diversity.count_distinct_keys` rather than
reimplementing it. Where a score is needed, it takes the scores the caller
already has, or a ``state -> float`` callable, exactly as
:class:`pepflex.core.cache.ScoreCache` takes a key function.

Two things about real lineage data, learned by reading the round processor
-------------------------------------------------------------------------

**A parent is usually gone.** Truncation culls most of a generation, so the
parent named by a survivor's history is very often no longer in the pool. An
ancestry walk over a finished run therefore meets a dangling identifier as the
*normal* case, not as corruption. This module never assumes a complete tree: it
stops at the unknown identifier, records a :data:`ISSUE_MISSING_PARENT` issue
naming it, and reports ``Lineage.complete is False``. A function that hangs or
silently truncates on incomplete data is worse than one that says the chain is
broken, so the broken chain is a first-class, queryable result.

**Self-parentage is normal, not malformed.** The non-elitist mutation step
*replaces* a parent with its mutant: it deep-copies the individual, so the
mutant keeps the **same** ``individual_id``, and then writes a history entry
whose ``parent_id`` is that very identifier. So in a peptide run the majority of
``round_mutation`` entries name the individual itself. Following such a link
would loop forever. It is recorded as a :data:`RELATION_SELF` link, reported as
a :data:`ISSUE_SELF_PARENT` issue, and never traversed -- which is also what
makes it visible, because an in-place mutation is genuine provenance (the
operator that produced the current state) even though it is not an edge in the
genealogy.

Genuine corruption -- a cycle between distinct identifiers, an identifier reused
by two different individuals, a history entry that is not a dictionary, a
``round_mutation`` with no ``parent_id`` -- is handled the same way: bounded,
recorded, reported, never raised and never silently dropped.

References:
    Bemis, G. W.; Murcko, M. A. The properties of known drugs. 1. Molecular
    frameworks. *J. Med. Chem.* 1996, 39, 2887-2893. DOI: 10.1021/jm9602928

    Brandes, U.; Eiglsperger, M.; Herman, I.; Himsolt, M.; Marshall, M. S.
    GraphML Progress Report: Structural Layer Proposal. *Graph Drawing 2001*,
    LNCS 2265, 501-512. DOI: 10.1007/3-540-45848-4_59
"""

import json
import logging
import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import (Any, Callable, Dict, Hashable, Iterable, List, Mapping, Optional, Sequence,
                    Set, Tuple)

import pandas as pd

from .diversity import count_distinct_keys, state_key
from .individual import Individual
from .operators import OPERATOR_REGISTRY

logger = logging.getLogger(__name__)

__all__ = [
    "PROVENANCE_FORMAT_VERSION",
    "DEFAULT_MAX_DEPTH",
    "ISSUE_MISSING_PARENT",
    "ISSUE_SELF_PARENT",
    "ISSUE_CYCLE",
    "ISSUE_MALFORMED_ENTRY",
    "ISSUE_DEPTH_LIMIT",
    "ISSUE_ID_REUSE",
    "ISSUE_KINDS",
    "RELATION_MUTATION",
    "RELATION_CROSSOVER",
    "RELATION_SELF",
    "RELATION_REPLENISHMENT",
    "RELATIONS",
    "MATPLOTLIB_INSTALL_HINT",
    "ParentLink",
    "LineageIssue",
    "Lineage",
    "GenerationRecord",
    "index_individuals",
    "parent_links",
    "operator_name",
    "operator_trail",
    "ancestry",
    "descendants",
    "edge_list",
    "to_graphml",
    "to_dot",
    "trajectory",
    "TrajectoryRecorder",
    "operator_attribution",
    "idle_operators",
    "history_footprint",
    "prune_history",
    "run_report",
    "format_run_report",
    "write_provenance",
    "plot_trajectory",
    "plot_operator_attribution",
]

#: Version of the exported provenance artefacts. Bumped when the columns of an
#: exported frame or the attributes of the GraphML change in a way that a
#: downstream reader would notice.
PROVENANCE_FORMAT_VERSION: str = "1.0"

#: Default ceiling on how many generations of ancestors a walk will climb. A
#: 200-generation run has ancestry of depth at most a few hundred, so this is
#: three orders of magnitude of headroom; it exists so that a pathological or
#: adversarial history can never make a walk run unbounded, not to constrain a
#: real run. Exceeding it is reported as :data:`ISSUE_DEPTH_LIMIT`.
DEFAULT_MAX_DEPTH: int = 10_000

#: A parent identifier that no known individual carries. The *common* case in a
#: finished run: truncation culled the parent. The chain is reported broken at
#: that identifier; it is not an error.
ISSUE_MISSING_PARENT: str = "missing_parent"

#: An individual naming itself as its own parent. Normal for the non-elitist
#: mutation step, which keeps the identifier across a mutation. Recorded, never
#: traversed.
ISSUE_SELF_PARENT: str = "self_parent"

#: A cycle between *distinct* identifiers: A's parent is B and B's parent is A.
#: Genuine corruption. The walk stops at the repeat and reports it.
ISSUE_CYCLE: str = "cycle"

#: A history entry or ``source_generation_params`` that could not be read: not a
#: mapping, or a lineage event with no usable parent identifier.
ISSUE_MALFORMED_ENTRY: str = "malformed_entry"

#: The walk hit :data:`DEFAULT_MAX_DEPTH` (or the caller's ``max_depth``) and
#: stopped. The returned lineage is a prefix, and says so.
ISSUE_DEPTH_LIMIT: str = "depth_limit"

#: Two different individuals in the same index carry the same identifier, so a
#: lookup is ambiguous. Reported by :func:`index_individuals`.
ISSUE_ID_REUSE: str = "id_reuse"

#: Every issue kind this module can report.
ISSUE_KINDS: Tuple[str, ...] = (
    ISSUE_MISSING_PARENT, ISSUE_SELF_PARENT, ISSUE_CYCLE,
    ISSUE_MALFORMED_ENTRY, ISSUE_DEPTH_LIMIT, ISSUE_ID_REUSE,
)

#: A child produced from one parent by a mutation operator.
RELATION_MUTATION: str = "mutation"

#: A child produced from two parents by a crossover operator.
RELATION_CROSSOVER: str = "crossover"

#: An in-place transformation: the individual *is* its own named parent,
#: because the non-elitist mutation step keeps the identifier.
RELATION_SELF: str = "self"

#: An individual created from nothing by the replenishment step. It is a
#: founder: it has no parent at all.
RELATION_REPLENISHMENT: str = "replenishment"

#: Every relation kind an edge can carry.
RELATIONS: Tuple[str, ...] = (
    RELATION_MUTATION, RELATION_CROSSOVER, RELATION_SELF, RELATION_REPLENISHMENT,
)

#: What to tell a user who called a plotting function without matplotlib.
MATPLOTLIB_INSTALL_HINT: str = (
    "Plotting a PepFlex run needs matplotlib, which PepFlex does not install by "
    "default: a scientific library should not drag a plotting stack into every "
    "environment that only wants to score molecules. Either install it:\n"
    "    pip install pepflex[plot]\n"
    "or directly:\n"
    "    pip install matplotlib\n"
    "or skip plotting entirely and plot the exported frame yourself -- "
    "trajectory() returns a tidy DataFrame, so "
    "`df.plot(x='generation', y='best_score')` needs nothing from PepFlex."
)

# Keys of ``source_generation_params`` that name a single parent, in the order
# the round processor writes them.
_SINGLE_PARENT_KEYS: Tuple[str, ...] = ("parent_id",)

# Keys of ``source_generation_params`` that name the two parents of a crossover.
_PAIR_PARENT_KEYS: Tuple[str, ...] = ("parent1_id", "parent2_id")

# History entry types that carry lineage, mapped to the relation they imply.
_HISTORY_RELATIONS: Dict[str, str] = {
    "round_mutation": RELATION_MUTATION,
    "mutation": RELATION_MUTATION,
    "crossover": RELATION_CROSSOVER,
    "replenishment_generation": RELATION_REPLENISHMENT,
}


# --------------------------------------------------------------------------
# Value types
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ParentLink:
    """
    One recorded parentage claim, as read from an individual.

    A claim, not a verified edge: ``parent_id`` may name an individual that no
    longer exists. :func:`ancestry` is what decides whether the claim resolves.

    Attributes:
        child_id (str): The individual that carries the claim.
        parent_id (str): The identifier it names as a parent.
        relation (str): One of :data:`RELATIONS`.
        operator (Optional[str]): The operator class name recorded alongside
            (``mutator_applied``), or None when none was recorded.
        source (str): Where the claim was read: ``"source_generation_params"``
            or ``"history"``.
        order (int): Position of the claim in the individual's record, so that
            the chronological order of in-place mutations survives.
    """

    child_id: str
    parent_id: str
    relation: str
    operator: Optional[str] = None
    source: str = "history"
    order: int = 0

    @property
    def is_self(self) -> bool:
        """
        Whether this link points at the child itself.

        Returns:
            bool: True when ``parent_id == child_id``.
        """
        return self.parent_id == self.child_id


@dataclass(frozen=True)
class LineageIssue:
    """
    Something a lineage walk could not do, reported rather than raised.

    Attributes:
        kind (str): One of :data:`ISSUE_KINDS`.
        individual_id (str): The individual the issue was found at.
        parent_id (Optional[str]): The parent identifier involved, if any.
        detail (str): A human-readable sentence naming what happened.
    """

    kind: str
    individual_id: str
    parent_id: Optional[str] = None
    detail: str = ""

    def __str__(self) -> str:
        where = self.individual_id[:8] if self.individual_id else "?"
        target = f" -> {self.parent_id[:8]}" if self.parent_id else ""
        return f"[{self.kind}] {where}{target}: {self.detail}"


@dataclass
class Lineage:
    """
    A reconstructed piece of genealogy: the ancestry of one individual, or the
    forward tree of one founder.

    Genealogy with crossover is a **directed acyclic graph**, not a tree: an
    individual can have two parents, and two siblings can share them. This
    object therefore stores edges, not a nested tree.

    Attributes:
        root_id (str): The individual the walk started from.
        direction (str): ``"ancestors"`` or ``"descendants"``.
        links (List[ParentLink]): Every resolved and unresolved parentage claim
            reached by the walk, children-to-parents, in discovery order.
        nodes (List[str]): Every identifier the walk touched, root included.
        founders (List[str]): Identifiers reached that have no parent claim at
            all -- the start of the chain. Empty when every path ended broken.
        broken_at (List[str]): Identifiers whose parent could not be resolved,
            so the chain stops there. Non-empty is the *normal* outcome over a
            truncated run.
        issues (List[LineageIssue]): Everything the walk could not do.
        depth (int): Length of the longest resolved path from the root.
        max_depth_reached (bool): Whether the depth ceiling cut the walk short.
    """

    root_id: str
    direction: str = "ancestors"
    links: List[ParentLink] = field(default_factory=list)
    nodes: List[str] = field(default_factory=list)
    founders: List[str] = field(default_factory=list)
    broken_at: List[str] = field(default_factory=list)
    issues: List[LineageIssue] = field(default_factory=list)
    depth: int = 0
    max_depth_reached: bool = False

    @property
    def complete(self) -> bool:
        """
        Whether every path was followed to a founder.

        A self-parent link alone does not make a lineage incomplete: it is an
        in-place mutation, not a missing ancestor.

        Returns:
            bool: True when nothing was missing, cyclic or cut short.
        """
        return not self.broken_at and not self.max_depth_reached and not any(
            issue.kind in (ISSUE_MISSING_PARENT, ISSUE_CYCLE, ISSUE_DEPTH_LIMIT)
            for issue in self.issues)

    @property
    def reaches_founder(self) -> bool:
        """
        Whether at least one path ended at an individual with no parent.

        Returns:
            bool: True when ``founders`` is non-empty.
        """
        return bool(self.founders)

    def issues_of(self, kind: str) -> List[LineageIssue]:
        """
        Returns the issues of one kind.

        Args:
            kind (str): One of :data:`ISSUE_KINDS`.

        Returns:
            List[LineageIssue]: The matching issues, in discovery order.
        """
        return [issue for issue in self.issues if issue.kind == kind]

    def operators(self) -> List[str]:
        """
        Returns the operators that appear anywhere in this lineage.

        Returns:
            List[str]: Distinct operator names, sorted.
        """
        return sorted({link.operator for link in self.links if link.operator})

    def to_frame(self) -> pd.DataFrame:
        """
        Returns this lineage's links as a tidy edge list.

        Returns:
            pandas.DataFrame: One row per link, with the columns of
                :func:`edge_list` plus ``resolved``.
        """
        known = set(self.nodes)
        rows = [{
            "child_id": link.child_id,
            "parent_id": link.parent_id,
            "relation": link.relation,
            "operator": link.operator,
            "source": link.source,
            "order": link.order,
            "resolved": bool(link.parent_id in known and not link.is_self),
        } for link in self.links]
        return pd.DataFrame(rows, columns=["child_id", "parent_id", "relation",
                                           "operator", "source", "order", "resolved"])

    def describe(self) -> str:
        """
        Returns a short human-readable account of this lineage.

        It names the broken chains explicitly, because that is what a user needs
        to know before quoting a depth in a paper.

        Returns:
            str: A few lines of plain text.
        """
        lines = [
            f"Lineage of {self.root_id[:8]} ({self.direction}): "
            f"{len(self.nodes)} individual(s), depth {self.depth}"
            + (" (depth ceiling reached)" if self.max_depth_reached else ""),
        ]
        if self.founders:
            lines.append(f"  reaches {len(self.founders)} founder(s): "
                         + ", ".join(f[:8] for f in self.founders))
        else:
            lines.append("  reaches no founder")
        if self.broken_at:
            lines.append(f"  chain BROKEN at {len(self.broken_at)} point(s) "
                         f"(parent culled or unknown): "
                         + ", ".join(b[:8] for b in self.broken_at[:10]))
        counts: Dict[str, int] = {}
        for issue in self.issues:
            counts[issue.kind] = counts.get(issue.kind, 0) + 1
        if counts:
            lines.append("  issues: " + ", ".join(
                f"{kind}={count}" for kind, count in sorted(counts.items())))
        return "\n".join(lines)


@dataclass
class GenerationRecord:
    """
    One row of a run trajectory: what the population looked like at generation n.

    Attributes:
        generation (int): The 1-based generation index.
        round_name (Optional[str]): The round's name, when known.
        population_size (int): How many individuals were in the pool.
        distinct_keys (Optional[int]): Distinct diversity groups, counted with
            :func:`pepflex.core.diversity.count_distinct_keys`. None when no
            key function could be applied.
        n_scored (int): How many individuals had a usable score.
        best_score (Optional[float]): The best score, by ``direction``.
        mean_score (Optional[float]): The arithmetic mean of the scores.
        median_score (Optional[float]): The median.
        std_score (Optional[float]): The population standard deviation.
        min_score (Optional[float]): The smallest score.
        max_score (Optional[float]): The largest score.
        p25_score (Optional[float]): The 25th percentile.
        p75_score (Optional[float]): The 75th percentile.
    """

    generation: int
    round_name: Optional[str] = None
    population_size: int = 0
    distinct_keys: Optional[int] = None
    n_scored: int = 0
    best_score: Optional[float] = None
    mean_score: Optional[float] = None
    median_score: Optional[float] = None
    std_score: Optional[float] = None
    min_score: Optional[float] = None
    max_score: Optional[float] = None
    p25_score: Optional[float] = None
    p75_score: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """
        Returns this record as a plain dictionary.

        Returns:
            Dict[str, Any]: One key per attribute, in column order.
        """
        return {name: getattr(self, name) for name in TRAJECTORY_COLUMNS}


#: The column order of the frame :func:`trajectory` returns.
TRAJECTORY_COLUMNS: Tuple[str, ...] = (
    "generation", "round_name", "population_size", "distinct_keys", "n_scored",
    "best_score", "mean_score", "median_score", "std_score", "min_score",
    "max_score", "p25_score", "p75_score",
)

__all__.append("TRAJECTORY_COLUMNS")

#: The column order of the frame :func:`operator_attribution` returns.
ATTRIBUTION_COLUMNS: Tuple[str, ...] = (
    "operator", "relation", "produced", "survived", "success_rate",
    "final_attribution", "configured", "idle",
)

__all__.append("ATTRIBUTION_COLUMNS")


# --------------------------------------------------------------------------
# Reading the record off an individual
# --------------------------------------------------------------------------

def _as_individuals(source: Any) -> List[Any]:
    """
    Normalises a pool, a manager or a bare iterable into a list of individuals.

    **Nested sources are flattened**, because the natural way to say "every
    individual the run ever held" is a list *of populations* -- the snapshots
    plus the final pool -- and that is exactly how this package's own
    :func:`run_report` and :func:`write_provenance` build their argument. Until
    this flattening existed, such a list yielded nothing: each element is a
    list, a list carries no ``individual_id``, and every element was skipped
    with a counted-but-unread issue. The visible symptom was an
    :func:`operator_attribution` in which ``produced`` silently equalled
    ``survived`` and every ``success_rate`` was 1.0, which looks like a
    plausible result rather than like a bug.

    Flattening is one level deep per nesting and recurses only into things that
    are plainly containers, so a custom individual that happens to be iterable
    is still treated as an individual.

    Args:
        source (Any): A :class:`~pepflex.core.pool.PoolManager`, anything else
            exposing ``get_all_individuals``, a mapping of id to individual, an
            iterable of individuals, or an iterable of any of those.

    Returns:
        List[Any]: The individuals, in the sources' own order.
    """
    if source is None:
        return []
    getter = getattr(source, "get_all_individuals", None)
    if callable(getter):
        return list(getter())
    if isinstance(source, Mapping):
        return list(source.values())
    if isinstance(source, Individual):
        return [source]
    out: List[Any] = []
    for item in list(source):
        if item is None:
            continue
        if (not isinstance(item, Individual)
                and (callable(getattr(item, "get_all_individuals", None))
                     or isinstance(item, (list, tuple, set, frozenset, Mapping)))):
            out.extend(_as_individuals(item))
        else:
            out.append(item)
    return out


def _id_of(individual: Any) -> Optional[str]:
    """
    Reads an individual's identifier, accepting a bare string.

    Args:
        individual (Any): An individual, or an identifier already.

    Returns:
        Optional[str]: The identifier, or None when there is none to read.
    """
    if isinstance(individual, str):
        return individual
    value = getattr(individual, "individual_id", None)
    return str(value) if value else None


def index_individuals(*sources: Any,
                      on_id_reuse: str = "first") -> Tuple[Dict[str, Any], List[LineageIssue]]:
    """
    Builds the identifier lookup a lineage walk needs, from any number of sources.

    A run's individuals are scattered: the final pool holds the survivors, every
    per-generation snapshot holds the rest. Pass them all; the later a source
    appears, the lower its precedence, so the final pool's object wins.

    Identifier reuse -- two *different* individuals under one identifier -- is
    detected here rather than deep inside a walk, where it would surface as a
    phantom cycle. Two entries with the same identifier and the same evolvable
    state are the same individual seen in two generations and are not reuse.

    Args:
        *sources (Any): Pools, managers, mappings or iterables of individuals.
        on_id_reuse (str): ``"first"`` (default) keeps the first occurrence,
            ``"last"`` keeps the last. Either way the clash is reported.

    Returns:
        Tuple[Dict[str, Any], List[LineageIssue]]: The lookup, and one
            :data:`ISSUE_ID_REUSE` issue per clashing identifier.
    """
    lookup: Dict[str, Any] = {}
    issues: List[LineageIssue] = []
    for source in sources:
        for individual in _as_individuals(source):
            identifier = _id_of(individual)
            if not identifier:
                issues.append(LineageIssue(
                    kind=ISSUE_MALFORMED_ENTRY, individual_id="",
                    detail=f"{type(individual).__name__} carries no identifier; skipped."))
                continue
            existing = lookup.get(identifier)
            if existing is None:
                lookup[identifier] = individual
                continue
            if not _same_individual(existing, individual):
                issues.append(LineageIssue(
                    kind=ISSUE_ID_REUSE, individual_id=identifier,
                    detail=("two different individuals share this identifier; "
                            f"keeping the {on_id_reuse} one. A lineage through "
                            "it is ambiguous.")))
                if on_id_reuse == "last":
                    lookup[identifier] = individual
    if issues:
        logger.warning("index_individuals: %d provenance issue(s) while indexing "
                       "%d individual(s).", len(issues), len(lookup))
    return lookup, issues


def _same_individual(left: Any, right: Any) -> bool:
    """
    Whether two records under one identifier are the same individual.

    Args:
        left (Any): The first record.
        right (Any): The second record.

    Returns:
        bool: True when their evolvable states compare equal, or when neither
            exposes a state.
    """
    if left is right:
        return True
    try:
        return left.get_state() == right.get_state()
    except Exception:                                       # pragma: no cover
        return True


def _read_mapping(value: Any) -> Optional[Mapping]:
    """
    Returns ``value`` if it is a mapping, else None.

    Args:
        value (Any): Anything read off an individual.

    Returns:
        Optional[Mapping]: The mapping, or None.
    """
    return value if isinstance(value, Mapping) else None


def parent_links(individual: Any) -> Tuple[List[ParentLink], List[LineageIssue]]:
    """
    Reads every parentage claim an individual carries.

    Two records are consulted, in this order:

    1. ``source_generation_params``, written at construction by the elitist
       mutation step (``parent_id``), the crossover step (``parent1_id`` and
       ``parent2_id``) and replenishment (``reason``). This is the
       **authoritative** creation parentage of an individual with a new
       identifier.
    2. ``history``, which additionally records *in-place* transformations: the
       non-elitist mutation step deep-copies an individual, keeps its
       identifier, and appends a ``round_mutation`` entry whose ``parent_id`` is
       that same identifier. Those are returned as :data:`RELATION_SELF` links,
       because they name the operator that produced the current state even
       though they are not genealogical edges.

    A claim is returned for every reference found, duplicates included, so that
    a caller can count operator applications. Deduplication is
    :func:`ancestry`'s job.

    Args:
        individual (Any): The individual to read.

    Returns:
        Tuple[List[ParentLink], List[LineageIssue]]: The claims in record
            order, and one issue per unreadable entry.
    """
    identifier = _id_of(individual) or ""
    links: List[ParentLink] = []
    issues: List[LineageIssue] = []
    order = 0

    params = _read_mapping(getattr(individual, "source_generation_params", None))
    if params is None and getattr(individual, "source_generation_params", None) is not None:
        issues.append(LineageIssue(
            kind=ISSUE_MALFORMED_ENTRY, individual_id=identifier,
            detail="source_generation_params is not a mapping; ignored."))
        params = None

    if params:
        declared = str(params.get("type") or "")
        operator = params.get("mutator_applied") or params.get("operator")
        operator = str(operator) if operator else None

        pair = [params.get(key) for key in _PAIR_PARENT_KEYS]
        if any(pair):
            for raw in pair:
                if not raw:
                    issues.append(LineageIssue(
                        kind=ISSUE_MALFORMED_ENTRY, individual_id=identifier,
                        detail=("source_generation_params declares a crossover but "
                                "names only one parent.")))
                    continue
                links.append(ParentLink(
                    child_id=identifier, parent_id=str(raw),
                    relation=RELATION_CROSSOVER, operator=operator,
                    source="source_generation_params", order=order))
                order += 1
        else:
            for key in _SINGLE_PARENT_KEYS:
                raw = params.get(key)
                if raw:
                    links.append(ParentLink(
                        child_id=identifier, parent_id=str(raw),
                        relation=(RELATION_SELF if str(raw) == identifier
                                  else RELATION_MUTATION),
                        operator=operator, source="source_generation_params",
                        order=order))
                    order += 1
            if not links and declared in (RELATION_MUTATION, RELATION_CROSSOVER):
                issues.append(LineageIssue(
                    kind=ISSUE_MALFORMED_ENTRY, individual_id=identifier,
                    detail=(f"source_generation_params declares type={declared!r} "
                            "but names no parent.")))

    history = getattr(individual, "history", None)
    if history is not None and not isinstance(history, (list, tuple)):
        issues.append(LineageIssue(
            kind=ISSUE_MALFORMED_ENTRY, individual_id=identifier,
            detail=f"history is a {type(history).__name__}, not a list; ignored."))
        history = None

    for position, entry in enumerate(history or []):
        mapping = _read_mapping(entry)
        if mapping is None:
            issues.append(LineageIssue(
                kind=ISSUE_MALFORMED_ENTRY, individual_id=identifier,
                detail=f"history entry {position} is not a mapping; ignored."))
            continue
        event = str(mapping.get("type") or "")
        relation = _HISTORY_RELATIONS.get(event)
        if relation is None:
            continue
        details = _read_mapping(mapping.get("details")) or {}
        operator = details.get("mutator_applied") or details.get("operator")
        operator = str(operator) if operator else None

        if relation == RELATION_REPLENISHMENT:
            continue

        parents: List[str] = []
        raw_parents = details.get("parents")
        if isinstance(raw_parents, (list, tuple)):
            parents = [str(p) for p in raw_parents if p]
            if relation == RELATION_CROSSOVER and len(parents) < 2:
                issues.append(LineageIssue(
                    kind=ISSUE_MALFORMED_ENTRY, individual_id=identifier,
                    detail=(f"history entry {position} is a crossover naming "
                            f"{len(parents)} parent(s), not 2.")))
        elif details.get("parent_id"):
            parents = [str(details["parent_id"])]
        else:
            issues.append(LineageIssue(
                kind=ISSUE_MALFORMED_ENTRY, individual_id=identifier,
                detail=(f"history entry {position} is a {event!r} event with no "
                        "parent_id or parents field.")))

        for raw in parents:
            links.append(ParentLink(
                child_id=identifier, parent_id=raw,
                relation=(RELATION_SELF if raw == identifier else relation),
                operator=operator, source="history", order=order))
            order += 1

    return links, issues


def operator_name(individual: Any) -> Optional[str]:
    """
    Returns the operator that most recently produced this individual's state.

    This is what "which operator produced the survivors" means per individual:
    the last recorded transformation, whether it created the individual or
    changed it in place.

    Args:
        individual (Any): The individual to read.

    Returns:
        Optional[str]: The operator class name, or None when none was recorded
            (a founder, or a replenished individual).
    """
    trail = operator_trail(individual)
    return trail[-1] if trail else None


def operator_trail(individual: Any) -> List[str]:
    """
    Returns every operator that ever touched this individual, in record order.

    A peptide mutated in place over twenty rounds carries twenty entries; this
    returns the operator of each, so an attribution can count applications
    rather than only the last one.

    Args:
        individual (Any): The individual to read.

    Returns:
        List[str]: Operator class names, chronologically, duplicates kept.
    """
    links, _ = parent_links(individual)
    seen_from_params = {link.operator for link in links
                        if link.source == "source_generation_params" and link.operator}
    trail: List[str] = []
    for link in links:
        if link.operator is None:
            continue
        # A crossover writes both parents; one application, not two.
        if link.relation == RELATION_CROSSOVER and trail and trail[-1] == link.operator:
            continue
        if (link.source == "history" and link.order and link.operator in seen_from_params
                and not trail):
            continue
        trail.append(link.operator)
    return trail


# --------------------------------------------------------------------------
# Lineage reconstruction
# --------------------------------------------------------------------------

def ancestry(individual: Any, lookup: Optional[Mapping[str, Any]] = None, *,
             max_depth: int = DEFAULT_MAX_DEPTH) -> Lineage:
    """
    Reconstructs the ancestry of one individual, back to its founders.

    Breadth-first, bounded three ways so that it can neither hang nor silently
    truncate: a visited set (so a repeated identifier is reported once and not
    re-expanded), a per-path ancestor set (so a cycle between distinct
    identifiers is detected and reported), and ``max_depth``.

    What happens at each kind of break, and why:

    * **Parent not in ``lookup``** -- the common case, because truncation culled
      it. The identifier is recorded in ``broken_at`` and as a
      :data:`ISSUE_MISSING_PARENT` issue, and ``Lineage.complete`` is False. The
      walk continues down every *other* path: one culled parent must not hide
      the rest of the genealogy.
    * **Self-parent** -- normal for in-place mutation. Recorded as a
      :data:`ISSUE_SELF_PARENT` issue and not traversed. It does not make the
      lineage incomplete.
    * **Cycle** -- recorded as :data:`ISSUE_CYCLE` and not traversed.
    * **Depth ceiling** -- recorded as :data:`ISSUE_DEPTH_LIMIT`, and
      ``max_depth_reached`` is set, so the caller knows the result is a prefix.

    Args:
        individual (Any): The individual, or its identifier when ``lookup``
            contains it.
        lookup (Optional[Mapping[str, Any]]): Identifier to individual, as
            :func:`index_individuals` builds it. Without it only the given
            individual is known, so the walk reports the chain broken at its
            first parent -- which is correct, not a failure.
        max_depth (int): The ceiling on generations climbed. Must be positive.

    Returns:
        Lineage: The reconstruction, with every break reported.

    Raises:
        ValueError: If ``individual`` has no readable identifier, or
            ``max_depth`` is not positive.
    """
    if max_depth <= 0:
        raise ValueError(f"max_depth must be positive, got {max_depth}.")

    table: Dict[str, Any] = dict(lookup or {})
    root_id = _id_of(individual)
    if not root_id:
        raise ValueError("ancestry() needs an individual carrying an identifier.")
    if not isinstance(individual, str):
        table.setdefault(root_id, individual)

    lineage = Lineage(root_id=root_id, direction="ancestors", nodes=[root_id])
    if root_id not in table:
        lineage.broken_at.append(root_id)
        lineage.issues.append(LineageIssue(
            kind=ISSUE_MISSING_PARENT, individual_id=root_id,
            detail="the individual itself is not in the lookup; nothing to walk."))
        return lineage

    seen: Set[str] = {root_id}
    broken: Set[str] = set()
    founders: Set[str] = set()
    # (identifier, depth, frozenset of ancestors on this path)
    queue: List[Tuple[str, int, frozenset]] = [(root_id, 0, frozenset({root_id}))]
    expanded: Set[str] = set()

    while queue:
        current_id, depth, path = queue.pop(0)
        lineage.depth = max(lineage.depth, depth)

        if depth >= max_depth:
            lineage.max_depth_reached = True
            lineage.issues.append(LineageIssue(
                kind=ISSUE_DEPTH_LIMIT, individual_id=current_id,
                detail=f"stopped at depth {depth}; the result is a prefix."))
            continue

        if current_id in expanded:
            continue
        expanded.add(current_id)

        current = table.get(current_id)
        if current is None:                                 # pragma: no cover
            continue

        links, issues = parent_links(current)
        lineage.issues.extend(issues)

        real_parents = 0
        for link in links:
            lineage.links.append(link)

            if link.is_self:
                lineage.issues.append(LineageIssue(
                    kind=ISSUE_SELF_PARENT, individual_id=current_id,
                    parent_id=link.parent_id,
                    detail=("names itself as parent: an in-place mutation by "
                            f"{link.operator or 'an unnamed operator'}, not an "
                            "ancestor. Not traversed.")))
                continue

            real_parents += 1

            if link.parent_id in path:
                lineage.issues.append(LineageIssue(
                    kind=ISSUE_CYCLE, individual_id=current_id,
                    parent_id=link.parent_id,
                    detail=("this parent is already an ancestor on this path; "
                            "the recorded lineage contains a cycle. Not traversed.")))
                continue

            if link.parent_id not in table:
                if link.parent_id not in broken:
                    broken.add(link.parent_id)
                    lineage.broken_at.append(link.parent_id)
                    lineage.issues.append(LineageIssue(
                        kind=ISSUE_MISSING_PARENT, individual_id=current_id,
                        parent_id=link.parent_id,
                        detail=("parent is not among the known individuals -- "
                                "most likely culled by truncation. The chain "
                                "stops here.")))
                continue

            if link.parent_id not in seen:
                seen.add(link.parent_id)
                lineage.nodes.append(link.parent_id)
            queue.append((link.parent_id, depth + 1, path | {link.parent_id}))

        if real_parents == 0:
            founders.add(current_id)

    lineage.founders = [node for node in lineage.nodes if node in founders]
    return lineage


def descendants(founder: Any, lookup: Optional[Mapping[str, Any]] = None, *,
                max_depth: int = DEFAULT_MAX_DEPTH) -> Lineage:
    """
    Reconstructs the forward tree of one founder: everything descended from it.

    Built by inverting the parentage claims of every individual in ``lookup``
    once, then walking forward. The same three bounds as :func:`ancestry`
    apply, and self-links are again recorded but not traversed.

    A founder's forward tree over a truncated run is *sparse by construction*:
    the intermediate generations were culled, so most descendants are
    unreachable from it even though they exist. The walk reports what it can
    reach; it does not claim the founder had no other descendants.

    Args:
        founder (Any): The founder, or its identifier.
        lookup (Optional[Mapping[str, Any]]): Identifier to individual.
        max_depth (int): The ceiling on generations descended.

    Returns:
        Lineage: The reconstruction, with ``direction="descendants"``. Its
            ``links`` still read child-to-parent, so an edge list built from an
            ancestry and from a descent are directly comparable.

    Raises:
        ValueError: If ``founder`` has no readable identifier, or ``max_depth``
            is not positive.
    """
    if max_depth <= 0:
        raise ValueError(f"max_depth must be positive, got {max_depth}.")

    table: Dict[str, Any] = dict(lookup or {})
    root_id = _id_of(founder)
    if not root_id:
        raise ValueError("descendants() needs an individual carrying an identifier.")
    if not isinstance(founder, str):
        table.setdefault(root_id, founder)

    children: Dict[str, List[ParentLink]] = {}
    all_issues: List[LineageIssue] = []
    for identifier, individual in table.items():
        links, issues = parent_links(individual)
        all_issues.extend(issues)
        for link in links:
            children.setdefault(link.parent_id, []).append(link)

    lineage = Lineage(root_id=root_id, direction="descendants", nodes=[root_id])
    seen: Set[str] = {root_id}
    queue: List[Tuple[str, int, frozenset]] = [(root_id, 0, frozenset({root_id}))]
    expanded: Set[str] = set()

    while queue:
        current_id, depth, path = queue.pop(0)
        lineage.depth = max(lineage.depth, depth)

        if depth >= max_depth:
            lineage.max_depth_reached = True
            lineage.issues.append(LineageIssue(
                kind=ISSUE_DEPTH_LIMIT, individual_id=current_id,
                detail=f"stopped at depth {depth}; the result is a prefix."))
            continue
        if current_id in expanded:
            continue
        expanded.add(current_id)

        for link in children.get(current_id, []):
            lineage.links.append(link)
            if link.is_self:
                lineage.issues.append(LineageIssue(
                    kind=ISSUE_SELF_PARENT, individual_id=link.child_id,
                    parent_id=link.parent_id,
                    detail=("names itself as parent: an in-place mutation, not a "
                            "child. Not traversed.")))
                continue
            if link.child_id in path:
                lineage.issues.append(LineageIssue(
                    kind=ISSUE_CYCLE, individual_id=link.child_id,
                    parent_id=current_id,
                    detail=("this child is already an ancestor on this path; the "
                            "recorded lineage contains a cycle. Not traversed.")))
                continue
            if link.child_id not in table:
                if link.child_id not in lineage.broken_at:
                    lineage.broken_at.append(link.child_id)
                    lineage.issues.append(LineageIssue(
                        kind=ISSUE_MISSING_PARENT, individual_id=current_id,
                        parent_id=link.child_id,
                        detail=("a recorded child is not among the known "
                                "individuals. The chain stops here.")))
                continue
            if link.child_id not in seen:
                seen.add(link.child_id)
                lineage.nodes.append(link.child_id)
            queue.append((link.child_id, depth + 1, path | {link.child_id}))

    root = table.get(root_id)
    lineage.founders = ([root_id] if root is not None and not parent_links(root)[0]
                       else [])
    lineage.issues.extend(all_issues)
    return lineage


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------

def edge_list(*sources: Any, include_self: bool = True) -> pd.DataFrame:
    """
    Builds the tidy edge list of every parentage claim in a run.

    This is the universally useful export: one row per claim, no graph library
    needed, and every downstream question -- a join against scores, a count per
    operator, a depth histogram -- is a groupby away.

    Args:
        *sources (Any): Pools, managers, mappings or iterables of individuals.
            Pass the final pool *and* every snapshot to get the whole run.
        include_self (bool): Whether to keep the in-place ``self`` links the
            non-elitist mutation step writes. True (default) keeps them, so the
            operator that produced a surviving state is visible; False restricts
            the frame to genealogical edges.

    Returns:
        pandas.DataFrame: Columns ``child_id``, ``parent_id``, ``relation``,
            ``operator``, ``source``, ``order``, ``parent_known``. Empty with
            those columns when nothing was passed.
    """
    lookup, _ = index_individuals(*sources)
    columns = ["child_id", "parent_id", "relation", "operator", "source",
               "order", "parent_known"]
    rows: List[Dict[str, Any]] = []
    for individual in lookup.values():
        links, _ = parent_links(individual)
        for link in links:
            if link.is_self and not include_self:
                continue
            rows.append({
                "child_id": link.child_id,
                "parent_id": link.parent_id,
                "relation": link.relation,
                "operator": link.operator,
                "source": link.source,
                "order": link.order,
                "parent_known": bool(link.parent_id in lookup),
            })
    frame = pd.DataFrame(rows, columns=columns)
    if not frame.empty:
        # A crossover child records its parents twice -- once in
        # source_generation_params, once in its history entry -- and an
        # elitist-mutation child does the same. One genealogical edge, so the
        # duplicate is collapsed, keeping the first occurrence, which is the
        # authoritative source_generation_params row. The operator is part of
        # the key so that an individual mutated in place by two different
        # operators keeps both of its self-links.
        frame = frame.drop_duplicates(
            subset=["child_id", "parent_id", "relation", "operator"], keep="first"
        ).sort_values(["child_id", "order"]).reset_index(drop=True)
    return frame


def to_graphml(edges: Any, path: Optional[str] = None, *,
               node_attributes: Optional[Mapping[str, Mapping[str, Any]]] = None) -> str:
    """
    Serialises a lineage as GraphML.

    **Why GraphML and not Newick or DOT.** A genealogy with crossover is a
    *directed acyclic graph*, not a tree: a child has two parents, and two
    children share them. Newick cannot express that at all -- it is a tree
    grammar, and writing a crossover into it means either duplicating a subtree
    (inflating any count taken from the file) or dropping a parent (losing
    exactly the information a crossover study is about). So Newick is not merely
    inconvenient here, it is wrong, and this module does not offer it.

    That leaves DOT and GraphML, and GraphML wins on three counts: it carries
    **typed, declared** attributes, so ``relation`` and ``operator`` survive the
    round trip as data rather than as rendering hints; it is read by networkx,
    igraph, Gephi, Cytoscape and yEd, which is the toolchain a reader of the
    paper actually has; and it is XML, so it is written here with
    :mod:`xml.etree.ElementTree` from the **standard library** -- no new
    dependency on the core path, which is the constraint this project works
    under everywhere else. :func:`to_dot` is shipped alongside for the common
    case of piping one winner's ancestry straight into Graphviz, which needs no
    attribute typing at all.

    Args:
        edges (Any): A :class:`Lineage`, a frame from :func:`edge_list`, or any
            source of individuals, which is turned into an edge list first.
        path (Optional[str]): Where to write. None returns the document without
            writing anything.
        node_attributes (Optional[Mapping[str, Mapping[str, Any]]]): Extra
            per-node data, keyed by identifier, such as a score or a scaffold.
            Every value is written as a string.

    Returns:
        str: The GraphML document.
    """
    frame = _as_edge_frame(edges)
    extra_keys = sorted({str(key) for values in (node_attributes or {}).values()
                         for key in values})

    root = ET.Element("graphml", {
        "xmlns": "http://graphml.graphdrawing.org/xmlns",
        "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
        "xsi:schemaLocation": ("http://graphml.graphdrawing.org/xmlns "
                               "http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd"),
    })
    ET.SubElement(root, "key", {"id": "pepflex", "for": "graph",
                                "attr.name": "pepflex_provenance_version",
                                "attr.type": "string"})
    for name in ("relation", "operator", "source"):
        ET.SubElement(root, "key", {"id": f"e_{name}", "for": "edge",
                                    "attr.name": name, "attr.type": "string"})
    ET.SubElement(root, "key", {"id": "e_parent_known", "for": "edge",
                                "attr.name": "parent_known", "attr.type": "boolean"})
    ET.SubElement(root, "key", {"id": "n_known", "for": "node",
                                "attr.name": "known", "attr.type": "boolean"})
    for name in extra_keys:
        ET.SubElement(root, "key", {"id": f"n_{name}", "for": "node",
                                    "attr.name": name, "attr.type": "string"})

    graph = ET.SubElement(root, "graph", {"id": "lineage", "edgedefault": "directed"})
    version = ET.SubElement(graph, "data", {"key": "pepflex"})
    version.text = PROVENANCE_FORMAT_VERSION

    known: Set[str] = set()
    nodes: List[str] = []
    for _, row in frame.iterrows():
        for identifier, is_known in ((str(row["child_id"]), True),
                                     (str(row["parent_id"]), bool(row["parent_known"]))):
            if identifier not in nodes:
                nodes.append(identifier)
            if is_known:
                known.add(identifier)
    for identifier in (node_attributes or {}):
        if identifier not in nodes:
            nodes.append(identifier)
            known.add(identifier)

    for identifier in nodes:
        node = ET.SubElement(graph, "node", {"id": identifier})
        flag = ET.SubElement(node, "data", {"key": "n_known"})
        flag.text = "true" if identifier in known else "false"
        for name, value in sorted((node_attributes or {}).get(identifier, {}).items()):
            element = ET.SubElement(node, "data", {"key": f"n_{name}"})
            element.text = "" if value is None else str(value)

    for index, row in frame.reset_index(drop=True).iterrows():
        edge = ET.SubElement(graph, "edge", {
            "id": f"e{index}",
            "source": str(row["parent_id"]),
            "target": str(row["child_id"]),
        })
        for name in ("relation", "operator", "source"):
            element = ET.SubElement(edge, "data", {"key": f"e_{name}"})
            value = row.get(name)
            element.text = "" if value is None or pd.isna(value) else str(value)
        element = ET.SubElement(edge, "data", {"key": "e_parent_known"})
        element.text = "true" if bool(row["parent_known"]) else "false"

    document = ('<?xml version="1.0" encoding="UTF-8"?>\n'
                + ET.tostring(root, encoding="unicode"))
    if path:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(document)
        logger.info("Lineage written as GraphML to %s (%d node(s), %d edge(s)).",
                    path, len(nodes), len(frame))
    return document


def to_dot(edges: Any, path: Optional[str] = None, *,
           name: str = "lineage") -> str:
    """
    Serialises a lineage as Graphviz DOT.

    Offered alongside :func:`to_graphml` because piping one winner's ancestry
    into ``dot -Tpdf`` is the fastest way to *look* at it, and because the
    format is a dozen lines of string formatting with no dependency. Missing
    parents are drawn dashed, so a chain broken by truncation is visible in the
    picture rather than only in the data. For anything to be *computed* from,
    prefer GraphML: DOT has no attribute typing and no standard-library parser.

    Args:
        edges (Any): A :class:`Lineage`, an edge-list frame, or a source of
            individuals.
        path (Optional[str]): Where to write. None returns the document only.
        name (str): The graph's name in the document.

    Returns:
        str: The DOT document.
    """
    frame = _as_edge_frame(edges)
    lines = [f"digraph {name} {{", "  rankdir=BT;",
             '  node [shape=box, fontname="Helvetica"];']
    unknown: Set[str] = set()
    for _, row in frame.iterrows():
        if not bool(row["parent_known"]):
            unknown.add(str(row["parent_id"]))
    for identifier in sorted(unknown):
        lines.append(f'  "{identifier}" [style=dashed, label="{identifier[:8]} (culled)"];')
    for _, row in frame.iterrows():
        operator = row.get("operator")
        label = str(row["relation"])
        if operator is not None and not pd.isna(operator):
            label = f"{label}\\n{operator}"
        style = "" if bool(row["parent_known"]) else ", style=dashed"
        lines.append(f'  "{row["parent_id"]}" -> "{row["child_id"]}" '
                     f'[label="{label}"{style}];')
    lines.append("}")
    document = "\n".join(lines) + "\n"
    if path:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(document)
        logger.info("Lineage written as DOT to %s.", path)
    return document


def _as_edge_frame(edges: Any) -> pd.DataFrame:
    """
    Coerces anything an exporter accepts into an edge-list frame.

    Args:
        edges (Any): A :class:`Lineage`, a DataFrame, or a source of
            individuals.

    Returns:
        pandas.DataFrame: A frame carrying at least the columns the exporters
            read.
    """
    if isinstance(edges, Lineage):
        frame = edges.to_frame().rename(columns={"resolved": "parent_known"})
        return frame
    if isinstance(edges, pd.DataFrame):
        frame = edges.copy()
        if "parent_known" not in frame.columns:
            frame["parent_known"] = frame.get("resolved", True)
        for column in ("child_id", "parent_id", "relation", "operator", "source"):
            if column not in frame.columns:
                frame[column] = None
        return frame
    return edge_list(edges)


# --------------------------------------------------------------------------
# Run trajectory
# --------------------------------------------------------------------------

def _normalise_generation(item: Any, index: int) -> Tuple[Optional[str], List[Any],
                                                          Optional[Sequence[float]]]:
    """
    Reads one generation snapshot in any of the shapes :func:`trajectory` takes.

    Args:
        item (Any): A pool, a list of individuals, an ``(individuals, scores)``
            pair, or a mapping with ``individuals`` / ``scores`` /
            ``round_name``.
        index (int): The 1-based generation index, used only in messages.

    Returns:
        Tuple[Optional[str], List[Any], Optional[Sequence[float]]]: The round
            name, the individuals and the aligned scores, if any.
    """
    if isinstance(item, Mapping) and "individuals" in item:
        return (item.get("round_name"), _as_individuals(item["individuals"]),
                item.get("scores"))
    if isinstance(item, tuple) and len(item) == 2 and not isinstance(item[0], Individual):
        individuals = _as_individuals(item[0])
        scores = item[1]
        if scores is not None and not isinstance(scores, (str, bytes)):
            return None, individuals, list(scores)
        return None, individuals, None
    return None, _as_individuals(item), None


def _score_stats(scores: Sequence[float], direction: str) -> Dict[str, Optional[float]]:
    """
    Computes the per-generation score statistics of a trajectory row.

    Args:
        scores (Sequence[float]): The finite scores of one generation.
        direction (str): ``"maximize"`` or ``"minimize"``; decides which end of
            the distribution ``best_score`` reads.

    Returns:
        Dict[str, Optional[float]]: The statistic columns, all None when there
            are no scores.
    """
    empty = {name: None for name in (
        "best_score", "mean_score", "median_score", "std_score", "min_score",
        "max_score", "p25_score", "p75_score")}
    if not len(scores):
        return empty
    series = pd.Series([float(value) for value in scores], dtype="float64").dropna()
    if series.empty:
        return empty
    return {
        "best_score": float(series.min() if direction == "minimize" else series.max()),
        "mean_score": float(series.mean()),
        "median_score": float(series.median()),
        "std_score": float(series.std(ddof=0)),
        "min_score": float(series.min()),
        "max_score": float(series.max()),
        "p25_score": float(series.quantile(0.25)),
        "p75_score": float(series.quantile(0.75)),
    }


def trajectory(generations: Iterable[Any], *,
               key_function: Optional[Callable[[Any], Hashable]] = None,
               score_function: Optional[Callable[[Any], Optional[float]]] = None,
               direction: str = "maximize",
               round_names: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """
    Builds the per-generation series behind the figure a paper prints.

    One row per generation: population size, distinct diversity groups, and the
    best, mean, median, spread and quartiles of the score. That is the
    trajectory -- the score curve says whether the search worked, the
    distinct-key curve says whether it was still exploring while it worked, and
    the pair together is the figure, because a rising best score over a
    collapsing population is a known failure mode that neither curve shows
    alone.

    Scores are **not** stored on an individual by PepFlex: a ranker returns them
    alongside the population and the round processor keeps only the last set.
    So they must be supplied, in one of two ways: give each generation as an
    ``(individuals, scores)`` pair, or pass ``score_function``, a
    ``state -> float`` callable, which is applied to ``get_state()``. With
    neither, the population and diversity series are still produced and the
    score columns are None, which is the honest answer rather than a zero.

    Args:
        generations (Iterable[Any]): The per-generation snapshots, oldest
            first. Each may be a :class:`~pepflex.core.pool.PoolManager`, a list
            of individuals, an ``(individuals, scores)`` pair, or a mapping with
            ``individuals``, ``scores`` and ``round_name`` keys.
        key_function (Optional[Callable[[Any], Hashable]]): The diversity key
            counted per generation. Defaults to
            :func:`pepflex.core.diversity.state_key`, so out of the box the
            count is of distinct states; pass a scaffold key for the chemically
            meaningful count. Counting is delegated to
            :func:`pepflex.core.diversity.count_distinct_keys`.
        score_function (Optional[Callable[[Any], Optional[float]]]): Applied to
            each individual's ``get_state()`` when that generation carries no
            scores. An exception or a None is treated as "not scored" and
            counted in ``n_scored``, never as a zero.
        direction (str): ``"maximize"`` (default) or ``"minimize"``; decides
            which end of the distribution ``best_score`` reads. It must match
            the run's ranker, or the best-score curve will be upside down.
        round_names (Optional[Sequence[str]]): Names for the generations, used
            when a snapshot does not carry its own.

    Returns:
        pandas.DataFrame: One row per generation, with the columns of
            :data:`TRAJECTORY_COLUMNS`.

    Raises:
        ValueError: If ``direction`` is neither ``"maximize"`` nor
            ``"minimize"``.
    """
    if direction not in ("maximize", "minimize"):
        raise ValueError(
            f"direction must be 'maximize' or 'minimize', got {direction!r}.")

    key = key_function or state_key
    records: List[GenerationRecord] = []

    for index, item in enumerate(generations, start=1):
        name, individuals, scores = _normalise_generation(item, index)
        if name is None and round_names is not None and index <= len(round_names):
            name = round_names[index - 1]

        if scores is not None and len(scores) != len(individuals):
            logger.warning(
                "trajectory: generation %d carries %d score(s) for %d "
                "individual(s); the scores do not line up with the population, "
                "so they are used for the distribution but cannot be joined to "
                "individuals.", index, len(scores), len(individuals))

        usable: List[float] = []
        if scores is not None:
            for value in scores:
                try:
                    usable.append(float(value))
                except (TypeError, ValueError):
                    continue
        elif score_function is not None:
            for individual in individuals:
                try:
                    value = score_function(individual.get_state())
                except Exception as exc:
                    logger.debug("trajectory: score_function failed on %s: %s",
                                 _id_of(individual), exc)
                    continue
                if value is None:
                    continue
                try:
                    usable.append(float(value))
                except (TypeError, ValueError):
                    continue

        try:
            distinct = count_distinct_keys(individuals, key)
        except Exception as exc:
            logger.warning("trajectory: diversity key failed on generation %d "
                           "(%s); distinct_keys left unknown.", index, exc)
            distinct = None

        stats = _score_stats(usable, direction)
        records.append(GenerationRecord(
            generation=index, round_name=name,
            population_size=len(individuals), distinct_keys=distinct,
            n_scored=len(usable), **stats))

    frame = pd.DataFrame([record.to_dict() for record in records],
                         columns=list(TRAJECTORY_COLUMNS))
    return frame


class TrajectoryRecorder:
    """
    Collects a trajectory while a run is still going, one round at a time.

    This is the integration point with :func:`pepflex.config.execute_run`, which
    already calls an ``on_round`` callback after every round with a
    ``RoundResult`` carrying ``index``, ``pool_size``, ``best_score`` and
    ``logs``. An instance of this class *is* such a callback, so a configured
    run records its trajectory with no change whatsoever to ``config.py``::

        recorder = TrajectoryRecorder(plan=plan)
        pool, logs, results = execute_run(plan, on_round=recorder)
        recorder.to_frame().to_csv("trajectory.csv", index=False)

    Passed a ``plan``, it recomputes the full distribution from the plan's own
    scorer, so mean and quartiles are available and not only the best score the
    ``RoundResult`` carries. Without one it records what the result carries,
    which still gives the best-score and population-size series.

    Chained with another callback through ``also``, so a user who was already
    passing a progress printer keeps it.

    Attributes:
        records (List[GenerationRecord]): One per round observed, in order.
        snapshots (List[List[Any]]): The individuals seen per round, when
            ``keep_snapshots`` is set. Off by default: keeping 200 generations
            of 500 individuals alive is exactly the memory problem this module
            warns about elsewhere.
    """

    def __init__(self, plan: Any = None, *,
                 key_function: Optional[Callable[[Any], Hashable]] = None,
                 score_function: Optional[Callable[[Any], Optional[float]]] = None,
                 direction: Optional[str] = None,
                 keep_snapshots: bool = False,
                 also: Optional[Callable[[Any], None]] = None):
        """
        Initializes a recorder.

        Args:
            plan (Any): A :class:`pepflex.config.RunPlan`, or anything exposing
                ``pool``. Its configured scoring direction is read when
                ``direction`` is not given. Optional: a hand-written round loop
                has no plan and passes ``score_function`` instead.
            key_function (Optional[Callable[[Any], Hashable]]): The diversity
                key. Defaults to :func:`pepflex.core.diversity.state_key`.
            score_function (Optional[Callable[[Any], Optional[float]]]): A
                ``state -> float`` callable used to score each round's pool.
                Takes precedence over the plan's own scorer.
            direction (Optional[str]): ``"maximize"`` or ``"minimize"``. Read
                from the plan when None, defaulting to ``"maximize"``.
            keep_snapshots (bool): Keep a reference to each round's individuals,
                so that an operator attribution over the whole run is possible
                afterwards. Costs the memory of the whole run.
            also (Optional[Callable[[Any], None]]): Another ``on_round``
                callback to call after recording, such as the CLI's printer.
        """
        self.plan = plan
        self.key_function = key_function or state_key
        self.score_function = score_function
        self.keep_snapshots = bool(keep_snapshots)
        self.also = also
        self.records: List[GenerationRecord] = []
        self.snapshots: List[List[Any]] = []
        self._warned_stale = False
        self.direction = direction or self._direction_from_plan(plan)

    @staticmethod
    def _direction_from_plan(plan: Any) -> str:
        """
        Reads the scoring direction off a run plan.

        Args:
            plan (Any): A run plan, or None.

        Returns:
            str: ``"minimize"`` only when the plan's ranker declares it, else
                ``"maximize"``.
        """
        try:
            ranker = plan.config.evaluation.ranker
            if ranker.kind == "top_n" and ranker.direction == "minimize":
                return "minimize"
        except AttributeError:
            pass
        return "maximize"

    def _scores(self, individuals: Sequence[Any]) -> Optional[List[float]]:
        """
        Scores a population with whichever scorer this recorder was given.

        Args:
            individuals (Sequence[Any]): The population.

        Returns:
            Optional[List[float]]: The scores, or None when no scorer is
                available.
        """
        scorer = self.score_function
        if scorer is None and self.plan is not None:
            scoring = getattr(getattr(self.plan, "config", None), "evaluation", None)
            entries = getattr(scoring, "scoring", None) if scoring else None
            if entries:
                from ..config import SCORER_REGISTRY
                try:
                    scorer = SCORER_REGISTRY[entries[0].function]
                except KeyError:                            # pragma: no cover
                    scorer = None
        if scorer is None:
            return None
        values: List[float] = []
        for individual in individuals:
            try:
                value = scorer(individual.get_state())
            except Exception:
                continue
            if value is None:
                continue
            try:
                values.append(float(value))
            except (TypeError, ValueError):
                continue
        return values

    def observe(self, individuals: Any, *, generation: Optional[int] = None,
                round_name: Optional[str] = None,
                scores: Optional[Sequence[float]] = None,
                best_score: Optional[float] = None,
                population_size: Optional[int] = None) -> GenerationRecord:
        """
        Records one generation.

        Args:
            individuals (Any): The pool or population after the round. May be
                empty when only ``population_size`` is known.
            generation (Optional[int]): The generation index. Defaults to one
                past the last recorded.
            round_name (Optional[str]): The round's name.
            scores (Optional[Sequence[float]]): Scores aligned with the
                population, if the caller already has them.
            best_score (Optional[float]): A best score to fall back on when no
                scorer is available, as a ``RoundResult`` carries.
            population_size (Optional[int]): The population size to record when
                the population itself is not available. Without it the size is
                read from ``individuals``.

        Returns:
            GenerationRecord: The record appended.
        """
        population = _as_individuals(individuals)
        if self.keep_snapshots and population:
            # An empty population here means it was not available, not that the
            # pool was empty; keeping a row of empty lists would quietly turn an
            # unavailable snapshot into a claim that the run died out.
            self.snapshots.append(list(population))

        usable = list(scores) if scores is not None else self._scores(population)
        stats = _score_stats(usable or [], self.direction)
        if stats["best_score"] is None and best_score is not None:
            stats["best_score"] = float(best_score)

        if population:
            try:
                distinct = count_distinct_keys(population, self.key_function)
            except Exception as exc:                        # pragma: no cover
                logger.warning("TrajectoryRecorder: diversity key failed (%s).", exc)
                distinct = None
        else:
            distinct = None

        record = GenerationRecord(
            generation=generation if generation is not None else len(self.records) + 1,
            round_name=round_name,
            population_size=(population_size if population_size is not None
                             else len(population)),
            distinct_keys=distinct, n_scored=len(usable or []), **stats)
        self.records.append(record)
        return record

    def __call__(self, result: Any) -> None:
        """
        Records a round, as an ``on_round`` callback of ``execute_run``.

        **The population is not handed to an ``on_round`` callback.** A
        ``RoundResult`` carries ``index``, ``pool_size``, ``best_score`` and the
        log frame, but not the individuals, and
        :func:`pepflex.config.execute_run` assigns ``plan.pool`` only *after*
        its loop finishes -- so during the run the plan still holds the
        **starting** pool. Reading it anyway would silently record generation 1
        over and over.

        So this callback checks: the plan's pool is used only when its size
        matches the ``pool_size`` the result reports. When it does not, the
        population is treated as unavailable and the record keeps the size and
        the best score the result carries, leaving the distribution and the
        distinct-key count empty and logging why, once. That degradation is the
        honest answer; the fix is a one-line move of ``plan.pool = pool`` to
        inside ``execute_run``'s loop, which this module deliberately does not
        make.

        To record the full distribution today, call :meth:`observe` from a
        hand-written round loop, where the pool is in hand.

        Args:
            result (Any): A ``RoundResult``: anything carrying ``index``,
                ``pool_size`` and ``best_score``.
        """
        reported = getattr(result, "pool_size", None)
        pool = getattr(self.plan, "pool", None) if self.plan is not None else None
        population: Any = []
        if pool is not None:
            candidate = _as_individuals(pool)
            if reported is None or len(candidate) == reported:
                population = candidate
            elif not self._warned_stale:
                self._warned_stale = True
                logger.warning(
                    "TrajectoryRecorder: the plan's pool holds %d individual(s) "
                    "but the round reported %d, so it is still the pool from "
                    "before this round. Recording the size and best score the "
                    "round reported; the score distribution and distinct-key "
                    "count are left empty for this run. Call observe() from a "
                    "round loop that holds the pool to get them.",
                    len(candidate), reported)

        self.observe(population,
                     generation=getattr(result, "index", None),
                     round_name=_round_name_of(result),
                     best_score=getattr(result, "best_score", None),
                     population_size=reported)
        if self.also is not None:
            self.also(result)

    def to_frame(self) -> pd.DataFrame:
        """
        Returns everything recorded so far as a trajectory frame.

        Returns:
            pandas.DataFrame: The columns of :data:`TRAJECTORY_COLUMNS`.
        """
        return pd.DataFrame([record.to_dict() for record in self.records],
                            columns=list(TRAJECTORY_COLUMNS))


def _round_name_of(result: Any) -> Optional[str]:
    """
    Reads a round's name off a ``RoundResult``'s log frame.

    Args:
        result (Any): The round result.

    Returns:
        Optional[str]: The round name, or None when the logs carry none.
    """
    logs = getattr(result, "logs", None)
    if isinstance(logs, pd.DataFrame) and not logs.empty and "round_name" in logs:
        value = logs["round_name"].iloc[0]
        return None if pd.isna(value) else str(value)
    return None


# --------------------------------------------------------------------------
# Operator attribution
# --------------------------------------------------------------------------

def _operator_aliases(name: str) -> Set[str]:
    """
    Lists every name one operator may be recorded under, given one of them.

    Two vocabularies exist for a single operator and both are legitimate:
    the **registry key** that ``pepflex list-operators`` prints and that a
    configuration file names (``"graph_mutate"``), and the **class name** the
    round processor records (``"GraphMutator"``). A third appears when a
    crossover step is configured with a bare state-level callable rather than
    an operator object, in which case
    :func:`pepflex.core.round._crossover_operator_name` records the function's
    own name or its qualified name.

    Args:
        name (str): A registry key, a class name, or a function name.

    Returns:
        Set[str]: ``name`` together with every other name the same operator
            could be recorded under. Just ``{name}`` when it is not a registry
            key, since nothing then connects it to anything else.
    """
    aliases = {name}
    if name not in OPERATOR_REGISTRY:
        return aliases
    entry = OPERATOR_REGISTRY.get(name)
    aliases.add(type(entry).__name__)
    own = getattr(entry, "name", None)
    if isinstance(own, str) and own:
        aliases.add(own)
    for attribute in ("function", "state_function"):
        function = getattr(entry, attribute, None)
        if function is None:
            continue
        function_name = getattr(function, "__name__", None)
        if function_name:
            aliases.add(function_name)
        module = getattr(function, "__module__", None)
        qualname = getattr(function, "__qualname__", None)
        if module and qualname:
            aliases.add(f"{module}.{qualname}")
    return aliases


def _resolve_configured_operators(configured_operators: Optional[Iterable[str]],
                                  recorded: Set[str]) -> Set[str]:
    """
    Translates configured operator names into the names the run recorded.

    ``configured_operators`` exists so that an operator which produced nothing
    is *reported* rather than merely absent, which makes a wrong answer here
    the worst possible one: a name in the wrong vocabulary marks a hard-working
    operator idle. So both vocabularies are accepted. A name that the run
    recorded is used as given; a name that did not appear is resolved through
    :func:`_operator_aliases`, and when exactly one alias was recorded, that
    recorded name is used instead -- the operator is then correctly reported as
    active, under the name provenance actually holds.

    A name that matches nothing, in either vocabulary, is kept and will be
    reported idle, which is the honest answer. When such a name *is* a registry
    key, a warning names the alias the processor would have recorded, because
    "idle" and "you spelled it the other way" need to be told apart by a human.

    Args:
        configured_operators (Optional[Iterable[str]]): The names the caller
            configured the run with, in either vocabulary.
        recorded (Set[str]): Operator names actually found in the record.

    Returns:
        Set[str]: The configured names, translated into recorded names wherever
            a translation exists.
    """
    resolved: Set[str] = set()
    for raw in (configured_operators or []):
        name = str(raw)
        if name in recorded:
            resolved.add(name)
            continue
        aliases = _operator_aliases(name)
        matched = sorted(aliases & recorded)
        if len(matched) == 1:
            logger.debug("operator_attribution: '%s' is recorded as '%s'; "
                         "reporting it under the recorded name.",
                         name, matched[0])
            resolved.add(matched[0])
            continue
        if matched:
            # Several aliases were recorded: keep them all rather than choose.
            resolved.update(matched)
            continue
        if name in OPERATOR_REGISTRY:
            others = sorted(aliases - {name})
            logger.warning(
                "operator_attribution: '%s' is a registry key but no operator "
                "of that name appears in the record, so it will be reported "
                "idle. The round processor records %s; if this operator did "
                "run, the record will be under one of those names.",
                name, others or "the operator's class name")
        resolved.add(name)
    return resolved


def operator_attribution(produced: Any, survivors: Any = None, *,
                         configured_operators: Optional[Iterable[str]] = None
                         ) -> pd.DataFrame:
    """
    Reports which operator produced what, and how much of it survived.

    This is the directly actionable half of the module. A configuration with
    twelve mutation rules in it usually has two or three doing the work, some
    doing a little, and at least one doing *nothing at all* -- misconfigured,
    guarded out by a filter, or silently returning its input unchanged. That
    last class of defect has already been found twice in this project by hand.
    It is found here by construction: an operator that appears in
    ``configured_operators`` and never appears in the record gets a row with
    ``produced = 0`` and ``idle = True``.

    Two different questions are answered by two different columns, because they
    are genuinely different and conflating them is how an operator with one
    lucky child gets called the best in the run:

    * ``produced`` / ``survived`` / ``success_rate`` -- of everything this
      operator ever made, what fraction is still in the final pool. This is the
      operator's hit rate.
    * ``final_attribution`` -- how many survivors this operator was the *last*
      to touch. This is "who produced the survivors", and it sums to the number
      of attributable survivors rather than over-counting individuals that
      several operators touched in turn.

    Args:
        produced (Any): Every individual the run ever held: the final pool plus
            every snapshot, as pools, managers, mappings or iterables. With only
            the final pool, ``produced`` necessarily equals ``survived`` and
            every rate is 1.0 -- a warning is logged, because that frame answers
            the attribution question only for the survivors.
        survivors (Any): The final pool. Defaults to ``produced``, with the
            warning above.
        configured_operators (Optional[Iterable[str]]): The operator names the
            run was configured with, so that the ones that produced nothing are
            reported rather than merely absent. **Either vocabulary is
            accepted**: the class name the round processor records
            (``"GraphMutator"``), or the
            :data:`~pepflex.core.operators.OPERATOR_REGISTRY` key that
            ``pepflex list-operators`` prints and configuration files use
            (``"graph_mutate"``). A registry key is resolved to the name the
            record actually holds, so passing one no longer reports a busy
            operator as idle; a name that matches nothing in either vocabulary
            is reported idle, with a warning when it is a registry key.

    Returns:
        pandas.DataFrame: One row per operator, best hit rate first, with the
            columns of :data:`ATTRIBUTION_COLUMNS`. ``relation`` names what the
            operator was recorded doing (``mutation``, ``crossover``, or both
            joined by ``+``).
    """
    produced_lookup, _ = index_individuals(produced)
    if survivors is None:
        survivor_lookup = dict(produced_lookup)
        logger.warning(
            "operator_attribution: no survivors given, so every produced "
            "individual counts as a survivor and every success_rate is 1.0. "
            "Pass the per-generation snapshots as `produced` and the final pool "
            "as `survivors` for a meaningful rate.")
    else:
        survivor_lookup, _ = index_individuals(survivors)
        for identifier, individual in survivor_lookup.items():
            produced_lookup.setdefault(identifier, individual)

    produced_ids: Dict[str, Set[str]] = {}
    relations: Dict[str, Set[str]] = {}
    for identifier, individual in produced_lookup.items():
        links, _ = parent_links(individual)
        for link in links:
            if not link.operator:
                continue
            produced_ids.setdefault(link.operator, set()).add(identifier)
            relations.setdefault(link.operator, set()).add(
                RELATION_MUTATION if link.relation == RELATION_SELF else link.relation)

    final: Dict[str, int] = {}
    for identifier, individual in survivor_lookup.items():
        operator = operator_name(individual)
        if operator:
            final[operator] = final.get(operator, 0) + 1

    names: Set[str] = set(produced_ids) | set(final)
    configured = _resolve_configured_operators(configured_operators, names)
    names |= configured

    rows: List[Dict[str, Any]] = []
    for operator in sorted(names):
        made = produced_ids.get(operator, set())
        lived = made & set(survivor_lookup)
        rows.append({
            "operator": operator,
            "relation": "+".join(sorted(relations.get(operator, set()))) or None,
            "produced": len(made),
            "survived": len(lived),
            "success_rate": (len(lived) / len(made)) if made else None,
            "final_attribution": final.get(operator, 0),
            "configured": operator in configured if configured else None,
            "idle": len(made) == 0,
        })

    frame = pd.DataFrame(rows, columns=list(ATTRIBUTION_COLUMNS))
    if not frame.empty:
        frame = frame.sort_values(
            ["idle", "success_rate", "produced"],
            ascending=[True, False, False], na_position="last").reset_index(drop=True)
    return frame


def idle_operators(attribution: pd.DataFrame) -> List[str]:
    """
    Returns the operators that produced nothing at all.

    Args:
        attribution (pandas.DataFrame): A frame from
            :func:`operator_attribution`.

    Returns:
        List[str]: The idle operators' names, sorted. Empty when every operator
            contributed.
    """
    if attribution is None or attribution.empty or "idle" not in attribution:
        return []
    return sorted(str(name) for name in
                  attribution.loc[attribution["idle"].astype(bool), "operator"])


# --------------------------------------------------------------------------
# What accumulated history actually costs
# --------------------------------------------------------------------------

def _deep_size(value: Any, seen: Optional[Set[int]] = None) -> int:
    """
    Measures the retained size of a nested structure, counting each object once.

    ``sys.getsizeof`` measures one object; a history entry is a dictionary of
    strings inside a list inside an individual, so the number a user needs is
    the transitive one, with shared strings counted once because that is what
    the interpreter actually holds.

    Args:
        value (Any): The object to measure.
        seen (Optional[Set[int]]): Identifiers already counted.

    Returns:
        int: Bytes retained, shared objects counted once.
    """
    seen = set() if seen is None else seen
    identifier = id(value)
    if identifier in seen:
        return 0
    seen.add(identifier)
    total = sys.getsizeof(value)
    if isinstance(value, Mapping):
        for key, item in value.items():
            total += _deep_size(key, seen) + _deep_size(item, seen)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            total += _deep_size(item, seen)
    return total


def history_footprint(individuals: Any) -> Dict[str, Any]:
    """
    Measures what accumulated history costs in this population, in bytes.

    History grows per individual per round and nothing ever removes an entry, so
    the cost is linear in ``population x generations``. This function is the
    measurement, not an estimate: it walks the actual objects.

    Args:
        individuals (Any): A pool, manager, mapping or iterable.

    Returns:
        Dict[str, Any]: ``individuals``, ``entries``, ``history_bytes``,
            ``params_bytes``, ``total_bytes``, ``bytes_per_entry``,
            ``entries_per_individual``, and ``projected_bytes_per_1000_rounds``
            -- what this population's history would weigh after a thousand more
            rounds at the measured per-entry cost, which is the number that
            decides whether pruning is needed.
    """
    population = _as_individuals(individuals)
    entries = 0
    history_bytes = 0
    params_bytes = 0
    for individual in population:
        history = getattr(individual, "history", None) or []
        if isinstance(history, (list, tuple)):
            entries += len(history)
            history_bytes += _deep_size(history)
        params_bytes += _deep_size(getattr(individual, "source_generation_params", None))

    per_entry = (history_bytes / entries) if entries else 0.0
    return {
        "individuals": len(population),
        "entries": entries,
        "history_bytes": history_bytes,
        "params_bytes": params_bytes,
        "total_bytes": history_bytes + params_bytes,
        "bytes_per_entry": per_entry,
        "entries_per_individual": (entries / len(population)) if population else 0.0,
        "projected_bytes_per_1000_rounds": int(per_entry * len(population) * 1000),
    }


def prune_history(individuals: Any, *, keep_last: int = 1,
                  keep_types: Iterable[str] = ("crossover",),
                  dry_run: bool = False) -> Dict[str, Any]:
    """
    Drops old history entries, keeping the ones lineage needs.

    **Opt-in, never automatic.** Nothing in PepFlex prunes history by itself,
    and this module deliberately does not change what a round records: a user
    who wants the full audit trail of a 200-generation run must be able to have
    it. This is the escape hatch for the user who does not, and who has measured
    with :func:`history_footprint` that they cannot afford it.

    What it keeps, and why that is safe for provenance: the last ``keep_last``
    entries, plus every entry whose type is in ``keep_types``. The creation
    parentage of an individual lives in ``source_generation_params``, which is
    **never** touched, so ancestry across *generations* survives pruning
    whatever is dropped. What is lost is the per-round trail of an individual's
    own in-place mutations -- useful for operator attribution, not for genealogy
    -- which is why ``crossover`` is kept by default and why an attribution run
    on pruned data under-counts and should say so.

    Args:
        individuals (Any): A pool, manager, mapping or iterable. Modified in
            place unless ``dry_run``.
        keep_last (int): How many of the most recent entries to keep per
            individual. 0 keeps only ``keep_types``.
        keep_types (Iterable[str]): Entry types never dropped.
        dry_run (bool): Measure what would be dropped and change nothing.

    Returns:
        Dict[str, Any]: ``individuals``, ``entries_before``, ``entries_after``,
            ``entries_dropped``, ``bytes_before``, ``bytes_after`` (both equal
            to ``bytes_before`` under ``dry_run``) and ``dry_run``.

    Raises:
        ValueError: If ``keep_last`` is negative.
    """
    if keep_last < 0:
        raise ValueError(f"keep_last must be zero or positive, got {keep_last}.")

    population = _as_individuals(individuals)
    protected = {str(name) for name in keep_types}
    before = history_footprint(population)
    kept_total = 0

    for individual in population:
        history = getattr(individual, "history", None)
        if not isinstance(history, list):
            continue
        tail_from = len(history) - keep_last if keep_last else len(history)
        kept = [entry for position, entry in enumerate(history)
                if position >= tail_from
                or (isinstance(entry, Mapping) and str(entry.get("type")) in protected)]
        kept_total += len(kept)
        if not dry_run:
            individual.history = kept

    after = before if dry_run else history_footprint(population)
    result = {
        "individuals": len(population),
        "entries_before": before["entries"],
        "entries_after": kept_total,
        "entries_dropped": before["entries"] - kept_total,
        "bytes_before": before["history_bytes"],
        "bytes_after": after["history_bytes"],
        "dry_run": bool(dry_run),
    }
    logger.info("prune_history%s: %d of %d entries dropped (%d -> %d bytes).",
                " (dry run)" if dry_run else "", result["entries_dropped"],
                result["entries_before"], result["bytes_before"], result["bytes_after"])
    return result


# --------------------------------------------------------------------------
# Run report
# --------------------------------------------------------------------------

def run_report(pool: Any, *, snapshots: Optional[Iterable[Any]] = None,
               trajectory_frame: Optional[pd.DataFrame] = None,
               configured_operators: Optional[Iterable[str]] = None,
               winner: Any = None,
               score_function: Optional[Callable[[Any], Optional[float]]] = None,
               key_function: Optional[Callable[[Any], Hashable]] = None,
               direction: str = "maximize",
               max_depth: int = DEFAULT_MAX_DEPTH) -> Dict[str, Any]:
    """
    Summarises a finished run: where the winner came from, what worked, what moved.

    Everything here is a composition of the functions above; it exists because
    the questions a paper asks always arrive together, and because a user should
    not have to know that the winner's ancestry and the operator attribution are
    two different calls.

    Args:
        pool (Any): The final pool.
        snapshots (Optional[Iterable[Any]]): Per-generation populations, oldest
            first. Without them the attribution covers only the survivors and
            says so, and the trajectory has a single row.
        trajectory_frame (Optional[pandas.DataFrame]): A trajectory already
            computed, as by a :class:`TrajectoryRecorder` during the run. Used
            instead of recomputing one from ``snapshots``.
        configured_operators (Optional[Iterable[str]]): The run's configured
            operator names, so idle ones are named.
        winner (Any): The individual whose ancestry to trace. Defaults to the
            best-scoring individual in the pool when ``score_function`` is
            given, else the first.
        score_function (Optional[Callable[[Any], Optional[float]]]): A
            ``state -> float`` callable.
        key_function (Optional[Callable[[Any], Hashable]]): The diversity key.
        direction (str): ``"maximize"`` or ``"minimize"``.
        max_depth (int): Ceiling for the ancestry walk.

    Returns:
        Dict[str, Any]: A JSON-serialisable report with the keys
            ``provenance_format_version``, ``final_pool_size``,
            ``distinct_keys``, ``generations``, ``winner``, ``lineage``,
            ``operators``, ``idle_operators``, ``trajectory``, ``history`` and
            ``warnings``.
    """
    survivors = _as_individuals(pool)
    snapshot_list = [list(_as_individuals(item)) for item in (snapshots or [])]
    key = key_function or state_key
    warnings: List[str] = []

    if winner is None and survivors:
        if score_function is not None:
            scored: List[Tuple[float, Any]] = []
            for individual in survivors:
                try:
                    value = score_function(individual.get_state())
                except Exception:
                    continue
                if value is not None:
                    scored.append((float(value), individual))
            if scored:
                winner = (min(scored, key=lambda pair: pair[0])[1] if direction == "minimize"
                          else max(scored, key=lambda pair: pair[0])[1])
        if winner is None:
            winner = survivors[0]
            if score_function is not None:
                warnings.append("No individual could be scored; the reported winner "
                                "is the first in the pool, not the best.")

    lookup, index_issues = index_individuals(pool, *snapshot_list)
    for issue in index_issues:
        warnings.append(str(issue))

    lineage: Optional[Lineage] = None
    if winner is not None:
        lineage = ancestry(winner, lookup, max_depth=max_depth)
        if not lineage.complete:
            warnings.append(
                f"The winner's ancestry is incomplete: broken at "
                f"{len(lineage.broken_at)} point(s). Over a truncated run this is "
                "expected -- the parents were culled -- but any depth or founder "
                "quoted from it is a lower bound.")

    if trajectory_frame is None:
        generations: List[Any] = snapshot_list or ([survivors] if survivors else [])
        trajectory_frame = trajectory(generations, key_function=key,
                                      score_function=score_function,
                                      direction=direction)

    attribution = operator_attribution(
        snapshot_list + [survivors] if snapshot_list else survivors,
        survivors if snapshot_list else None,
        configured_operators=configured_operators)
    idle = idle_operators(attribution)
    if idle:
        warnings.append("Operator(s) that produced nothing in this entire run: "
                        + ", ".join(idle) + ".")
    if not snapshot_list:
        warnings.append("No per-generation snapshots were given, so the operator "
                        "attribution covers only the survivors and its success "
                        "rates are all 1.0 by construction.")

    footprint = history_footprint(survivors)

    report: Dict[str, Any] = {
        "provenance_format_version": PROVENANCE_FORMAT_VERSION,
        "final_pool_size": len(survivors),
        "distinct_keys": (count_distinct_keys(survivors, key) if survivors else 0),
        "generations": len(trajectory_frame),
        "winner": {
            "individual_id": _id_of(winner),
            "operator": operator_name(winner) if winner is not None else None,
            "operator_trail": operator_trail(winner) if winner is not None else [],
        } if winner is not None else None,
        "lineage": {
            "ancestors": len(lineage.nodes) - 1,
            "depth": lineage.depth,
            "complete": lineage.complete,
            "reaches_founder": lineage.reaches_founder,
            "founders": list(lineage.founders),
            "broken_at": list(lineage.broken_at),
            "issue_counts": _count_issues(lineage.issues),
        } if lineage is not None else None,
        "operators": attribution.to_dict(orient="records"),
        "idle_operators": idle,
        "trajectory": {
            "first_best_score": _first_value(trajectory_frame, "best_score"),
            "last_best_score": _last_value(trajectory_frame, "best_score"),
            "first_population_size": _first_value(trajectory_frame, "population_size"),
            "last_population_size": _last_value(trajectory_frame, "population_size"),
            "first_distinct_keys": _first_value(trajectory_frame, "distinct_keys"),
            "last_distinct_keys": _last_value(trajectory_frame, "distinct_keys"),
        },
        "history": footprint,
        "warnings": warnings,
    }
    return report


def _count_issues(issues: Sequence[LineageIssue]) -> Dict[str, int]:
    """
    Counts issues by kind.

    Args:
        issues (Sequence[LineageIssue]): The issues.

    Returns:
        Dict[str, int]: Count per kind, kinds with none omitted.
    """
    counts: Dict[str, int] = {}
    for issue in issues:
        counts[issue.kind] = counts.get(issue.kind, 0) + 1
    return counts


def _first_value(frame: pd.DataFrame, column: str) -> Optional[Any]:
    """
    Returns a frame's first value in a column, as a plain Python scalar.

    Args:
        frame (pandas.DataFrame): The frame.
        column (str): The column.

    Returns:
        Optional[Any]: The value, or None when absent or missing.
    """
    if frame is None or frame.empty or column not in frame.columns:
        return None
    value = frame[column].iloc[0]
    return None if pd.isna(value) else value.item() if hasattr(value, "item") else value


def _last_value(frame: pd.DataFrame, column: str) -> Optional[Any]:
    """
    Returns a frame's last value in a column, as a plain Python scalar.

    Args:
        frame (pandas.DataFrame): The frame.
        column (str): The column.

    Returns:
        Optional[Any]: The value, or None when absent or missing.
    """
    if frame is None or frame.empty or column not in frame.columns:
        return None
    value = frame[column].iloc[-1]
    return None if pd.isna(value) else value.item() if hasattr(value, "item") else value


def format_run_report(report: Mapping[str, Any]) -> str:
    """
    Renders a :func:`run_report` as plain text.

    Written to be pasted into a lab notebook: the warnings come last and are
    never softened, because "this operator produced nothing" and "the ancestry
    is broken" are the two things a reader must not miss.

    Args:
        report (Mapping[str, Any]): A report from :func:`run_report`.

    Returns:
        str: The rendered report.
    """
    lines: List[str] = [
        f"PepFlex run provenance (format {report.get('provenance_format_version')})",
        "=" * 64,
        f"Final pool: {report.get('final_pool_size')} individual(s), "
        f"{report.get('distinct_keys')} distinct diversity group(s), over "
        f"{report.get('generations')} recorded generation(s).",
    ]

    traj = report.get("trajectory") or {}
    if traj.get("first_best_score") is not None or traj.get("last_best_score") is not None:
        lines.append(f"Best score: {traj.get('first_best_score')} -> "
                     f"{traj.get('last_best_score')}")
    lines.append(f"Population: {traj.get('first_population_size')} -> "
                 f"{traj.get('last_population_size')}; distinct groups: "
                 f"{traj.get('first_distinct_keys')} -> {traj.get('last_distinct_keys')}")

    winner = report.get("winner")
    lineage = report.get("lineage")
    if winner:
        lines.append("")
        lines.append(f"Winner {str(winner.get('individual_id'))[:8]} produced by "
                     f"{winner.get('operator') or 'no recorded operator'}.")
        trail = winner.get("operator_trail") or []
        if len(trail) > 1:
            lines.append("  operator trail: " + " -> ".join(trail))
    if lineage:
        lines.append(f"  ancestry: {lineage.get('ancestors')} ancestor(s), depth "
                     f"{lineage.get('depth')}, "
                     + ("complete" if lineage.get("complete")
                        else f"BROKEN at {len(lineage.get('broken_at') or [])} point(s)"))
        founders = lineage.get("founders") or []
        if founders:
            lines.append("  founder(s): " + ", ".join(f[:8] for f in founders))
        else:
            lines.append("  founder(s): none reached")

    operators = report.get("operators") or []
    lines.append("")
    lines.append("Operator attribution")
    lines.append("-" * 64)
    if not operators:
        lines.append("  no operator was recorded anywhere in this run.")
    else:
        lines.append(f"  {'operator':<28} {'made':>6} {'kept':>6} {'rate':>7} {'survivors':>10}")
        for row in operators:
            rate = row.get("success_rate")
            lines.append(
                f"  {str(row.get('operator'))[:28]:<28} {row.get('produced', 0):>6} "
                f"{row.get('survived', 0):>6} "
                f"{'   n/a' if rate is None else format(float(rate), '>7.2%')} "
                f"{row.get('final_attribution', 0):>10}")

    footprint = report.get("history") or {}
    if footprint:
        lines.append("")
        lines.append(
            f"Accumulated history: {footprint.get('entries')} entries over "
            f"{footprint.get('individuals')} individual(s), "
            f"{footprint.get('history_bytes')} bytes "
            f"({footprint.get('bytes_per_entry', 0):.0f} B/entry, "
            f"{footprint.get('entries_per_individual', 0):.1f} entries each).")

    warnings = report.get("warnings") or []
    lines.append("")
    lines.append("Warnings")
    lines.append("-" * 64)
    if not warnings:
        lines.append("  none.")
    for warning in warnings:
        lines.append(f"  * {warning}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Composing with the run's output directory
# --------------------------------------------------------------------------

#: The files :func:`write_provenance` adds to a run's output directory, keyed by
#: the name of the artefact. Deliberately disjoint from what the CLI already
#: writes there (``config.resolved.yaml``, ``final_pool.*``, ``round_logs.csv``,
#: ``summary.json``): this function *adds* a provenance layer and overwrites
#: none of it.
PROVENANCE_FILENAMES: Dict[str, str] = {
    "edges": "lineage_edges.csv",
    "graphml": "lineage.graphml",
    "dot": "lineage.dot",
    "trajectory": "trajectory.csv",
    "attribution": "operator_attribution.csv",
    "report_json": "provenance.json",
    "report_text": "provenance.txt",
}

__all__.append("PROVENANCE_FILENAMES")

#: Files the CLI's own ``_write_outputs`` owns. :func:`write_provenance` refuses
#: to write any of these, so the two layers can never collide.
RESERVED_FILENAMES: Tuple[str, ...] = (
    "config.resolved.yaml", "round_logs.csv", "summary.json",
    "final_pool.csv", "final_pool.json", "final_pool.parquet",
)

__all__.append("RESERVED_FILENAMES")


def write_provenance(output_dir: str, pool: Any, *,
                     snapshots: Optional[Iterable[Any]] = None,
                     trajectory_frame: Optional[pd.DataFrame] = None,
                     configured_operators: Optional[Iterable[str]] = None,
                     winner: Any = None,
                     score_function: Optional[Callable[[Any], Optional[float]]] = None,
                     key_function: Optional[Callable[[Any], Hashable]] = None,
                     direction: str = "maximize",
                     include_dot: bool = False,
                     node_attributes: Optional[Mapping[str, Mapping[str, Any]]] = None
                     ) -> Dict[str, str]:
    """
    Adds the provenance layer to a run's existing output directory.

    The CLI's ``_write_outputs`` already leaves ``config.resolved.yaml``,
    ``final_pool.*``, ``round_logs.csv`` and ``summary.json`` there. This
    function **composes with that and duplicates none of it**: it writes only
    the files in :data:`PROVENANCE_FILENAMES`, every one of which answers a
    question none of those four answers, and it refuses to touch any name in
    :data:`RESERVED_FILENAMES`. Call it after the run::

        recorder = TrajectoryRecorder(plan=plan, keep_snapshots=True)
        pool, logs, results = execute_run(plan, on_round=recorder)
        write_provenance("results/", pool, snapshots=recorder.snapshots,
                         trajectory_frame=recorder.to_frame())

    Args:
        output_dir (str): The directory to write into. Created if absent.
        pool (Any): The final pool.
        snapshots (Optional[Iterable[Any]]): Per-generation populations.
        trajectory_frame (Optional[pandas.DataFrame]): A trajectory already
            recorded during the run.
        configured_operators (Optional[Iterable[str]]): The configured operator
            names, so idle ones are named in the report.
        winner (Any): The individual whose ancestry to export. Defaults to the
            best scoring.
        score_function (Optional[Callable[[Any], Optional[float]]]): A
            ``state -> float`` callable.
        key_function (Optional[Callable[[Any], Hashable]]): The diversity key.
        direction (str): ``"maximize"`` or ``"minimize"``.
        include_dot (bool): Also write ``lineage.dot``. Off by default: GraphML
            already carries everything, and a second copy of the same graph in a
            results directory is the kind of duplication this function exists to
            avoid.
        node_attributes (Optional[Mapping[str, Mapping[str, Any]]]): Extra
            per-node data for the GraphML, such as a score or a scaffold.

    Returns:
        Dict[str, str]: Artefact name to the path written.

    Raises:
        ValueError: If ``output_dir`` is empty.
    """
    if not output_dir:
        raise ValueError("write_provenance needs an output directory.")
    os.makedirs(output_dir, exist_ok=True)

    survivors = _as_individuals(pool)
    snapshot_list = [list(_as_individuals(item)) for item in (snapshots or [])]
    written: Dict[str, str] = {}

    def _path(artefact: str) -> str:
        filename = PROVENANCE_FILENAMES[artefact]
        if filename in RESERVED_FILENAMES:                  # pragma: no cover
            raise ValueError(
                f"{filename!r} is written by the CLI's own run outputs; "
                "write_provenance must not overwrite it.")
        return os.path.join(output_dir, filename)

    edges = edge_list(*(snapshot_list + [survivors]))
    edges_path = _path("edges")
    edges.to_csv(edges_path, index=False)
    written["edges"] = edges_path

    graphml_path = _path("graphml")
    to_graphml(edges, graphml_path, node_attributes=node_attributes)
    written["graphml"] = graphml_path

    if include_dot:
        dot_path = _path("dot")
        to_dot(edges, dot_path)
        written["dot"] = dot_path

    if trajectory_frame is None:
        trajectory_frame = trajectory(
            snapshot_list or ([survivors] if survivors else []),
            key_function=key_function, score_function=score_function,
            direction=direction)
    trajectory_path = _path("trajectory")
    trajectory_frame.to_csv(trajectory_path, index=False)
    written["trajectory"] = trajectory_path

    report = run_report(pool, snapshots=snapshot_list,
                        trajectory_frame=trajectory_frame,
                        configured_operators=configured_operators,
                        winner=winner, score_function=score_function,
                        key_function=key_function, direction=direction)

    attribution_path = _path("attribution")
    pd.DataFrame(report["operators"], columns=list(ATTRIBUTION_COLUMNS)).to_csv(
        attribution_path, index=False)
    written["attribution"] = attribution_path

    report_json = _path("report_json")
    with open(report_json, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    written["report_json"] = report_json

    report_text = _path("report_text")
    with open(report_text, "w", encoding="utf-8") as handle:
        handle.write(format_run_report(report))
    written["report_text"] = report_text

    logger.info("Provenance written to %s: %s", output_dir,
                ", ".join(sorted(os.path.basename(p) for p in written.values())))
    return written


# --------------------------------------------------------------------------
# Plotting, behind a lazy import
# --------------------------------------------------------------------------

def _require_matplotlib():
    """
    Imports matplotlib's ``Figure``, with an actionable error when it is absent.

    ``matplotlib.figure.Figure`` is imported rather than ``pyplot`` on purpose:
    a bare ``Figure`` needs no backend, so these functions are headless by
    construction rather than by remembering to select ``Agg``, they touch no
    global pyplot state, and there is no ``plt.show()`` to call by accident.
    ``fig.savefig(...)`` works on it unchanged.

    Returns:
        type: ``matplotlib.figure.Figure``.

    Raises:
        ImportError: If matplotlib is not installed, naming the extra.
    """
    try:
        from matplotlib.figure import Figure
    except ImportError as exc:
        raise ImportError(f"{MATPLOTLIB_INSTALL_HINT}\n\nOriginal error: {exc}") from exc
    return Figure


def plot_trajectory(frame: pd.DataFrame, *, figsize: Tuple[float, float] = (8.0, 6.0),
                    title: Optional[str] = None,
                    show_band: bool = True):
    """
    Draws the run trajectory: score above, population and diversity below.

    Two stacked panels rather than one, because the pair is the point: a rising
    best score over a collapsing distinct-key count is premature convergence,
    and plotting them on one axis hides it. The interquartile band is drawn
    behind the mean so that "the best got better" and "the population got
    better" are visibly different claims.

    Returns the figure and writes nothing. Headless: no backend is selected and
    ``show()`` is never called, so this is safe on a cluster node.

    Args:
        frame (pandas.DataFrame): A frame from :func:`trajectory`.
        figsize (Tuple[float, float]): Figure size in inches.
        title (Optional[str]): Figure title.
        show_band (bool): Shade the interquartile range behind the mean.

    Returns:
        matplotlib.figure.Figure: The figure, for the caller to save or embed.

    Raises:
        ImportError: If matplotlib is not installed.
        ValueError: If the frame has no ``generation`` column.
    """
    Figure = _require_matplotlib()
    if "generation" not in getattr(frame, "columns", []):
        raise ValueError("plot_trajectory needs a frame from trajectory(), which "
                         "carries a 'generation' column.")

    figure = Figure(figsize=figsize)
    top, bottom = figure.subplots(2, 1, sharex=True)
    x = frame["generation"]

    if frame["best_score"].notna().any():
        top.plot(x, frame["best_score"], marker="o", label="best")
    if frame["mean_score"].notna().any():
        top.plot(x, frame["mean_score"], marker=".", label="mean")
        if show_band and frame["p25_score"].notna().any():
            top.fill_between(x, frame["p25_score"], frame["p75_score"],
                             alpha=0.2, label="IQR")
    scored = bool(top.get_lines())
    if not scored:
        top.text(0.5, 0.5, "no scores recorded", ha="center", va="center",
                 transform=top.transAxes)
    top.set_ylabel("score")
    if scored:
        top.legend(loc="best", fontsize="small")
    top.grid(True, alpha=0.3)

    bottom.plot(x, frame["population_size"], marker="o", label="population")
    if frame["distinct_keys"].notna().any():
        bottom.plot(x, frame["distinct_keys"], marker="s", label="distinct groups")
    bottom.set_xlabel("generation")
    bottom.set_ylabel("count")
    bottom.legend(loc="best", fontsize="small")
    bottom.grid(True, alpha=0.3)

    if title:
        figure.suptitle(title)
    figure.tight_layout()
    return figure


def plot_operator_attribution(frame: pd.DataFrame, *,
                              figsize: Tuple[float, float] = (8.0, 5.0),
                              title: Optional[str] = None):
    """
    Draws per-operator production and survival as a horizontal bar chart.

    Idle operators -- the whole point of the attribution -- are kept in the
    chart with a zero-length bar and their label marked, rather than dropped for
    having nothing to draw.

    Args:
        frame (pandas.DataFrame): A frame from :func:`operator_attribution`.
        figsize (Tuple[float, float]): Figure size in inches.
        title (Optional[str]): Figure title.

    Returns:
        matplotlib.figure.Figure: The figure.

    Raises:
        ImportError: If matplotlib is not installed.
        ValueError: If the frame has no ``operator`` column.
    """
    Figure = _require_matplotlib()
    if "operator" not in getattr(frame, "columns", []):
        raise ValueError("plot_operator_attribution needs a frame from "
                         "operator_attribution(), which carries an 'operator' column.")

    figure = Figure(figsize=figsize)
    axes = figure.subplots(1, 1)
    labels = [f"{row.operator} (idle)" if bool(row.idle) else str(row.operator)
              for row in frame.itertuples()]
    positions = list(range(len(labels)))
    axes.barh(positions, frame["produced"], label="produced", alpha=0.6)
    axes.barh(positions, frame["survived"], label="survived", alpha=0.9, height=0.5)
    axes.set_yticks(positions)
    axes.set_yticklabels(labels, fontsize="small")
    axes.invert_yaxis()
    axes.set_xlabel("individuals")
    axes.legend(loc="best", fontsize="small")
    axes.grid(True, axis="x", alpha=0.3)
    if title:
        figure.suptitle(title)
    figure.tight_layout()
    return figure
