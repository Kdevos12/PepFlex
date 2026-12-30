# -*- coding: utf-8 -*-

"""
Diversity-aware selection.

Truncating a population on score alone converges prematurely: within a few
generations every survivor descends from the same lucky ancestor, the pool
collapses onto one core, and the remaining budget is spent re-exploring a single
neighbourhood. The classical answers are *niching* -- divide the population into
groups and limit how much of the pool any one group may occupy -- and *fitness
sharing* -- discount an individual's score by how crowded its neighbourhood is.
Both are implemented here, and both are driven by the same abstraction:

    a **diversity key**, a callable ``individual -> hashable``

which assigns each individual to a group. Nothing in this module knows what a
peptide or a molecule is. The default key, :func:`state_key`, groups by the
evolvable state itself, so out of the box a quota caps *clones*; the molecule
layer supplies a Bemis-Murcko scaffold key, which is the chemically meaningful
grouping, exactly as ``Mutator.individual_cls`` lets ``core`` stay agnostic
about which class it has to build.

Why a quota rather than sharing, by default
-------------------------------------------

Fitness sharing needs a distance and a niche radius ``sigma_share``, and the
result is famously sensitive to it; it also *rewrites the score*, which in a
framework whose scores come from a docking oracle or a Pareto rank is a
surprising thing to do silently. A quota changes only *which* individuals are
kept, never what they are worth, it has one integer to tune, it is exact rather
than approximate, and over a hashable key it costs one dictionary pass. That is
why the quota is the default and the supported path. :func:`shared_fitness` is
shipped alongside for users who want the classical behaviour, as an explicit
opt-in that is applied to the scores *before* ranking and is never enabled by
default.

References:
    Bemis, G. W.; Murcko, M. A. The properties of known drugs. 1. Molecular
    frameworks. *J. Med. Chem.* 1996, 39, 2887-2893. DOI: 10.1021/jm9602928

    Goldberg, D. E.; Richardson, J. Genetic algorithms with sharing for
    multimodal function optimization. *Proc. 2nd Int. Conf. on Genetic
    Algorithms* 1987, 41-49.

    Mahfoud, S. W. Niching Methods for Genetic Algorithms. PhD thesis,
    University of Illinois at Urbana-Champaign, 1995.
"""

import logging
from typing import Any, Callable, Dict, Hashable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

__all__ = [
    "state_key",
    "hashable",
    "group_by_key",
    "count_distinct_keys",
    "apply_diversity_quota",
    "shared_fitness",
    "BACKFILL_MODES",
]

#: The accepted values of ``backfill`` in :func:`apply_diversity_quota`, each
#: naming what happens to the slots the quotas could not fill.
#:
#: * ``"score"`` -- fill them with the best remaining individuals by score,
#:   ignoring the quota. The pool always reaches ``max_size`` when enough
#:   individuals exist. This is the default: a pool silently collapsing from
#:   100 to 2 because every survivor shares one scaffold is a far nastier
#:   surprise than a quota that is exceeded under protest.
#: * ``"none"`` -- leave them empty. The quota is a hard constraint and the pool
#:   is allowed to shrink. Correct when the quota encodes a real budget (one
#:   compound per scaffold to order) rather than a search heuristic.
#: * ``"round_robin"`` -- keep handing out one extra slot per group, in score
#:   order within each group and best-group-first, until the pool is full. The
#:   excess is spread evenly over the groups instead of being handed to
#:   whichever group happens to hold the next best scores.
BACKFILL_MODES: Tuple[str, ...] = ("score", "none", "round_robin")


def hashable(value: Any) -> Hashable:
    """
    Coerces an evolvable state into something usable as a dictionary key.

    A peptide's state is a ``list`` of residue SMILES, which is unhashable; a
    molecule's state is already a ``str``. Lists and tuples are converted
    recursively, dictionaries by their sorted items, and anything else is
    returned unchanged if it hashes and stringified if it does not, so this
    never raises.

    Args:
        value (Any): The state, or any part of it.

    Returns:
        Hashable: A hashable stand-in that compares equal exactly when the
            original states compare equal.
    """
    if isinstance(value, (list, tuple)):
        return tuple(hashable(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((hashable(k), hashable(v)) for k, v in value.items()))
    if isinstance(value, set):
        return tuple(sorted(hashable(item) for item in value))
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def state_key(individual: Any) -> Hashable:
    """
    The default, chemistry-free diversity key: the evolvable state itself.

    Grouping by state means a quota caps how many *identical* individuals
    survive, which is a useful default -- an elitist mutation step plus a
    score-only truncation fills a pool with copies of one winner -- and is
    defined for every ``Individual`` subclass without ``core`` knowing anything
    about chemistry. For a chemically meaningful grouping, pass
    ``pepflex.molecule.diversity_keys.scaffold_key`` instead.

    Args:
        individual (Individual): The individual to key.

    Returns:
        Hashable: The individual's state, coerced with :func:`hashable`. Falls
            back to the individual's identifier if ``get_state`` raises, so a
            broken state never aborts a selection step.
    """
    try:
        return hashable(individual.get_state())
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("state_key could not read the state of %r (%s); keying by "
                       "identifier, so this individual forms its own group.",
                       individual, exc)
        return getattr(individual, "individual_id", id(individual))


def group_by_key(individuals: Sequence[Any],
                 key_function: Optional[Callable[[Any], Hashable]] = None
                 ) -> Dict[Hashable, List[int]]:
    """
    Groups individuals by their diversity key, preserving list order.

    Args:
        individuals (Sequence[Individual]): The population.
        key_function (Optional[Callable]): The diversity key. Defaults to
            :func:`state_key`.

    Returns:
        Dict[Hashable, List[int]]: Maps each key to the indices of the
            individuals carrying it, in their original order. Insertion order of
            the mapping follows first appearance.
    """
    key_function = key_function or state_key
    groups: Dict[Hashable, List[int]] = {}
    for index, individual in enumerate(individuals):
        groups.setdefault(key_function(individual), []).append(index)
    return groups


def count_distinct_keys(individuals: Sequence[Any],
                        key_function: Optional[Callable[[Any], Hashable]] = None) -> int:
    """
    Counts the distinct diversity keys present in a population.

    This is the measurement a diversity study reports per generation: with a
    scaffold key it is the number of distinct Bemis-Murcko frameworks alive.

    Args:
        individuals (Sequence[Individual]): The population.
        key_function (Optional[Callable]): The diversity key. Defaults to
            :func:`state_key`.

    Returns:
        int: The number of distinct keys.
    """
    return len(group_by_key(individuals, key_function))


def apply_diversity_quota(individuals: Sequence[Any], scores: Sequence[float], max_size: int,
                          quota: int,
                          key_function: Optional[Callable[[Any], Hashable]] = None,
                          backfill: str = "score") -> List[Any]:
    """
    Selects up to ``max_size`` individuals, at most ``quota`` per diversity group.

    The quota caps *how many* of one group survive; it never changes *which*
    ones. Within every group the individuals are ordered by score, best first,
    and the first ``quota`` of them are taken, so the best representative of a
    group is always kept before the second best of any group is considered.

    Groups are then merged and the result is returned sorted by score, best
    first, so the caller still receives a ranked population -- the truncation
    step's historical contract.

    Args:
        individuals (Sequence[Individual]): The population to select from.
        scores (Sequence[float]): Scores aligned one-to-one with
            ``individuals``; higher is better.
        max_size (int): The maximum number of individuals to return.
        quota (int): The maximum number of individuals per group. Values below 1
            disable the quota entirely, which returns the plain top-``max_size``
            by score.
        key_function (Optional[Callable]): The diversity key. Defaults to
            :func:`state_key`.
        backfill (str): What to do with slots the quotas could not fill; one of
            :data:`BACKFILL_MODES`. Defaults to ``"score"``.

    Returns:
        List[Individual]: At most ``max_size`` individuals, ranked best first.

    Raises:
        ValueError: If ``scores`` is not aligned with ``individuals``, or if
            ``backfill`` is not one of :data:`BACKFILL_MODES`.
    """
    if backfill not in BACKFILL_MODES:
        raise ValueError(f"backfill must be one of {BACKFILL_MODES}, got {backfill!r}")
    if len(scores) != len(individuals):
        raise ValueError(
            f"apply_diversity_quota needs scores aligned with the population: "
            f"{len(scores)} scores for {len(individuals)} individuals.")
    if max_size <= 0:
        return []

    ranked_indices = sorted(range(len(individuals)), key=lambda i: scores[i], reverse=True)
    if quota < 1:
        return [individuals[i] for i in ranked_indices[:max_size]]

    groups = group_by_key(individuals, key_function)
    #: Each group's member indices, best score first.
    ranked_groups: Dict[Hashable, List[int]] = {
        key: sorted(members, key=lambda i: scores[i], reverse=True)
        for key, members in groups.items()
    }

    selected: List[int] = []
    for members in ranked_groups.values():
        selected.extend(members[:quota])
    if len(selected) > max_size:
        selected = sorted(selected, key=lambda i: scores[i], reverse=True)[:max_size]

    shortfall = max_size - len(selected)
    if shortfall > 0:
        selected = _backfill(selected, ranked_groups, scores, shortfall, quota, backfill)

    selected.sort(key=lambda i: scores[i], reverse=True)
    return [individuals[i] for i in selected]


def _backfill(selected: List[int], ranked_groups: Dict[Hashable, List[int]],
              scores: Sequence[float], shortfall: int, quota: int,
              backfill: str) -> List[int]:
    """
    Fills the slots the quotas left empty, according to ``backfill``.

    Args:
        selected (List[int]): Indices already selected by the quota.
        ranked_groups (Dict[Hashable, List[int]]): Group members, best first.
        scores (Sequence[float]): Scores, aligned with the original population.
        shortfall (int): How many slots remain.
        quota (int): The per-group quota, for the log message only.
        backfill (str): One of :data:`BACKFILL_MODES`.

    Returns:
        List[int]: ``selected``, extended by at most ``shortfall`` indices.
    """
    taken = set(selected)
    leftovers = [i for members in ranked_groups.values() for i in members if i not in taken]
    if not leftovers:
        return selected

    if backfill == "none":
        logger.info(
            "Diversity quota of %d per group filled only %d of %d slots across %d "
            "groups; backfill='none', so the pool is left under-filled on purpose.",
            quota, len(selected), len(selected) + shortfall, len(ranked_groups))
        return selected

    if backfill == "score":
        logger.info(
            "Diversity quota of %d per group filled only %d of %d slots across %d "
            "groups; backfilling %d slot(s) with the best remaining individuals, "
            "so some groups end up above quota.",
            quota, len(selected), len(selected) + shortfall, len(ranked_groups),
            min(shortfall, len(leftovers)))
        leftovers.sort(key=lambda i: scores[i], reverse=True)
        return selected + leftovers[:shortfall]

    # round_robin: one extra per group per pass, best group first.
    logger.info(
        "Diversity quota of %d per group filled only %d of %d slots across %d "
        "groups; spreading %d extra slot(s) over the groups round-robin.",
        quota, len(selected), len(selected) + shortfall, len(ranked_groups),
        min(shortfall, len(leftovers)))
    queues = sorted(
        ([i for i in members if i not in taken] for members in ranked_groups.values()),
        key=lambda members: scores[members[0]] if members else float("-inf"), reverse=True)
    while shortfall > 0 and any(queues):
        progressed = False
        for queue in queues:
            if not queue:
                continue
            selected.append(queue.pop(0))
            shortfall -= 1
            progressed = True
            if shortfall == 0:
                break
        if not progressed:
            break
    return selected


def shared_fitness(scores: Sequence[float], individuals: Sequence[Any],
                   key_function: Optional[Callable[[Any], Hashable]] = None,
                   alpha: float = 1.0) -> List[float]:
    """
    Discounts each score by the size of its diversity group (fitness sharing).

    This is the key-based degenerate case of Goldberg & Richardson's sharing: the
    sharing function is 1 inside a group and 0 outside it, so the niche count of
    an individual is simply the number of individuals carrying its key, and the
    shared score is ``score / count ** alpha``. There is no ``sigma_share`` to
    tune because the key, not a distance threshold, defines the niche -- which is
    the whole reason this variant is cheap enough to ship.

    It is **never applied by default**. Hand the result to a truncation or
    ranking step explicitly when you want crowded groups demoted rather than
    capped. Note the usual caveat: this rewrites the scores, so a negative score
    is *promoted* by crowding rather than demoted. The function therefore refuses
    to touch non-positive scores and logs when it finds any, leaving them as they
    are; use the quota instead for a signed objective.

    Args:
        scores (Sequence[float]): Scores aligned with ``individuals``.
        individuals (Sequence[Individual]): The population.
        key_function (Optional[Callable]): The diversity key. Defaults to
            :func:`state_key`.
        alpha (float): Sharing exponent. 0 disables sharing, 1 divides by the
            group size, values above 1 punish crowding harder.

    Returns:
        List[float]: The shared scores, aligned with the input.

    Raises:
        ValueError: If ``scores`` is not aligned with ``individuals``.
    """
    if len(scores) != len(individuals):
        raise ValueError(
            f"shared_fitness needs scores aligned with the population: "
            f"{len(scores)} scores for {len(individuals)} individuals.")
    groups = group_by_key(individuals, key_function)
    counts: Dict[int, int] = {}
    for members in groups.values():
        for index in members:
            counts[index] = len(members)

    non_positive = sum(1 for score in scores if score <= 0)
    if non_positive:
        logger.warning(
            "shared_fitness found %d non-positive score(s); dividing those by a "
            "niche count would reward crowding, so they are left unchanged. "
            "Prefer apply_diversity_quota for a signed objective.", non_positive)

    shared: List[float] = []
    for index, score in enumerate(scores):
        if score <= 0:
            shared.append(float(score))
        else:
            shared.append(float(score) / (counts[index] ** alpha))
    return shared
