# -*- coding: utf-8 -*-

"""
The standard outputs of a goal-directed benchmark, and how each is defined.

Every metric here is computed from one thing: the **call trace**, the ordered
list of ``(smiles, score)`` pairs that :class:`~benchmarks.budget.BudgetedOracle`
records, one entry per distinct structure scored. Index ``i`` of that list is
the state of knowledge after ``i + 1`` oracle calls, which is what makes both a
final score and a sample-efficiency curve computable from the same object.

Two families of number, and they answer different questions.

**Final quality** -- ``top-1``, ``top-10``, ``top-100`` mean score. The mean of
the ``k`` best scores over the *whole* run. This is the GuacaMol convention:
the published goal-directed table reports, per task, the mean of the top-``k``
molecules a method ever produced, and the headline per-task number is the mean
over the three values of ``k``. :func:`top_k_mean` computes one of them and
:func:`quality_metrics` all three plus that mean.

A deliberate consequence worth stating: top-``k`` is computed over everything
ever scored, not over the final population. A GA that found an excellent
molecule in round 2 and then lost it to selection still gets credit for it, and
that is the convention the published numbers use. It is also why the harness
reports the final population separately -- the two can differ, and a large gap
is itself a finding about the selection pressure.

**Sample efficiency** -- ``AUC top-k``. A method that reaches 0.8 after 500
calls is better than one that reaches 0.8 after 9,500, and the final score
cannot tell them apart. PMO (Gao et al., NeurIPS 2022) introduced AUC top-10 for
exactly this. :func:`auc_top_k` implements PMO's definition:

    Walk the call trace in blocks of ``freq_log`` calls. After each block,
    compute the mean of the best ``k`` scores seen *so far*. Multiply by the
    block width, sum, and divide by the full budget.

Three details of that definition matter and are implemented explicitly:

1. **The divisor is the budget, not the number of calls made.** A run that
   stops early is penalised for the budget it did not use, which is correct:
   finishing early does not make a method more sample-efficient, it just means
   fewer samples contributed area. A run that never calls the oracle scores 0.
2. **The partial final block is credited at its real width**, so the blocks sum
   to exactly the number of calls made rather than to a rounded multiple.
3. **The result is in [0, 1]** whenever scores are, and equals the final top-``k``
   mean only for a method that attained its final quality on the first call.

``freq_log`` defaults to 100, PMO's value. It is a *reporting* granularity, not
a property of the run: a smaller value measures the same curve more finely. On
a short smoke run of a few hundred calls, 100 is too coarse to be informative,
so the harness lowers it for small budgets and records the value it used --
an AUC is not comparable across different ``freq_log`` unless the curve is
smooth, and on a 300-call run it is not.

References:
    Brown, N. et al. GuacaMol: Benchmarking Models for De Novo Molecular
    Design. *J. Chem. Inf. Model.* 2019, 59, 1096 -- the top-1/10/100 means.

    Gao, W.; Fu, T.; Sun, J.; Coley, C. W. Sample Efficiency Matters: A
    Benchmark for Practical Molecular Optimization. *NeurIPS* 2022 -- AUC
    top-10 and the ``freq_log`` block accounting.
"""

import logging
from typing import Dict, List, Sequence, Tuple

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_TOP_K",
    "DEFAULT_FREQ_LOG",
    "top_k_mean",
    "quality_metrics",
    "auc_top_k",
    "trajectory",
    "suggested_freq_log",
]

#: The three ``k`` values the GuacaMol table reports.
DEFAULT_TOP_K: Tuple[int, ...] = (1, 10, 100)

#: PMO's AUC reporting granularity, in oracle calls.
DEFAULT_FREQ_LOG = 100


def top_k_mean(scores: Sequence[float], k: int) -> float:
    """
    Returns the mean of the ``k`` highest scores.

    Args:
        scores (Sequence[float]): Every score produced in the run.
        k (int): How many of the best to average over.

    Returns:
        float: The mean of the top ``k``. When fewer than ``k`` scores exist the
            mean is taken over **all** of them rather than padded with zeros:
            padding would conflate "found 3 good molecules" with "found 3 good
            and 97 terrible ones", and a run that produced fewer than ``k``
            candidates at all is reported as such by the accompanying count.
            Returns 0.0 for an empty input.

    Raises:
        ValueError: If ``k`` is not positive.
    """
    if k < 1:
        raise ValueError(f"k must be positive, got {k}.")
    if not scores:
        return 0.0
    ordered = sorted(scores, reverse=True)[:k]
    return float(sum(ordered) / len(ordered))


def quality_metrics(scores: Sequence[float],
                    top_k: Sequence[int] = DEFAULT_TOP_K) -> Dict[str, float]:
    """
    Computes the top-``k`` means the GuacaMol table reports.

    Args:
        scores (Sequence[float]): Every score produced in the run.
        top_k (Sequence[int]): The ``k`` values. Defaults to (1, 10, 100).

    Returns:
        Dict[str, float]: ``top_1``, ``top_10``, ``top_100`` (one key per ``k``),
            plus ``mean_top_k``, the unweighted mean of those -- which is the
            single per-task number the published table carries -- and
            ``n_scored``, so a reader can see when a top-100 mean was taken over
            fewer than 100 molecules.
    """
    metrics: Dict[str, float] = {}
    for k in top_k:
        metrics[f"top_{k}"] = top_k_mean(scores, k)
    if top_k:
        metrics["mean_top_k"] = float(
            sum(metrics[f"top_{k}"] for k in top_k) / len(top_k))
    metrics["n_scored"] = float(len(scores))
    return metrics


def auc_top_k(scores: Sequence[float], budget: int, k: int = 10,
              freq_log: int = DEFAULT_FREQ_LOG) -> float:
    """
    Computes the PMO-style AUC of the running top-``k`` mean.

    See the module docstring for the definition and for why the divisor is the
    budget rather than the number of calls made.

    Args:
        scores (Sequence[float]): Scores in **oracle call order**. Order is
            load-bearing: this is a curve over time, so passing a sorted list
            would silently produce a meaningless number.
        budget (int): The run's full oracle-call budget, the divisor.
        k (int): The ``k`` of the running top-``k`` mean. Defaults to 10, PMO's.
        freq_log (int): Block width in calls. Defaults to 100, PMO's.

    Returns:
        float: The AUC, in [0, 1] when the scores are. 0.0 when no call was made.

    Raises:
        ValueError: If ``budget`` or ``freq_log`` is not positive.
    """
    if budget < 1:
        raise ValueError(f"budget must be positive, got {budget}.")
    if freq_log < 1:
        raise ValueError(f"freq_log must be positive, got {freq_log}.")
    if not scores:
        return 0.0

    n = len(scores)
    if n > budget:  # pragma: no cover - the budgeted oracle makes this impossible
        logger.warning(
            "benchmarks: %d scores for a budget of %d; the AUC divisor is the "
            "score count instead, but the budget accounting is wrong.", n, budget)
        budget = n

    area = 0.0
    position = 0
    while position < n:
        width = min(freq_log, n - position)
        position += width
        area += top_k_mean(scores[:position], k) * width
    return float(area / budget)


def suggested_freq_log(budget: int,
                       default: int = DEFAULT_FREQ_LOG,
                       min_blocks: int = 20) -> int:
    """
    Picks an AUC block width that resolves the curve on a short run.

    PMO's ``freq_log=100`` assumes a 10,000-call budget, where it gives 100
    points. On a 300-call smoke run it gives three, which describes nothing. This
    keeps the default whenever it yields at least ``min_blocks`` points and
    otherwise shrinks it.

    An AUC computed at a different ``freq_log`` is **not** strictly comparable to
    one computed at 100, which is why the harness records the value it used
    alongside the number.

    Args:
        budget (int): The run's budget.
        default (int): The preferred block width.
        min_blocks (int): The fewest blocks considered informative.

    Returns:
        int: A block width of at least 1.
    """
    if budget >= default * min_blocks:
        return default
    return max(1, budget // min_blocks)


def trajectory(scores: Sequence[float], k: int = 10,
               freq_log: int = DEFAULT_FREQ_LOG,
               ) -> List[Tuple[int, float, float]]:
    """
    Returns the sampled optimisation curve the AUC integrates.

    Keeping the curve, not just its integral, is what lets a reader see
    *where* a run stalled -- a plateau at call 400 and a plateau at call 9,000
    give similar AUCs for very different reasons.

    Args:
        scores (Sequence[float]): Scores in oracle call order.
        k (int): The ``k`` of the running top-``k`` mean.
        freq_log (int): Sampling interval in calls.

    Returns:
        List[Tuple[int, float, float]]: ``(calls, best_so_far, top_k_mean)`` at
            the end of each block, with a final entry at the last call whatever
            the block boundary.
    """
    points: List[Tuple[int, float, float]] = []
    position = 0
    n = len(scores)
    while position < n:
        position = min(position + freq_log, n)
        window = scores[:position]
        points.append((position, float(max(window)), top_k_mean(window, k)))
    return points
