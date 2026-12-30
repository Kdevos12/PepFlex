# -*- coding: utf-8 -*-

"""
The hard oracle-call budget, and the one decision that defines what a score means.

A goal-directed benchmark score is meaningless without the budget it was earned
under, because every one of these tasks is trivially solvable with unlimited
calls. The literature therefore fixes the budget, and the PMO convention --
**10,000 oracle calls** -- is what published tables compare at.

Does a cache hit consume budget?
--------------------------------

**No. A cache hit is free, and the budget counts distinct molecules scored.**
This is the single most consequential choice in this package, so here is the
reasoning rather than just the rule.

*Why free is the right answer.* The budget exists to model a real oracle --
a docking run, an assay, a trained predictor -- whose cost is paid per
*structure evaluated*. Asking the same structure twice costs a real campaign
nothing the second time, because the answer is written down. A deterministic
oracle re-queried on an identical molecule yields an identical number and
consumes no new information, so charging for it would measure the GA's memory
rather than its search. The reference implementations agree: PMO
(Gao et al., NeurIPS 2022) keeps a ``mol_buffer`` keyed by SMILES and defines
the consumed budget as the *size of that buffer*, and ``mol_ga``
(Tripp & Hernandez-Lobato) does the same with an InChIKey-keyed cache. A number
produced under "cache hits are free" is therefore the number that is
comparable; a number produced under "every lookup is charged" would be strictly
pessimistic by an amount that depends on how often the GA happens to regenerate
a structure, which is not a property anyone wants to measure.

*Why the cache must not be allowed to hide consumption anyway.* The risk the
rule creates is the opposite one: a cache layered above the oracle could make a
run look cheap while the oracle was in fact being hammered. This package closes
that by **counting at the oracle, not at the call site**.
:class:`BudgetedOracle` owns the deduplication itself -- it wraps the true
oracle, keeps its own ``history`` of every distinct structure it has scored, and
increments its counter *only* when it is about to invoke the wrapped function.
Therefore ``calls`` is, by construction, the number of times the real oracle
ran, and ``distinct_molecules`` is the number of structures ever asked about.
They are equal, and :mod:`tests.test_benchmarks` asserts that equality against
an independent counter wrapped *underneath* the budget.

PepFlex's own :class:`~pepflex.core.cache.ScoreCache` is still placed above the
budgeted oracle in a benchmark run, because exercising the real scoring path is
part of the point. It then absorbs most repeats before they reach the budget --
but it cannot *change* the budget, because anything it misses reaches a
:class:`BudgetedOracle` that has its own memory of what it already answered.
Remove the cache entirely and the reported budget consumption is identical; only
the wall clock moves. That is the property that makes the accounting
trustworthy, and :mod:`tests.test_benchmarks` asserts it directly by running
the same seed with and without a cache.

*What the key is.* Structures are deduplicated on the exact string handed to
the oracle. In a PepFlex run that string is
:attr:`~pepflex.molecule.molecule.Molecule.smiles`, which the ``Molecule``
constructor has already canonicalised, so string identity is structural
identity for everything a run produces. :class:`BudgetedOracle` does not
re-canonicalise: doing so would add an RDKit parse to every call for a
guarantee the ``Molecule`` class already gives, and would silently diverge from
PMO, which also keys on the SMILES it is given.

What happens at exhaustion
--------------------------

Raising from inside the oracle would abort a round half-scored and leave the
population in a state no metric could be computed from. Instead the oracle
**saturates**: once ``calls == budget``, any *new* structure is answered with
:data:`EXHAUSTED_SCORE` (0.0, the worst value every oracle here can take)
without invoking the wrapped function and without incrementing anything, and
``exhausted`` flips to True. Already-scored structures keep returning their
real score, so the surviving population stays correctly ranked. The harness
checks ``exhausted`` after each round and stops. The invariant that matters,
and that the tests assert, is ``calls <= budget`` **always**, and
``calls == budget`` for any run long enough to reach it.

References:
    Gao, W.; Fu, T.; Sun, J.; Coley, C. W. Sample Efficiency Matters: A
    Benchmark for Practical Molecular Optimization. *NeurIPS* 2022 -- the
    10,000-call convention and the unique-molecule accounting.

    Tripp, A.; Hernandez-Lobato, J. M. Genetic algorithms are strong baselines
    for molecule generation. arXiv:2310.09267 -- the InChIKey oracle cache.
"""

import logging
import time
from typing import Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_BUDGET",
    "EXHAUSTED_SCORE",
    "BudgetExhausted",
    "BudgetedOracle",
]

#: The PMO convention, and what published tables compare at.
DEFAULT_BUDGET = 10_000

#: What a budget-exhausted oracle answers for a structure it has never seen.
#: 0.0 is the floor of every oracle in :mod:`benchmarks.oracles`, so a candidate
#: that arrives after the budget is spent can never displace a real result.
EXHAUSTED_SCORE = 0.0


class BudgetExhausted(RuntimeError):
    """
    Raised only by :meth:`BudgetedOracle.require_budget`, never by scoring.

    Scoring saturates rather than raising, for the reason given in the module
    docstring. This exception exists for a caller that wants to assert the
    budget is intact before starting work.
    """


class BudgetedOracle:
    """
    An oracle with a hard call budget, its own dedup memory, and a call trace.

    Wraps ``(smiles) -> float`` and is itself ``(smiles) -> float``, so it drops
    straight into :func:`pepflex.core.scoring.scoring_step` as the
    ``score_function``.

    Attributes:
        budget (int): The maximum number of distinct structures that will ever
            be sent to the wrapped oracle.
        calls (int): How many times the wrapped oracle has actually been
            invoked. Never exceeds ``budget``.
        exhausted (bool): Set once a new structure has been refused.
        history (List[Tuple[str, float]]): Every distinct structure scored, in
            the order it was first scored, with its score. This *is* the
            trajectory: index ``i`` of this list is the state of knowledge after
            ``i + 1`` oracle calls, which is exactly what an AUC metric needs.
    """

    def __init__(self, oracle: Callable[[str], float],
                 budget: int = DEFAULT_BUDGET,
                 name: Optional[str] = None,
                 on_call: Optional[Callable[[int, str, float], None]] = None):
        """
        Initializes the budgeted wrapper.

        Args:
            oracle (Callable[[str], float]): The true oracle, called at most
                ``budget`` times.
            budget (int): The hard call budget. Must be at least 1.
            name (Optional[str]): A label for logs and for the result record.
                Defaults to the wrapped oracle's ``__name__``.
            on_call (Optional[Callable[[int, str, float], None]]): Called after
                every genuine oracle call with ``(call_index, smiles, score)``,
                where ``call_index`` is 1-based. For progress reporting on a
                long run; the harness uses it to log every thousandth call.

        Raises:
            TypeError: If ``oracle`` is not callable.
            ValueError: If ``budget`` is not a positive integer.
        """
        if not callable(oracle):
            raise TypeError("oracle must be callable.")
        if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
            raise ValueError(f"budget must be a positive integer, got {budget!r}.")

        self._oracle = oracle
        self.budget = budget
        self.name = name or getattr(oracle, "__name__", "oracle")
        self._on_call = on_call

        self.calls = 0
        self.exhausted = False
        self._scores: Dict[str, float] = {}
        self.history: List[Tuple[str, float]] = []
        self.repeat_queries = 0
        self.refused_queries = 0
        self._oracle_seconds = 0.0

    # -- accounting ---------------------------------------------------------

    @property
    def distinct_molecules(self) -> int:
        """
        Returns the number of distinct structures ever scored.

        Equal to :attr:`calls` by construction -- the wrapped oracle is invoked
        exactly once per distinct structure -- and reported separately so that
        the equality is something a result file states rather than assumes.

        Returns:
            int: The size of the dedup memory.
        """
        return len(self._scores)

    @property
    def remaining(self) -> int:
        """
        Returns how much budget is left.

        Returns:
            int: ``budget - calls``, never negative.
        """
        return max(0, self.budget - self.calls)

    @property
    def oracle_seconds(self) -> float:
        """
        Returns the wall-clock seconds spent inside the wrapped oracle.

        Separating this from total run time is what tells a user whether a
        benchmark is oracle-bound or operator-bound.

        Returns:
            float: Cumulative seconds.
        """
        return self._oracle_seconds

    def require_budget(self, n: int = 1) -> None:
        """
        Asserts that at least ``n`` calls remain.

        Args:
            n (int): How many calls the caller is about to need.

        Raises:
            BudgetExhausted: If fewer than ``n`` calls remain.
        """
        if self.remaining < n:
            raise BudgetExhausted(
                f"oracle {self.name!r}: {self.remaining} of {self.budget} "
                f"calls remain, {n} required.")

    # -- scoring ------------------------------------------------------------

    def __call__(self, smiles: str) -> float:
        """
        Scores one structure, consuming budget only for a structure never seen.

        Args:
            smiles (str): The structure. Expected to be canonical; see the
                module docstring on why it is not re-canonicalised here.

        Returns:
            float: The oracle's score, the remembered score for a repeat, or
                :data:`EXHAUSTED_SCORE` for a new structure once the budget is
                spent.
        """
        key = smiles
        remembered = self._scores.get(key)
        if remembered is not None:
            self.repeat_queries += 1
            return remembered

        if self.calls >= self.budget:
            if not self.exhausted:
                logger.info(
                    "benchmarks: oracle %r exhausted its budget of %d calls; "
                    "new structures now score %.1f and the run should stop.",
                    self.name, self.budget, EXHAUSTED_SCORE)
            self.exhausted = True
            self.refused_queries += 1
            return EXHAUSTED_SCORE

        started = time.perf_counter()
        score = float(self._oracle(key))
        self._oracle_seconds += time.perf_counter() - started

        self.calls += 1
        self._scores[key] = score
        self.history.append((key, score))

        if self._on_call is not None:
            self._on_call(self.calls, key, score)
        return score

    # -- inspection ---------------------------------------------------------

    def scores(self) -> List[float]:
        """
        Returns every score, in the order the oracle produced it.

        Returns:
            List[float]: One score per distinct structure scored.
        """
        return [score for _, score in self.history]

    def best(self, n: int = 1) -> List[Tuple[str, float]]:
        """
        Returns the best ``n`` structures scored so far.

        Args:
            n (int): How many to return.

        Returns:
            List[Tuple[str, float]]: ``(smiles, score)`` pairs, best first. Ties
                are broken by SMILES so the result is reproducible.
        """
        ordered = sorted(self.history, key=lambda pair: (-pair[1], pair[0]))
        return ordered[:n]

    def as_dict(self) -> Dict[str, object]:
        """
        Serializes the accounting for the result record.

        Returns:
            Dict[str, object]: Budget, consumption and the cache-independence
                evidence (repeat and refused query counts).
        """
        return {
            "oracle_name": self.name,
            "budget": self.budget,
            "calls": self.calls,
            "distinct_molecules": self.distinct_molecules,
            "remaining": self.remaining,
            "exhausted": self.exhausted,
            "repeat_queries": self.repeat_queries,
            "refused_queries": self.refused_queries,
            "oracle_seconds": round(self._oracle_seconds, 4),
        }

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return (f"BudgetedOracle(name={self.name!r}, calls={self.calls}/"
                f"{self.budget}, exhausted={self.exhausted})")
