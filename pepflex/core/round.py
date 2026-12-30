# -*- coding: utf-8 -*-

"""
Round orchestration.

``RoundProcessor`` runs one evolutionary round: mutation, crossover,
evaluation, replenishment and truncation, in the order and with the repetitions
the user configures. It never touches chemistry: it manipulates opaque
``Individual`` objects through the small state protocol declared on the base
class, and calls user-supplied callables for everything else.
"""

import copy
import logging
from datetime import datetime
from typing import Callable, Hashable, List, Optional, Tuple

import numpy as np
import pandas as pd

from .checkpoint import describe_callable, load_checkpoint, save_checkpoint
from .diversity import apply_diversity_quota, count_distinct_keys, state_key
from .evaluator import Evaluator
from .individual import Individual
from .operators import Operator
from .pool import PoolManager

logger = logging.getLogger(__name__)

__all__ = ["RoundProcessor"]


def _crossover_operator_name(crossover_function: Callable) -> str:
    """
    Names the operator that a crossover child should record as its maker.

    ``_execute_mutation_step`` and ``_execute_elitist_mutation_step`` both have
    an operator *object* to name, and record ``mutator.__class__.__name__``. A
    crossover step is configured with a plain state-level callable --
    ``crossover_function``, or ``type(parent).default_crossover`` -- so there is
    frequently no object to ask, which is why the step used to record nothing at
    all and why :func:`pepflex.core.provenance.operator_attribution` then
    reported a hard-working crossover operator as idle.

    One convention, in four cases:

    * a callable carrying an explicit ``operator_name`` attribute is named by
      it. This is the hook an adapter uses to say what it stands for: the
      configuration layer wraps a registered ``Crossover`` in a state-level
      closure, and without this the record would name the closure instead of
      the operator;
    * an :class:`~pepflex.core.operators.Operator` instance, or a bound method
      of one, is named by its class, exactly as the mutation steps name theirs;
    * a plain function whose qualified name is a bare identifier is named by
      that identifier -- ``graph_crossover`` -- which is also its
      :data:`~pepflex.core.operators.OPERATOR_REGISTRY` key, so the name a
      configuration writes and the name provenance records are the same string;
    * anything else -- a lambda, a ``functools.partial``, a method such as
      ``Molecule.default_crossover`` whose bare name would be ambiguous between
      individual classes -- falls back to
      :func:`pepflex.core.checkpoint.describe_callable`, the fingerprint
      convention already used to describe a callable stably across processes.

    Args:
        crossover_function (Callable): The callable the step is about to apply.

    Returns:
        str: The operator name to record. Never empty: an unnameable callable
            still gets ``describe_callable``'s answer, because recording
            *something* is what keeps the operator out of the idle report.
    """
    declared = getattr(crossover_function, "operator_name", None)
    if isinstance(declared, str) and declared:
        return declared
    owner = getattr(crossover_function, "__self__", None)
    for candidate in (crossover_function, owner):
        if isinstance(candidate, Operator):
            return type(candidate).__name__
    qualname = getattr(crossover_function, "__qualname__", "") or ""
    if qualname and "." not in qualname and "<" not in qualname:
        return qualname
    if isinstance(owner, type):
        # A classmethod such as ``Molecule.default_crossover``: its ``__self__``
        # is the class, so describe_callable reads the *metaclass* module and
        # answers "abc.Molecule.default_crossover". The class's own module is
        # what was meant, and checkpoint.py is not this change's to alter.
        return f"{owner.__module__}.{qualname}"
    return describe_callable(crossover_function)


class RoundProcessor:
    """
    Orchestrates a single round of evolution.

    Applies a sequence of mutation, crossover, evaluation, replenishment and
    truncation steps as defined by its pipeline.

    Attributes:
        round_pipeline (list): The configured steps, in order.
        generation_function (Optional[Callable]): Function used to create new
            individuals during replenishment.
        rng (numpy.random.Generator): The random number generator used for every
            stochastic choice made by this processor.
        round_counter (int): How many rounds this processor has run. Saved in a
            checkpoint and restored on resume, so a resumed run keeps counting
            from where it stopped instead of starting again at round 1.
        round_logs (list): The per-step log rows of every round run so far, in
            order, as plain dictionaries. ``run_round`` returns the current
            round's rows as a DataFrame and appends them here, so the cumulative
            history of a long run survives a checkpoint.
    """

    def __init__(self, rng: Optional[np.random.Generator] = None):
        """
        Initializes an empty round processor.

        Args:
            rng (Optional[numpy.random.Generator]): The random number generator
                used for every stochastic choice (which parents are sampled, the
                shuffle used for score-less truncation). Defaults to
                ``numpy.random.default_rng()``. Pass a seeded generator to make
                a run reproducible.
        """
        self.round_pipeline: List[dict] = []
        self.generation_function: Optional[Callable] = None
        self.rng: np.random.Generator = rng if rng is not None else np.random.default_rng()
        self._last_selection_scores: Optional[List[float]] = None
        self.round_counter: int = 0
        self.round_logs: List[dict] = []

    def add_pipeline_step(self, step_type: str, step_function: Callable, name: str, **params) -> None:
        """
        Adds a step to the round processing pipeline.

        Args:
            step_type (str): The type of step ('mutation', 'crossover',
                'evaluation', 'replenishment', 'truncation', 'custom').
            step_function (Callable): The function to execute for this step. Its
                signature depends on ``step_type``.
            name (str): A descriptive name for the step.
            **params: Parameters specific to the ``step_function``.

        Raises:
            TypeError: If ``step_function`` is not callable.
        """
        if not callable(step_function):
            raise TypeError("step_function must be a callable.")
        self.round_pipeline.append({
            'type': step_type,
            'function': step_function,
            'name': name,
            'params': params,
        })
        logger.info("Pipeline step '%s' (%s) added.", name, step_type)

    def set_generation_function(self, gen_func: Callable[[int], List[Individual]]) -> None:
        """
        Sets the function used to create new individuals when the pool is too small.

        Args:
            gen_func (Callable[[int], List[Individual]]): A function that takes
                the number of individuals to generate and returns that many new
                individuals.

        Raises:
            TypeError: If the generation function is not callable.
        """
        if not callable(gen_func):
            raise TypeError("Generation function must be a callable.")
        self.generation_function = gen_func
        logger.info("Generation function set for pool replenishment.")

    def _execute_mutation_step(self, individuals: List[Individual], mutator,
                               probability_of_application: float) -> List[Individual]:
        """
        Applies a mutator to each individual with a given probability.

        Chemistry-agnostic: the state is read with ``get_state``, handed to the
        mutator, and written back with ``set_state`` only if it actually changed.

        Args:
            individuals (List[Individual]): The individuals to process.
            mutator: Any object exposing ``apply_mutations(state) -> state``.
            probability_of_application (float): Probability, per individual, that
                the mutator is applied at all.

        Returns:
            List[Individual]: The resulting individuals, mutated ones replaced by
                new objects and unchanged ones passed through untouched.
        """
        mutated_individuals: List[Individual] = []
        for individual in individuals:
            if self.rng.random() < probability_of_application:
                original_state = individual.get_state()
                mutated_state = mutator.apply_mutations(original_state)

                if original_state != mutated_state:
                    new_individual = copy.deepcopy(individual)
                    new_individual.set_state(mutated_state)
                    new_individual.add_history_entry("round_mutation", {
                        "mutator_applied": mutator.__class__.__name__,
                        "parent_id": individual.individual_id,
                    })
                    mutated_individuals.append(new_individual)
                else:
                    mutated_individuals.append(individual)
            else:
                mutated_individuals.append(individual)
        return mutated_individuals

    def _execute_elitist_mutation_step(self, individuals: List[Individual], mutator,
                                       probability_of_application: float) -> List[Individual]:
        """
        Applies a mutator to each individual, keeping the parents in the pool.

        This is the elitist counterpart of :meth:`_execute_mutation_step`. That
        step *replaces* a parent with its mutant, which is the right behaviour
        for a peptide sequence but destructive in a molecular run: the best
        structure found so far is discarded the moment it is mutated, so the
        best score can fall from one generation to the next. Here a mutation can
        only ever *add* information: the parent stays, the child is appended
        next to it, and the evaluation and truncation steps decide which of the
        two survives.

        Configuration is identical to the non-elitist step -- same
        ``step_type='mutation'``, same ``mutator=``, same
        ``probability_of_application=`` -- so switching is a one-line change::

            processor.add_pipeline_step(
                'mutation', processor._execute_elitist_mutation_step, 'Mutate',
                mutator=GraphMutator(graph_mutate, rng=rng),
                probability_of_application=0.9)

        Chemistry-agnostic: the state is read with ``get_state``, handed to the
        mutator, and a child is built from the returned state with
        ``from_state``, exactly as :meth:`_execute_crossover_step` builds its
        children. Any ``Mutator`` from any family (peptide, graph, scaffold,
        SELFIES, CReM) works, because every one of them carries the
        ``apply_mutations(state) -> state`` adapter.

        **Pool growth is the caller's business to bound.** This step roughly
        doubles the pool -- up to one child per parent -- so a round using it
        needs a truncation step after its evaluation, otherwise the pool grows
        without limit from round to round. A mutation that returns the state
        unchanged adds nothing, so an unproductive operator leaves the pool size
        alone rather than silently duplicating every individual in it.

        Args:
            individuals (List[Individual]): The individuals to process. They are
                neither mutated in place nor copied: the very same objects are
                returned, with the children appended.
            mutator: Any object exposing ``apply_mutations(state) -> state``.
            probability_of_application (float): Probability, per individual, that
                the mutator is applied at all.

        Returns:
            List[Individual]: Every parent, in its original order, with each
                child inserted directly after its parent. A child is a new
                individual with its own identifier, its lineage recorded both in
                ``history`` and in ``source_generation_params``.
        """
        individuals_after_mutation: List[Individual] = []
        num_children_generated = 0

        for individual in individuals:
            individuals_after_mutation.append(individual)

            if self.rng.random() >= probability_of_application:
                continue

            parent_state = individual.get_state()
            child_state = mutator.apply_mutations(parent_state)

            if child_state == parent_state:
                continue

            child = type(individual).from_state(child_state, source_generation_params={
                "type": "mutation",
                "parent_id": individual.individual_id,
                "mutator_applied": mutator.__class__.__name__,
            })
            child.add_history_entry("round_mutation", {
                "mutator_applied": mutator.__class__.__name__,
                "parent_id": individual.individual_id,
            })
            individuals_after_mutation.append(child)
            num_children_generated += 1

        logger.info("Elitist mutation step generated %d new children alongside "
                    "%d retained parents.", num_children_generated, len(individuals))
        return individuals_after_mutation

    def _execute_crossover_step(self, individuals: List[Individual], num_crossovers: int,
                                crossover_probability_per_pair: float,
                                crossover_function: Optional[Callable] = None) -> List[Individual]:
        """
        Recombines randomly sampled pairs of individuals.

        Chemistry-agnostic: children are built from the parents' states through
        ``default_crossover`` and ``from_state``, which the individual class
        supplies. An operator that yields no child is an ordinary outcome.

        Every child records **which operator made it**, under the ``operator``
        key of ``source_generation_params`` and of its ``crossover`` history
        entry, so that
        :func:`pepflex.core.provenance.operator_attribution` attributes it.
        Before that was recorded, a crossover that produced dozens of children
        per round was reported as *idle*, which is the worst thing an idleness
        report can say. :func:`_crossover_operator_name` decides the name and
        documents the convention.

        Args:
            individuals (List[Individual]): The current population.
            num_crossovers (int): How many pairs to attempt.
            crossover_probability_per_pair (float): Probability that a sampled
                pair actually produces children.
            crossover_function (Optional[Callable]): A function
                ``(state_a, state_b, rng) -> states`` overriding the individual
                class's ``default_crossover``.

        Returns:
            List[Individual]: The population with the new children appended.
        """
        individuals_after_crossover = list(individuals)
        num_children_generated = 0

        if len(individuals) < 2:
            logger.warning("Not enough individuals for crossover. Skipping.")
            return individuals_after_crossover

        available_parents = list(individuals)

        for _ in range(num_crossovers):
            if len(available_parents) < 2:
                logger.warning("Not enough individuals for crossover. "
                               "Skipping remaining crossover attempts.")
                break

            idx1, idx2 = self.rng.choice(len(available_parents), size=2, replace=False)
            parent1 = available_parents[int(idx1)]
            parent2 = available_parents[int(idx2)]

            if self.rng.random() < crossover_probability_per_pair:
                cross = crossover_function
                if cross is None:
                    cross = type(parent1).default_crossover
                try:
                    child_states = cross(parent1.get_state(), parent2.get_state(), self.rng)
                except Exception as e:
                    logger.error("Crossover failed between %s and %s: %s",
                                 parent1.individual_id[:8], parent2.individual_id[:8], e)
                    continue

                operator_applied = _crossover_operator_name(cross)
                source_params = {
                    "type": "crossover",
                    "operator": operator_applied,
                    "parent1_id": parent1.individual_id,
                    "parent2_id": parent2.individual_id,
                }
                for child_state in child_states:
                    child = type(parent1).from_state(
                        child_state, source_generation_params=dict(source_params))
                    child.add_history_entry("crossover", {
                        "operator": operator_applied,
                        "parents": [parent1.individual_id, parent2.individual_id]})
                    individuals_after_crossover.append(child)
                    num_children_generated += 1

        logger.info("Crossover step generated %d new children.", num_children_generated)
        return individuals_after_crossover

    def _execute_evaluation_step(self, individuals: List[Individual],
                                 evaluator_instance: Evaluator,
                                 round_identifier: Optional[str] = None
                                 ) -> Tuple[List[Individual], Optional[List[float]]]:
        """
        Executes the evaluation pipeline.

        Args:
            individuals (List[Individual]): The individuals to evaluate.
            evaluator_instance (Evaluator): The evaluator to run.
            round_identifier (Optional[str]): Identifier of the current round,
                forwarded to the evaluator for logging.

        Returns:
            Tuple[List[Individual], Optional[List[float]]]: The ranked
                individuals and their optional scores.
        """
        logger.debug("Executing evaluation step with Evaluator instance.")
        ranked, scores = evaluator_instance.evaluate(individuals, round_identifier)
        logger.info("Evaluation completed. %d individuals returned from ranker.", len(ranked))
        return ranked, scores

    def _execute_replenishment_step(self, individuals: List[Individual], target_size: int,
                                    gen_func: Optional[Callable]) -> List[Individual]:
        """
        Replenishes the pool up to a target size.

        Args:
            individuals (List[Individual]): The current population.
            target_size (int): The size the pool should reach.
            gen_func (Optional[Callable]): The generation function. If None the
                step is skipped with a warning.

        Returns:
            List[Individual]: The population, extended with freshly generated
                individuals if it was below the target size.
        """
        if gen_func is None:
            logger.warning("Generation function not set for replenishment. Skipping.")
            return individuals

        current_size = len(individuals)
        if current_size < target_size:
            num_to_generate = target_size - current_size
            logger.info("Replenishing pool. Generating %d new individuals.", num_to_generate)
            new_individuals = gen_func(num_to_generate)
            for individual in new_individuals:
                individual.source_generation_params['reason'] = 'replenishment'
                individual.add_history_entry("replenishment_generation", {"count": 1})
            individuals.extend(new_individuals)
        return individuals

    def _execute_truncation_step(self, individuals: List[Individual], max_size: int,
                                 scores: Optional[List[float]],
                                 elite_size: int = 0,
                                 diversity_quota: int = 0,
                                 diversity_key: Optional[Callable[[Individual], Hashable]] = None,
                                 diversity_backfill: str = "score") -> List[Individual]:
        """
        Truncates the pool down to a maximum size.

        Sorting by score and keeping the top ``max_size`` is correct only while
        ``scores`` still lines up with the population. When the two disagree --
        a ranker that returned a different number of individuals than scores, an
        operator inserted after the evaluation step, or no evaluation step at
        all -- this step falls back to a **random** cull, which is how a good
        individual is lost even when the mutation step is elitist.

        ``elite_size`` closes that hole: the given number of best individuals is
        retained unconditionally, before anything else is considered.

        * With **aligned scores**, the top ``elite_size`` are by construction
          already inside the top ``max_size``, so the result is the same as with
          ``elite_size=0``. The parameter costs nothing here; it is insurance
          for the other branch.
        * With **missing or misaligned scores**, the step no longer culls at
          random without regard for the best individuals. It logs a warning
          naming the mismatch, then keeps the first ``elite_size`` individuals
          **in their current list order** and fills the remaining slots at random
          from the rest. List order is the best proxy available: the evaluation
          step returns its population ranked best-first, and replenishment
          appends newcomers after it. This is a *degraded* mode, deliberately
          explicit rather than silent -- if the list is not ranked, the retained
          "elite" is merely the head of the list, which is why the warning is
          emitted every time.

        Diversity quotas
        ----------------

        Score-only truncation converges prematurely: after a handful of
        generations every survivor shares one core and the rest of the budget is
        spent exploring a single neighbourhood. ``diversity_quota`` caps how many
        individuals of one *diversity group* may survive, where the group is
        decided by ``diversity_key``, a callable ``individual -> hashable``. The
        molecular case is ``diversity_quota=2`` with
        ``pepflex.molecule.diversity_keys.scaffold_key``: at most two molecules
        per Bemis-Murcko scaffold. ``core`` itself knows no chemistry; the
        default key, :func:`pepflex.core.diversity.state_key`, groups by the
        evolvable state, so the out-of-the-box quota caps clones.

        The quota caps *how many* of a group survive, never *which*: within a
        group the best scores are kept, so the best representative of every group
        is taken before the second best of any group is considered.

        **Precedence: elites first, then quotas.** The top ``elite_size``
        individuals are retained unconditionally and are *exempt* from the
        quota -- they do not consume their group's allowance -- and the quota is
        then applied to everyone else for the remaining slots. ``elite_size`` is
        a guarantee about the best individuals; it would be pointless if a quota
        could override it.

        **Under-filled pools.** If every survivor shares one scaffold and the
        quota is 2, the quota alone can fill only 2 slots. Silently collapsing a
        pool of 100 to 2 is the nastier surprise, so by default
        (``diversity_backfill="score"``) the leftover slots are filled with the
        best remaining individuals regardless of group, the pool keeps its size,
        and a log line records that some groups ended above quota. Pass
        ``diversity_backfill="none"`` to make the quota a hard constraint and let
        the pool shrink, or ``"round_robin"`` to spread the excess evenly over
        the groups. See :data:`pepflex.core.diversity.BACKFILL_MODES`.

        With **misaligned scores** the quota still applies, ranking by list order
        -- the evaluation step leaves its population ranked best-first -- and the
        same warning as above is emitted.

        Retention is per-round: it looks only at the population handed to this
        call, and nothing is remembered across rounds.

        Args:
            individuals (List[Individual]): The current population.
            max_size (int): The maximum number of individuals to keep.
            scores (Optional[List[float]]): Scores aligned with ``individuals``.
                When available the best scores are kept; otherwise the survivors
                are drawn at random from this processor's generator.
            elite_size (int): How many top individuals to retain
                unconditionally. Defaults to 0, which reproduces the historical
                behaviour exactly, random fallback included. Values above
                ``max_size`` are clamped to ``max_size``, with a warning.
            diversity_quota (int): The maximum number of survivors per diversity
                group. Defaults to 0, which disables the quota and reproduces
                the historical behaviour byte for byte, random fallback
                included.
            diversity_key (Optional[Callable[[Individual], Hashable]]): The
                grouping function. Defaults to
                :func:`pepflex.core.diversity.state_key`. Only consulted when
                ``diversity_quota`` is 1 or more.
            diversity_backfill (str): How to fill the slots the quotas could not
                fill: ``"score"`` (default), ``"none"`` or ``"round_robin"``.

        Returns:
            List[Individual]: At most ``max_size`` individuals, ranked best
                first whenever scores were available. Fewer than ``max_size``
                only when the population was smaller or
                ``diversity_backfill="none"`` left the quota under-filled.

        Raises:
            ValueError: If ``diversity_backfill`` is not a known mode.
        """
        if len(individuals) <= max_size:
            return individuals

        logger.info("Truncating pool from %d to %d individuals.", len(individuals), max_size)
        scores_aligned = bool(scores) and len(scores) == len(individuals)
        quota_active = diversity_quota is not None and diversity_quota >= 1

        if quota_active:
            return self._truncate_with_diversity_quota(
                individuals, max_size, scores if scores_aligned else None, elite_size,
                diversity_quota, diversity_key, diversity_backfill)

        if elite_size <= 0:
            if scores_aligned:
                combined = sorted(zip(individuals, scores), key=lambda x: x[1], reverse=True)
                return [i for i, _ in combined[:max_size]]
            individuals = list(individuals)
            order = self.rng.permutation(len(individuals))
            return [individuals[int(i)] for i in order][:max_size]

        effective_elite = min(elite_size, max_size)
        if effective_elite < elite_size:
            logger.warning("elite_size=%d exceeds max_size=%d; retaining %d elites.",
                           elite_size, max_size, effective_elite)

        if scores_aligned:
            ranked = [i for i, _ in
                      sorted(zip(individuals, scores), key=lambda x: x[1], reverse=True)]
            return ranked[:max_size]

        logger.warning(
            "Truncation asked to retain %d elites but the scores do not line up "
            "with the population (%d scores for %d individuals). Falling back to "
            "list order for the elites -- the evaluation step returns its "
            "population ranked best-first -- and to a random draw for the "
            "remaining %d slots. Add or fix an evaluation step immediately "
            "before this truncation to make the retention score-based.",
            effective_elite, 0 if not scores else len(scores), len(individuals),
            max_size - effective_elite)

        elites = list(individuals)[:effective_elite]
        elite_ids = {individual.individual_id for individual in elites}
        remainder = [individual for individual in individuals
                     if individual.individual_id not in elite_ids]
        slots_left = max_size - len(elites)
        if slots_left > 0 and remainder:
            order = self.rng.permutation(len(remainder))
            elites = elites + [remainder[int(i)] for i in order][:slots_left]
        return elites

    def _truncate_with_diversity_quota(self, individuals: List[Individual], max_size: int,
                                       scores: Optional[List[float]], elite_size: int,
                                       diversity_quota: int,
                                       diversity_key: Optional[Callable[[Individual], Hashable]],
                                       diversity_backfill: str) -> List[Individual]:
        """
        Truncates with a per-group quota, elites first.

        Factored out of :meth:`_execute_truncation_step` so that the historical
        score-only and random paths stay exactly as they were: this method is
        reached only when ``diversity_quota >= 1``.

        When ``scores`` is None the population's list order is used as the
        ranking proxy -- the evaluation step returns its population ranked
        best-first -- and a warning is emitted, because that is a degraded mode
        exactly as it is for ``elite_size``. The quota is still honoured there:
        it is a structural constraint on the survivors, not a score-based one.

        Args:
            individuals (List[Individual]): The population, longer than
                ``max_size``.
            max_size (int): The maximum number of individuals to keep.
            scores (Optional[List[float]]): Scores aligned with ``individuals``,
                or None when they were missing or misaligned.
            elite_size (int): How many top individuals to retain unconditionally,
                exempt from the quota.
            diversity_quota (int): The maximum number of survivors per group.
            diversity_key (Optional[Callable]): The grouping function; defaults
                to :func:`pepflex.core.diversity.state_key`.
            diversity_backfill (str): One of
                :data:`pepflex.core.diversity.BACKFILL_MODES`.

        Returns:
            List[Individual]: The survivors, elites first and the rest ranked.
        """
        if scores is None:
            logger.warning(
                "Truncation with a diversity quota of %d was given no usable "
                "scores (%d individuals); ranking by list order instead, which "
                "is only correct if an evaluation step left the population "
                "ranked best-first. Add or fix an evaluation step immediately "
                "before this truncation.", diversity_quota, len(individuals))
            effective_scores = [float(-index) for index in range(len(individuals))]
        else:
            effective_scores = [float(score) for score in scores]

        effective_elite = min(max(elite_size, 0), max_size)
        if elite_size > max_size:
            logger.warning("elite_size=%d exceeds max_size=%d; retaining %d elites.",
                           elite_size, max_size, effective_elite)

        ranked_indices = sorted(range(len(individuals)),
                                key=lambda i: effective_scores[i], reverse=True)
        elite_indices = ranked_indices[:effective_elite]
        elites = [individuals[i] for i in elite_indices]

        remaining_slots = max_size - len(elites)
        if remaining_slots <= 0:
            return elites

        elite_positions = set(elite_indices)
        rest = [individuals[i] for i in range(len(individuals)) if i not in elite_positions]
        rest_scores = [effective_scores[i] for i in range(len(individuals))
                       if i not in elite_positions]

        key_function = diversity_key or state_key
        selected = apply_diversity_quota(
            rest, rest_scores, remaining_slots, diversity_quota,
            key_function=key_function, backfill=diversity_backfill)

        survivors = elites + selected
        logger.info(
            "Diversity-aware truncation kept %d individuals (%d elite, quota %d "
            "per group, backfill=%s): %d distinct group(s) survive, from %d in "
            "the %d-individual input.",
            len(survivors), len(elites), diversity_quota, diversity_backfill,
            count_distinct_keys(survivors, key_function),
            count_distinct_keys(individuals, key_function), len(individuals))
        return survivors

    @staticmethod
    def population_diversity(individuals: List[Individual],
                             diversity_key: Optional[Callable[[Individual], Hashable]] = None
                             ) -> int:
        """
        Counts the distinct diversity groups alive in a population.

        This is the number a diversity study reports per generation: with
        ``pepflex.molecule.diversity_keys.scaffold_key`` it is the count of
        distinct Bemis-Murcko frameworks still in the pool, the quantity that
        collapses towards 1 under score-only truncation.

        Args:
            individuals (List[Individual]): The population to measure.
            diversity_key (Optional[Callable[[Individual], Hashable]]): The
                grouping function. Defaults to
                :func:`pepflex.core.diversity.state_key`.

        Returns:
            int: The number of distinct groups.
        """
        return count_distinct_keys(individuals, diversity_key or state_key)

    def run_round(self, input_pool_manager: PoolManager,
                  round_name: str = "Evolution Round") -> Tuple[PoolManager, pd.DataFrame]:
        """
        Executes a complete evolutionary round based on the configured pipeline.

        Args:
            input_pool_manager (PoolManager): The pool manager of the (n-1) pool.
            round_name (str): Name of this round, used in logs and forwarded to
                the evaluator as the round identifier.

        Returns:
            Tuple[PoolManager, pd.DataFrame]: The resulting (n) pool and a
                DataFrame of this round's logs.
        """
        round_logs = []
        start_time = datetime.now()
        logger.info("Starting round '%s' (initial pool size: %d).",
                    round_name, input_pool_manager.get_pool_size())

        current_individuals = [copy.deepcopy(i) for i in input_pool_manager.get_all_individuals()]

        initial_round_size = len(current_individuals)
        round_logs.append({
            "round_name": round_name, "stage": "Initial", "timestamp": datetime.now().isoformat(),
            "pool_size_before": initial_round_size, "pool_size_after": initial_round_size,
            "details": "Starting round with input pool.",
        })

        self._last_selection_scores = None

        for i, step_config in enumerate(self.round_pipeline):
            step_type = step_config['type']
            step_function = step_config['function']
            step_name = step_config['name']
            step_params = step_config['params']

            logger.info("Executing step %d: '%s' (%s).", i + 1, step_name, step_type)
            pool_size_before_step = len(current_individuals)

            try:
                if step_type in ('mutation', 'crossover', 'custom'):
                    current_individuals = step_function(current_individuals, **step_params)
                elif step_type == 'evaluation':
                    current_individuals, self._last_selection_scores = step_function(
                        current_individuals, round_identifier=round_name, **step_params)
                elif step_type == 'replenishment':
                    current_individuals = step_function(
                        current_individuals, gen_func=self.generation_function, **step_params)
                elif step_type == 'truncation':
                    current_individuals = step_function(
                        current_individuals, scores=self._last_selection_scores, **step_params)
                else:
                    logger.warning("Unknown step type '%s'. Skipping.", step_type)

                pool_size_after_step = len(current_individuals)
                round_logs.append({
                    "round_name": round_name,
                    "stage": f"Step_{i+1}_{step_name}",
                    "timestamp": datetime.now().isoformat(),
                    "pool_size_before": pool_size_before_step,
                    "pool_size_after": pool_size_after_step,
                    "details": (f"Step '{step_name}' applied. "
                                f"{pool_size_before_step} -> {pool_size_after_step} individuals."),
                })
                logger.info("Pool size after '%s': %d", step_name, pool_size_after_step)

            except Exception as e:
                logger.error("Error executing step '%s': %s", step_name, e)
                round_logs.append({
                    "round_name": round_name,
                    "stage": f"Step_{i+1}_{step_name}_Error",
                    "timestamp": datetime.now().isoformat(),
                    "pool_size_before": pool_size_before_step,
                    "pool_size_after": pool_size_before_step,
                    "details": f"Error during step '{step_name}': {e}",
                })

        output_pool_manager = input_pool_manager.new_empty()
        for individual in current_individuals:
            output_pool_manager.add_individual(individual)

        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        round_logs.append({
            "round_name": round_name,
            "stage": "Round_End",
            "timestamp": end_time.isoformat(),
            "pool_size_before": output_pool_manager.get_pool_size(),
            "pool_size_after": output_pool_manager.get_pool_size(),
            "details": f"Round completed in {duration:.2f} seconds.",
        })

        self.round_counter += 1
        # The returned DataFrame keeps exactly its historical columns; the
        # cumulative copy carries an extra round_index so the logs of a long,
        # checkpointed run can be told apart once concatenated.
        self.round_logs.extend(dict(row, round_index=self.round_counter)
                               for row in round_logs)

        logger.info("Round '%s' completed (final pool size: %d).",
                    round_name, output_pool_manager.get_pool_size())
        return output_pool_manager, pd.DataFrame(round_logs)


    # --- Checkpointing -------------------------------------------------------

    def save_checkpoint(self, path: str, pool_manager: PoolManager, *,
                        pool_format: str = "json",
                        metadata: Optional[dict] = None) -> str:
        """
        Writes a resumable checkpoint of this run.

        Thin wrapper over :func:`pepflex.core.checkpoint.save_checkpoint`; see
        that module for the format and, importantly, for what a checkpoint does
        **not** restore. In short: the population, the generator state, the round
        counter, the last selection scores and the cumulative logs are saved; the
        pipeline is not, because it holds callables, and the user must rebuild it
        identically before resuming. A fingerprint of the pipeline is stored so
        that a mismatch is detected rather than silently resumed into.

        The pool is not held by the processor, so it must be passed in: give the
        pool as it stands after the last completed round::

            for index in range(200):
                pool, logs = processor.run_round(pool, round_name=f"R{index}")
                processor.save_checkpoint("study.ckpt", pool)

        Args:
            path (str): Directory to write the checkpoint into. An existing
                checkpoint there is overwritten, so the loop above keeps one
                rolling checkpoint rather than 200 of them.
            pool_manager (PoolManager): The current population.
            pool_format (str): 'json' (default, no extra dependency), 'csv' or
                'parquet'. Parquet needs ``pepflex[parquet]``; without it the
                pool is written as JSON and the fallback is logged, so
                checkpointing never fails for want of an extra.
            metadata (Optional[dict]): JSON-serializable extras to store, such as
                the study seed, returned untouched by :meth:`load_checkpoint`.

        Returns:
            str: Path of the manifest written.
        """
        return save_checkpoint(path, self, pool_manager, pool_format=pool_format,
                               metadata=metadata)

    def load_checkpoint(self, path: str, pool_manager: PoolManager, *,
                        on_mismatch: str = "raise",
                        individual_cls: Optional[type] = None) -> dict:
        """
        Restores a checkpoint into this processor and the given pool manager.

        Configure the pipeline **before** calling this: the stored pipeline
        fingerprint is checked against ``self.round_pipeline``, and by default a
        mismatch raises
        :class:`pepflex.core.checkpoint.PipelineMismatchError` without restoring
        anything.

        The generator is restored *in place*, so if the mutators and generators
        of the rebuilt pipeline share this processor's ``rng`` object -- as every
        PepFlex example does -- the entire run resumes on the original random
        sequence, and the resumed run is indistinguishable from an uninterrupted
        one.

        Args:
            path (str): The checkpoint directory.
            pool_manager (PoolManager): Manager to load the population into; its
                contents are replaced.
            on_mismatch (str): ``"raise"`` (default), ``"warn"`` or ``"ignore"``.
            individual_cls (Optional[type]): Class to rebuild individuals with.
                Defaults to the manager's own.

        Returns:
            dict: The checkpoint manifest, including the ``metadata`` passed to
                :meth:`save_checkpoint`.
        """
        return load_checkpoint(path, self, pool_manager, on_mismatch=on_mismatch,
                               individual_cls=individual_cls)

    def get_round_logs(self) -> pd.DataFrame:
        """
        Returns the cumulative round logs of this processor as a DataFrame.

        Args:
            None

        Returns:
            pd.DataFrame: Every log row of every round run so far, with an extra
                ``round_index`` column, empty if no round has run yet.
        """
        return pd.DataFrame(self.round_logs)


#: Historical name of ``RoundProcessor``, kept so that existing user code and
#: the published documentation keep working. It is a plain alias: the processor
#: carries no peptide-specific knowledge, which is exactly why the molecule
#: module can reuse it unchanged.
PoolRoundProcessor = RoundProcessor

__all__.append("PoolRoundProcessor")
