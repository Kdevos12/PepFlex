# -*- coding: utf-8 -*-

"""
Tests for the operator contract in ``pepflex.core.operators``.

This is the public extension point the molecule module builds against, so the
contract is pinned here: the signatures, the list return (empty allowed) and the
registry behaviour.
"""

import inspect

import numpy as np
import pytest

from pepflex.core import Crossover, Individual, Mutator, Operator, OperatorRegistry
from pepflex.core.operators import OPERATOR_REGISTRY
from pepflex.peptide import Peptide


class _NoopMutator(Mutator):
    """A mutator that always fails, to prove an empty result is ordinary."""

    name = "noop"

    def __call__(self, individual, rng, **params):
        """
        Returns no children at all.

        Args:
            individual (Individual): The parent, untouched.
            rng (numpy.random.Generator): Unused.
            **params: Unused.

        Returns:
            list: Always empty.
        """
        return []


class _DuplicatingMutator(Mutator):
    """A mutator returning two children, to prove 0..n is supported."""

    name = "duplicate"

    def __call__(self, individual, rng, **params):
        """
        Returns two copies of the parent's state.

        Args:
            individual (Individual): The parent.
            rng (numpy.random.Generator): Used to pick the number of copies.
            **params: Unused.

        Returns:
            list: Two new individuals.
        """
        state = individual.get_state()
        return [type(individual).from_state(state) for _ in range(2)]


class _HalvingCrossover(Crossover):
    """A crossover producing one child from the two parents' halves."""

    name = "halving"

    def __call__(self, parent_a, parent_b, rng, **params):
        """
        Joins the first half of A with the second half of B.

        Args:
            parent_a (Individual): The first parent.
            parent_b (Individual): The second parent.
            rng (numpy.random.Generator): Unused.
            **params: Unused.

        Returns:
            list: A single child.
        """
        a, b = parent_a.get_state(), parent_b.get_state()
        return [type(parent_a).from_state(a[:len(a) // 2] + b[len(b) // 2:])]


def test_abstract_operators_cannot_be_instantiated():
    """Mutator and Crossover are contracts, not usable classes."""
    with pytest.raises(TypeError):
        Mutator()
    with pytest.raises(TypeError):
        Crossover()


def test_mutator_signature_is_pinned():
    """The mutation signature other modules implement must not drift."""
    params = list(inspect.signature(Mutator.__call__).parameters)
    assert params == ["self", "individual", "rng", "params"]


def test_crossover_signature_is_pinned():
    """The crossover signature other modules implement must not drift."""
    params = list(inspect.signature(Crossover.__call__).parameters)
    assert params == ["self", "parent_a", "parent_b", "rng", "params"]


def test_operators_are_operators():
    """Both ABCs share the common Operator base."""
    assert issubclass(Mutator, Operator)
    assert issubclass(Crossover, Operator)


def test_an_empty_result_is_an_ordinary_outcome(peptide):
    """A failing operator returns an empty list rather than raising."""
    result = _NoopMutator()(peptide, np.random.default_rng(0))
    assert result == []
    assert isinstance(result, list)


def test_a_mutator_may_return_several_children(peptide):
    """0..n children must be supported, not just one."""
    children = _DuplicatingMutator()(peptide, np.random.default_rng(0))
    assert len(children) == 2
    assert all(isinstance(child, Peptide) for child in children)
    assert all(child.individual_id != peptide.individual_id for child in children)


def test_a_crossover_returns_a_list(peptide, gly):
    """A crossover's result is a list, whatever its length."""
    other = Peptide(smiles_sequence=[gly] * 4)
    children = _HalvingCrossover()(peptide, other, np.random.default_rng(0))
    assert isinstance(children, list)
    assert len(children) == 1
    assert isinstance(children[0], Individual)


def test_operator_name_defaults_to_the_class_name():
    """An operator without an explicit name falls back sensibly."""
    class _Anonymous(Mutator):
        def __call__(self, individual, rng, **params):
            """
            Returns nothing.

            Args:
                individual (Individual): Unused.
                rng (numpy.random.Generator): Unused.
                **params: Unused.

            Returns:
                list: Always empty.
            """
            return []

    assert _Anonymous().name == "_Anonymous"
    assert _Anonymous(name="explicit").name == "explicit"
    assert _NoopMutator().name == "noop"


# --- Registry --------------------------------------------------------------


def test_registry_register_and_get():
    """An operator is retrievable under the name it was registered with."""
    registry = OperatorRegistry("test")
    operator = _NoopMutator()
    assert registry.register("noop", operator) is operator
    assert registry.get("noop") is operator
    assert "noop" in registry
    assert len(registry) == 1
    assert registry.names() == ["noop"]


def test_registry_refuses_duplicates_unless_told_otherwise():
    """Re-registering a name must be deliberate."""
    registry = OperatorRegistry("test")
    registry.register("noop", _NoopMutator())
    with pytest.raises(KeyError):
        registry.register("noop", _NoopMutator())
    replacement = _NoopMutator()
    registry.register("noop", replacement, overwrite=True)
    assert registry.get("noop") is replacement


def test_registry_refuses_non_callables():
    """Only callables can be operators."""
    with pytest.raises(TypeError):
        OperatorRegistry("test").register("bad", "not callable")


def test_registry_unknown_name_raises_with_a_helpful_message():
    """The error must list what is available."""
    registry = OperatorRegistry("test")
    registry.register("noop", _NoopMutator())
    with pytest.raises(KeyError) as excinfo:
        registry.get("missing")
    assert "noop" in str(excinfo.value)


def test_registry_unregister():
    """Removal works and a second removal raises."""
    registry = OperatorRegistry("test")
    registry.register("noop", _NoopMutator())
    registry.unregister("noop")
    assert "noop" not in registry
    with pytest.raises(KeyError):
        registry.unregister("noop")


def test_registry_resolve_accepts_names_and_callables():
    """Resolution mirrors add_mutation_rule: a string or a callable."""
    registry = OperatorRegistry("test")
    operator = _NoopMutator()
    registry.register("noop", operator)

    assert registry.resolve("noop") is operator
    assert registry.resolve(operator) is operator

    def plain(individual, rng, **params):
        """
        A bare callable operator.

        Args:
            individual (Individual): Unused.
            rng (numpy.random.Generator): Unused.
            **params: Unused.

        Returns:
            list: Always empty.
        """
        return []

    assert registry.resolve(plain) is plain
    with pytest.raises(TypeError):
        registry.resolve(42)
    with pytest.raises(KeyError):
        registry.resolve("missing")


def test_default_registry_exists_and_is_shared():
    """The process-wide registry is importable from both paths."""
    from pepflex import OPERATOR_REGISTRY as from_package
    assert from_package is OPERATOR_REGISTRY
    assert isinstance(OPERATOR_REGISTRY, OperatorRegistry)


# --- The shared apply_mutations adapter -------------------------------------
#
# RoundProcessor._execute_mutation_step drives a mutation step by calling
# mutator.apply_mutations(state) -> state. That adapter lives on Mutator itself,
# defined in terms of the subclass's __call__, so every operator class in every
# family can be dropped into a round pipeline directly.


class _AppendingMutator(Mutator):
    """A mutator whose single child has a state different from its parent's."""

    name = "append"

    def __call__(self, individual, rng, **params):
        """
        Returns one child carrying an extra residue.

        Args:
            individual (Individual): The parent, read-only.
            rng (numpy.random.Generator): Unused.
            **params: Unused.

        Returns:
            list: A single child.
        """
        state = list(individual.get_state())
        return [type(individual).from_state(state + state[-1:])]


def test_apply_mutations_signature_is_pinned():
    """The adapter the round processor calls takes a bare state and nothing else."""
    assert list(inspect.signature(Mutator.apply_mutations).parameters) == ["self", "state"]


def test_apply_mutations_is_state_in_state_out(tripeptide_smiles):
    """The adapter returns the first child's state, not an Individual."""
    mutator = _AppendingMutator(individual_cls=Peptide)
    state = list(tripeptide_smiles)
    result = mutator.apply_mutations(state)
    assert not isinstance(result, Individual)
    assert result == state + state[-1:]
    assert state == list(tripeptide_smiles), "the input state was mutated in place"


def test_apply_mutations_returns_the_input_unchanged_on_failure(tripeptide_smiles):
    """
    An operator yielding nothing must be a no-op, not an exception nor None.

    ``_execute_mutation_step`` compares the state before and after and only
    builds a new individual when it changed, so the failure path has to return
    the very object it was given.
    """
    state = list(tripeptide_smiles)
    result = _NoopMutator(individual_cls=Peptide).apply_mutations(state)
    assert result is state


def test_apply_mutations_uses_the_instance_rng_when_given():
    """The generator passed at construction is the one handed to __call__."""
    seen = []

    class _RecordingMutator(Mutator):
        def __call__(self, individual, rng, **params):
            """
            Records the generator it was handed and returns nothing.

            Args:
                individual (Individual): Unused.
                rng (numpy.random.Generator): Recorded.
                **params: Unused.

            Returns:
                list: Always empty.
            """
            seen.append(rng)
            return []

    generator = np.random.default_rng(3)
    _RecordingMutator(individual_cls=Peptide, rng=generator).apply_mutations(["C"])
    assert seen == [generator]

    _RecordingMutator(individual_cls=Peptide).apply_mutations(["C"])
    assert isinstance(seen[1], np.random.Generator)


def test_apply_mutations_without_an_individual_class_is_an_actionable_error():
    """``core`` is chemistry-agnostic: a domain class must be supplied."""
    assert Mutator.individual_cls is None
    with pytest.raises(NotImplementedError, match="individual_cls"):
        _NoopMutator().apply_mutations(["C"])


def test_individual_cls_is_overridable_per_instance_and_per_subclass():
    """Either route supplies the domain class the base must not import."""
    class _PeptideNoop(_NoopMutator):
        individual_cls = Peptide

    assert _PeptideNoop().individual_cls is Peptide
    assert _NoopMutator(individual_cls=Peptide).individual_cls is Peptide
    assert _NoopMutator().individual_cls is None


# --- Idempotent registration ------------------------------------------------


def test_register_idempotent_accepts_an_equivalent_repeat():
    """Re-registering the same operator (a module reload) is a no-op."""
    registry = OperatorRegistry("test")
    first = _NoopMutator()
    registry.register_idempotent("noop", first)
    assert registry.register_idempotent("noop", _NoopMutator()) is first
    assert registry.get("noop") is first
    assert len(registry) == 1


def test_register_idempotent_raises_on_a_genuine_clash():
    """A different operator under a used key is a programming error."""
    registry = OperatorRegistry("test")
    registry.register_idempotent("shared", _NoopMutator(name="shared"))
    with pytest.raises(KeyError) as excinfo:
        registry.register_idempotent("shared", _DuplicatingMutator(name="shared"))
    assert "overwrite=True" in str(excinfo.value)
    assert isinstance(registry.get("shared"), _NoopMutator)


def test_register_idempotent_distinguishes_wrapped_functions():
    """Two wrappers of the same class around different functions still clash."""
    class _Wrapping(Mutator):
        def __init__(self, function, name):
            """
            Wraps a state-level function, the way the family wrappers do.

            Args:
                function (Callable): The wrapped function.
                name (str): The registry key.
            """
            super().__init__(name=name)
            self.function = function

        def __call__(self, individual, rng, **params):
            """
            Returns nothing.

            Args:
                individual (Individual): Unused.
                rng (numpy.random.Generator): Unused.
                **params: Unused.

            Returns:
                list: Always empty.
            """
            return []

    def first(state, rng, **params):
        """
        A state-level stand-in.

        Args:
            state: Unused.
            rng (numpy.random.Generator): Unused.
            **params: Unused.

        Returns:
            list: Always empty.
        """
        return []

    def second(state, rng, **params):
        """
        A different state-level stand-in.

        Args:
            state: Unused.
            rng (numpy.random.Generator): Unused.
            **params: Unused.

        Returns:
            list: Always empty.
        """
        return []

    registry = OperatorRegistry("test")
    registry.register_idempotent("wrapped", _Wrapping(first, "wrapped"))
    registry.register_idempotent("wrapped", _Wrapping(first, "wrapped"))
    with pytest.raises(KeyError):
        registry.register_idempotent("wrapped", _Wrapping(second, "wrapped"))
