# -*- coding: utf-8 -*-

"""
Operator contracts for PepFlex.

This module defines the public extension point of the framework: the abstract
base classes every mutation and crossover operator must implement, and a simple
name-keyed registry so operators can be referenced by string from a
configuration file.

Two conventions are deliberate and must be respected by every implementation:

1. **Operators return a list, possibly empty.** Operator failure is a normal
   outcome, not an exception. A graph crossover routinely fails to produce a
   sanitizable product, or yields anywhere from 0 to 4 children; the framework
   therefore treats an empty list as an ordinary result and simply moves on.
   Raise only for programming errors (bad parameters, wrong types), never for
   "the chemistry did not work out".
2. **Randomness is explicit.** Every operator receives a
   ``numpy.random.Generator`` and must draw all of its random numbers from it.
   The global ``random`` module must not be used, because published results have
   to be reproducible from a single seed.
"""

import abc
import logging
from typing import Callable, Dict, List, Optional, Union

import numpy as np

from .individual import Individual

logger = logging.getLogger(__name__)

__all__ = ["Operator", "Mutator", "Crossover", "OperatorRegistry", "OPERATOR_REGISTRY"]


def _identity(obj: object) -> object:
    """
    Describes a class or function by qualified name, for reload-proof comparison.

    Args:
        obj (object): The object to describe, typically a class or a function.

    Returns:
        object: ``(module, qualname)`` for anything carrying a ``__qualname__``,
            and the object itself otherwise, so plain values still compare by
            equality.
    """
    qualname = getattr(obj, "__qualname__", None)
    if qualname is None:
        return obj
    return (getattr(obj, "__module__", None), qualname)


class Operator(abc.ABC):
    """
    Base class shared by all genetic operators.

    An operator is a callable object that takes one or more ``Individual``
    objects plus a random number generator and returns a list of new
    ``Individual`` objects. The common attribute is ``name``, used as the key
    under which the operator is registered and as the label written into the
    history of the individuals it produces.

    Attributes:
        name (str): The operator name. Defaults to the class name when the
            subclass does not override it.
    """

    name: str = ""

    def __init__(self, name: Optional[str] = None):
        """
        Initializes the operator.

        Args:
            name (Optional[str]): Name of this operator instance. If None, the
                class-level ``name`` attribute is used, falling back to the
                class name itself.
        """
        if name is not None:
            self.name = name
        elif not self.name:
            self.name = type(self).__name__

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


class Mutator(Operator):
    """
    Abstract base class for a mutation operator (one parent, 0..n children).

    Subclasses implement ``__call__``. The contract is intentionally permissive
    on the output side: returning an empty list means "this mutation did not
    apply or did not produce a valid product", which is an expected outcome for
    graph-based chemistry where sanitization failure rates of 30-60% are normal.

    Every mutator also exposes :meth:`apply_mutations`, the state-in/state-out
    adapter ``RoundProcessor._execute_mutation_step`` drives a mutation step
    with. It is implemented once, here, in terms of the subclass's own
    ``__call__``, so that *any* registered operator class can be dropped into a
    round pipeline directly, without being wrapped in another operator.

    Class Attributes:
        individual_cls (Optional[type]): The ``Individual`` subclass used to
            build the throwaway parent :meth:`apply_mutations` needs. ``core``
            stays chemistry-agnostic, so the base leaves this None and each
            domain family (peptide, molecule) sets it to its own class.

    Attributes:
        rng (Optional[numpy.random.Generator]): Generator used by
            :meth:`apply_mutations`, which the round processor calls without
            one. Pass a seeded generator to make a round reproducible.
    """

    #: Set by domain subclasses (``Molecule`` for every pepflex.molecule family).
    individual_cls: Optional[type] = None

    def __init__(self, name: Optional[str] = None,
                 individual_cls: Optional[type] = None,
                 rng: Optional[np.random.Generator] = None):
        """
        Initializes the mutator.

        Args:
            name (Optional[str]): Name of this operator instance. If None, the
                class-level ``name`` attribute is used.
            individual_cls (Optional[type]): Overrides the class-level
                ``individual_cls`` for this instance.
            rng (Optional[numpy.random.Generator]): Generator used only by
                :meth:`apply_mutations`. Defaults to None, in which case that
                method draws from a fresh ``numpy.random.default_rng()``.
        """
        super().__init__(name=name)
        if individual_cls is not None:
            self.individual_cls = individual_cls
        self.rng = rng

    def apply_mutations(self, state):
        """
        Adapts this operator to the round processor's mutation step.

        ``RoundProcessor._execute_mutation_step`` calls
        ``mutator.apply_mutations(state) -> state`` on a bare state and compares
        the result with its input, creating a new individual only when the state
        actually changed. A mutation that produced nothing must therefore be a
        no-op: this returns **the input object unchanged**, never None and never
        an exception.

        Exceptions are deliberately *not* swallowed: an empty result list is an
        ordinary chemistry failure, whereas a missing dependency or a missing
        required parameter is a programming or configuration error the caller must
        see.

        Args:
            state: The parent's evolvable state, in whatever form the
                individual class uses (a SMILES string for ``Molecule``).

        Returns:
            The first child's state, or ``state`` itself when the operator
            yielded no child.

        Raises:
            NotImplementedError: If no ``individual_cls`` was supplied, so the
                throwaway parent cannot be built.
        """
        individual_cls = self.individual_cls
        if individual_cls is None:
            raise NotImplementedError(
                f"Operator '{self.name}' cannot run as a round-pipeline mutation "
                "step: no individual_cls is set, so apply_mutations() cannot build "
                "a parent from a bare state. Pass individual_cls= to the "
                "constructor, or set it on the class."
            )
        rng = self.rng if self.rng is not None else np.random.default_rng()
        parent = individual_cls.from_state(state)
        children = self(parent, rng)
        if not children:
            return state
        return children[0].get_state()

    @abc.abstractmethod
    def __call__(self, individual: Individual, rng: np.random.Generator,
                 **params) -> List[Individual]:
        """
        Applies the mutation to a single individual.

        Args:
            individual (Individual): The parent individual. Implementations must
                treat it as read-only and return new objects rather than
                mutating it in place.
            rng (numpy.random.Generator): The random number generator to use for
                every stochastic choice. Implementations must not use the global
                ``random`` module.
            **params: Operator-specific parameters, forwarded verbatim from the
                caller's configuration.

        Returns:
            List[Individual]: The children produced, possibly empty. An empty
                list signals an ordinary, non-exceptional failure to mutate.
        """
        raise NotImplementedError


class Crossover(Operator):
    """
    Abstract base class for a crossover operator (two parents, 0..n children).

    Subclasses implement ``__call__``. As with ``Mutator``, an empty result list
    is an ordinary outcome: a ring crossover that cannot be recombined into a
    valid molecule simply yields nothing.
    """

    @abc.abstractmethod
    def __call__(self, parent_a: Individual, parent_b: Individual,
                 rng: np.random.Generator, **params) -> List[Individual]:
        """
        Recombines two parents into zero or more children.

        Args:
            parent_a (Individual): The first parent. Read-only.
            parent_b (Individual): The second parent. Read-only.
            rng (numpy.random.Generator): The random number generator to use for
                every stochastic choice. Implementations must not use the global
                ``random`` module.
            **params: Operator-specific parameters, forwarded verbatim from the
                caller's configuration.

        Returns:
            List[Individual]: The children produced, possibly empty. An empty
                list signals an ordinary, non-exceptional failure to recombine.
        """
        raise NotImplementedError


class OperatorRegistry:
    """
    A simple name-keyed registry of operators.

    It lets a pipeline refer to an operator by string from a configuration file,
    mirroring the way ``PeptideMutator.add_mutation_rule`` already accepts either
    a string naming a predefined rule or a callable implementing a custom one.

    Registered values may be ``Operator`` instances, ``Operator`` subclasses, or
    plain callables respecting the operator signature; ``resolve`` accepts a
    name or a callable and always gives back something callable.
    """

    def __init__(self, name: str = "operators"):
        """
        Initializes an empty registry.

        Args:
            name (str): A label for this registry, used in error messages.
        """
        self.name = name
        self._entries: Dict[str, Union[Operator, Callable]] = {}

    def register(self, key: str, operator: Union[Operator, Callable],
                 overwrite: bool = False) -> Union[Operator, Callable]:
        """
        Registers an operator under a name.

        Args:
            key (str): The name under which the operator is stored.
            operator (Union[Operator, Callable]): The operator to register. Must
                be callable (an ``Operator`` instance, an ``Operator`` subclass,
                or a bare function).
            overwrite (bool): If False, registering an already-used key raises.
                If True, the previous entry is replaced. Defaults to False.

        Returns:
            Union[Operator, Callable]: The operator that was registered, so the
                method can be used as a decorator.

        Raises:
            TypeError: If ``operator`` is not callable.
            KeyError: If ``key`` is already registered and ``overwrite`` is False.
        """
        if not callable(operator):
            raise TypeError(f"Operator registered under '{key}' must be callable.")
        if key in self._entries and not overwrite:
            raise KeyError(
                f"Operator '{key}' is already registered in '{self.name}'. "
                "Pass overwrite=True to replace it."
            )
        self._entries[key] = operator
        logger.debug("Registered operator '%s' in registry '%s'.", key, self.name)
        return operator

    def register_idempotent(self, key: str,
                            operator: Union[Operator, Callable]
                            ) -> Union[Operator, Callable]:
        """
        Registers an operator unless an equivalent one is already registered.

        The operator modules register their instances at import time, and a
        module may legitimately be imported twice (a notebook reload, a test
        that reimports the package). That repeat must be tolerated, but a
        *genuine* clash -- two different operators competing for one key -- is a
        programming error and must be loud rather than resolved silently in
        favour of whichever module was imported last. Use
        :meth:`register` with ``overwrite=True`` for the deliberate case.

        Two entries are considered equivalent when they are of the same class,
        carry the same ``name``, and wrap the same underlying state-level
        function (``function`` or ``state_function``, when present). Classes and
        functions are compared by qualified name rather than by identity,
        because ``importlib.reload`` rebinds both: a reload must stay a no-op,
        while a different operator under the same key must raise.

        Args:
            key (str): The name under which the operator is stored.
            operator (Union[Operator, Callable]): The operator to register.

        Returns:
            Union[Operator, Callable]: The operator now registered under
                ``key`` -- the pre-existing one when it was equivalent.

        Raises:
            TypeError: If ``operator`` is not callable.
            KeyError: If ``key`` is taken by a non-equivalent operator.
        """
        if key not in self._entries:
            return self.register(key, operator)

        existing = self._entries[key]
        if self._equivalent(existing, operator):
            logger.debug("Operator '%s' already registered in '%s'; keeping it.",
                         key, self.name)
            return existing

        raise KeyError(
            f"Operator '{key}' is already registered in '{self.name}' as "
            f"{existing!r}, which is not equivalent to {operator!r}. A duplicate "
            "registry key is a programming error; pass overwrite=True to "
            "register() if the replacement is deliberate."
        )

    @staticmethod
    def _equivalent(existing: Union[Operator, Callable],
                    operator: Union[Operator, Callable]) -> bool:
        """
        Reports whether two registry entries are the same operator.

        Args:
            existing (Union[Operator, Callable]): The entry already registered.
            operator (Union[Operator, Callable]): The entry being registered.

        Returns:
            bool: True when registering ``operator`` over ``existing`` is a
                harmless repeat rather than a clash.
        """
        if existing is operator:
            return True
        if _identity(type(existing)) != _identity(type(operator)):
            return False
        if getattr(existing, "name", None) != getattr(operator, "name", None):
            return False
        for attribute in ("function", "state_function"):
            if (_identity(getattr(existing, attribute, None))
                    != _identity(getattr(operator, attribute, None))):
                return False
        return True

    def unregister(self, key: str) -> None:
        """
        Removes an operator from the registry.

        Args:
            key (str): The name of the operator to remove.

        Raises:
            KeyError: If the name is not registered.
        """
        if key not in self._entries:
            raise KeyError(f"Operator '{key}' is not registered in '{self.name}'.")
        del self._entries[key]

    def get(self, key: str) -> Union[Operator, Callable]:
        """
        Retrieves an operator by name.

        Args:
            key (str): The registered name of the operator.

        Returns:
            Union[Operator, Callable]: The registered operator.

        Raises:
            KeyError: If the name is not registered.
        """
        if key not in self._entries:
            raise KeyError(
                f"Unknown operator '{key}' in registry '{self.name}'. "
                f"Available: {sorted(self._entries)}"
            )
        return self._entries[key]

    def resolve(self, operator: Union[str, Operator, Callable]) -> Union[Operator, Callable]:
        """
        Resolves either a registered name or an already-callable operator.

        This is the method pipelines should call, so that configuration may use
        a string while Python code may pass the object directly.

        Args:
            operator (Union[str, Operator, Callable]): A registered name, or any
                callable operator.

        Returns:
            Union[Operator, Callable]: The resolved callable operator.

        Raises:
            KeyError: If a string is given and is not registered.
            TypeError: If the argument is neither a string nor callable.
        """
        if isinstance(operator, str):
            return self.get(operator)
        if callable(operator):
            return operator
        raise TypeError(
            "Operator must be a registered name (str) or a callable, "
            f"got {type(operator).__name__}."
        )

    def names(self) -> List[str]:
        """
        Lists the registered operator names.

        Returns:
            List[str]: The sorted registered names.
        """
        return sorted(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def __repr__(self) -> str:
        return f"OperatorRegistry(name={self.name!r}, entries={self.names()})"


#: Process-wide default registry. Modules shipping operators (peptide, molecule)
#: register them here at import time so configuration files can name them.
OPERATOR_REGISTRY = OperatorRegistry("pepflex")
