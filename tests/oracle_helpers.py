# -*- coding: utf-8 -*-

"""
Module-level oracles and operator factories for the cache and parallel tests.

Everything a worker process must import lives here rather than inside a test
function, for the very reason the parallel tests exist: a callable defined
inside a test cannot be pickled, so a worker cannot see it. These are the
"do it this way" counterparts to the deliberately unpicklable callables the
error-message tests build inline.
"""

import numpy as np

from pepflex.core.individual import Individual
from pepflex.core.scoring import batch_native


class CountingOracle:
    """
    A row-wise oracle that records every input it was given.

    A counter, not a ``sleep``: the suite must stay fast, and "was the oracle
    called exactly once per distinct structure?" is a question about counts, not
    about seconds.

    Attributes:
        calls (list): Every input, in call order.
        scores (dict): Optional fixed score per input; anything absent is scored
            by :meth:`_default_score`.
    """

    def __init__(self, scores=None):
        """
        Initializes the oracle.

        Args:
            scores (Optional[dict]): Fixed scores keyed by input value.
        """
        self.calls = []
        self.scores = dict(scores or {})

    @staticmethod
    def _default_score(value):
        """
        Returns a deterministic score derived from the input.

        Args:
            value: The input, usually a SMILES string or a residue list.

        Returns:
            float: A stable pseudo-score, so a ranking is well defined without
                any chemistry.
        """
        text = "".join(value) if isinstance(value, (list, tuple)) else str(value)
        return float(sum(ord(character) for character in text) % 997) / 10.0

    @staticmethod
    def _lookup_key(value):
        """
        Returns a hashable form of an input, for the fixed-score table.

        Args:
            value: The input; a ``Peptide`` state is a list, which cannot index
                a dict.

        Returns:
            A hashable stand-in.
        """
        return tuple(value) if isinstance(value, list) else value

    def __call__(self, value):
        self.calls.append(value)
        return self.scores.get(self._lookup_key(value), self._default_score(value))

    @property
    def n_calls(self) -> int:
        """Returns how many times the oracle was called."""
        return len(self.calls)

    @property
    def distinct_inputs(self) -> set:
        """Returns the set of distinct inputs the oracle was given."""
        return {tuple(call) if isinstance(call, list) else call for call in self.calls}


class CountingBatchOracle(CountingOracle):
    """
    The batch-native counterpart of :class:`CountingOracle`.

    Scores every input to exactly the same value as the row-wise version, which
    is what makes "a batch step and a row-wise step give identical results" a
    meaningful assertion rather than a tautology. It additionally records the
    size of each batch, so a test can prove the batch really arrived as one
    call.

    Attributes:
        batch_sizes (list): The length of every batch received.
    """

    pepflex_batch_native = True

    def __init__(self, scores=None):
        super().__init__(scores=scores)
        self.batch_sizes = []

    def __call__(self, values):
        values = list(values)
        self.batch_sizes.append(len(values))
        self.calls.extend(values)
        return [self.scores.get(self._lookup_key(value), self._default_score(value))
                for value in values]

    @property
    def n_batches(self) -> int:
        """Returns how many batch calls were made."""
        return len(self.batch_sizes)


def length_oracle(value):
    """
    Scores an input by its length. Module level, so a worker can import it.

    Args:
        value: A string, or a sequence of strings.

    Returns:
        float: The length of the string, or the total length of the sequence.
    """
    if isinstance(value, (list, tuple)):
        return float(sum(len(item) for item in value))
    return float(len(value))


@batch_native
def length_oracle_batch(values):
    """
    The batch-native form of :func:`length_oracle`.

    Args:
        values (Sequence): All the inputs at once.

    Returns:
        list: One score per input, in order.
    """
    return [length_oracle(value) for value in values]


def ordinal_oracle(value):
    """
    Scores an input by the sum of its character codes. Module level for workers.

    Args:
        value: A string, or a sequence of strings.

    Returns:
        float: A deterministic score.
    """
    text = "".join(value) if isinstance(value, (list, tuple)) else str(value)
    return float(sum(ord(character) for character in text))


def failing_oracle(value):
    """
    Raises on every input, to exercise error handling.

    Args:
        value: Ignored.

    Raises:
        RuntimeError: Always.
    """
    raise RuntimeError(f"oracle refused {value!r}")


def identity(value):
    """
    Returns its argument unchanged. A picklable baseline for parallel_map.

    Args:
        value: Anything.

    Returns:
        The same object.
    """
    return value


def draw_from_seed(payload):
    """
    Returns the first draws of the stream derived from a child seed.

    This is the probe the "independent streams per worker" test needs: run it
    over spawned seed sequences and no two results may be equal.

    Args:
        payload (tuple): ``(position, child_seed)``.

    Returns:
        tuple: ``(position, list_of_three_floats)``.
    """
    position, child_seed = payload
    rng = np.random.default_rng(child_seed)
    return position, [float(rng.random()) for _ in range(3)]


class RecordingMutator:
    """
    A mutator whose "mutation" is a deterministic function of its own rng.

    It never touches chemistry, so the parallel operator tests exercise the
    plumbing -- seeding, ordering, pickling, child construction -- rather than
    RDKit. ``apply_mutations`` is the one method the round processor and
    :func:`pepflex.core.parallel.parallel_mutation_step` require.

    Attributes:
        rng (numpy.random.Generator): The generator handed to the factory.
    """

    def __init__(self, rng):
        """
        Initializes the mutator.

        Args:
            rng (numpy.random.Generator): This unit of work's own generator.
        """
        self.rng = rng

    def apply_mutations(self, state):
        """
        Appends a draw from this unit's own stream to the state.

        Args:
            state: A SMILES string or a list of residue SMILES.

        Returns:
            The mutated state, of the same type as the input.
        """
        token = f"{self.rng.integers(0, 10 ** 9)}"
        if isinstance(state, list):
            return list(state) + [token]
        return f"{state}|{token}"


def make_recording_mutator(rng):
    """
    Builds a :class:`RecordingMutator`. Module level, so a worker can import it.

    Args:
        rng (numpy.random.Generator): The unit's generator.

    Returns:
        RecordingMutator: The mutator.
    """
    return RecordingMutator(rng)


class NoOpMutator:
    """A mutator that never changes anything, so no child is ever created."""

    def __init__(self, rng):
        """
        Initializes the mutator.

        Args:
            rng (numpy.random.Generator): Unused; kept for the factory contract.
        """
        self.rng = rng

    def apply_mutations(self, state):
        """
        Returns the state unchanged.

        Args:
            state: The input state.

        Returns:
            The very same object.
        """
        return state


def make_noop_mutator(rng):
    """
    Builds a :class:`NoOpMutator`.

    Args:
        rng (numpy.random.Generator): The unit's generator.

    Returns:
        NoOpMutator: The mutator.
    """
    return NoOpMutator(rng)


class UnpicklableOracle:
    """
    An oracle holding something that cannot be pickled, such as a lock.

    This is the realistic version of the classic multiprocessing failure: not a
    lambda, but an object that captured a resource. The error message must name
    the cause rather than surfacing a reducer traceback.
    """

    def __init__(self):
        import threading

        self.lock = threading.Lock()

    def __call__(self, value):
        return float(len(value))


class StringIndividual(Individual):
    """
    An individual whose state is an arbitrary string.

    The parallel plumbing -- seeding, ordering, pickling, child construction --
    is chemistry-agnostic, and testing it against ``Molecule`` would mean every
    synthetic "mutation" had to produce a parseable SMILES or be silently
    canonicalized to the empty string. This subclass keeps those tests about the
    plumbing. It implements exactly the state protocol the round processor and
    :func:`pepflex.core.parallel.parallel_mutation_step` use.

    Attributes:
        text (str): The evolvable state.
    """

    ID_FIELD = "string_id"

    def __init__(self, text: str = "", **kwargs):
        """
        Initializes the individual.

        Args:
            text (str): The initial state.
            **kwargs: Generic ``Individual`` constructor arguments.
        """
        super().__init__(**kwargs)
        self.text = text

    def get_state(self) -> str:
        """Returns the state string."""
        return self.text

    def set_state(self, state: str) -> None:
        """
        Replaces the state string.

        Args:
            state (str): The new state.
        """
        self.text = state

    @classmethod
    def from_state(cls, state: str, **kwargs) -> "StringIndividual":
        """
        Builds a new individual from a bare state.

        Args:
            state (str): The state string.
            **kwargs: Generic constructor arguments.

        Returns:
            StringIndividual: The new individual.
        """
        return cls(text=state, **kwargs)

    def _state_dict(self):
        """Returns the serializable state fields."""
        return {"text": self.text}


def make_graph_mutator(rng):
    """
    Builds a real RDKit-backed Graph-GA mutator, inside the worker.

    This is the factory indirection the parallel operator path exists for: the
    mutator is constructed here, in the process that will use it, so no RDKit
    object ever has to be pickled and sent. Only the SMILES state crosses.

    Args:
        rng (numpy.random.Generator): This unit of work's own generator.

    Returns:
        GraphMutator: The operator.
    """
    from pepflex.molecule import GraphMutator, graph_mutate

    return GraphMutator(graph_mutate, rng=rng)
