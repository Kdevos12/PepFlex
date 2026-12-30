# -*- coding: utf-8 -*-

"""
The ``Individual`` abstract base class.

``Individual`` holds everything that is genuinely generic about a member of an
evolving population: its identity, its creation date, its lineage history and
the parameters it was generated from. Everything chemical is left to the
subclasses: ``Peptide`` stores a list of amino-acid SMILES, a ``Molecule`` will
store a canonical SMILES string for a graph.

Subclasses must implement the small state protocol used by the chemistry-
agnostic round processor:

* ``get_state`` / ``set_state`` — read and write the evolvable state;
* ``from_state`` — build a new individual from a bare state;
* ``default_crossover`` — recombine two states (optional, but required if the
  generic crossover step is used);
* ``_state_dict`` / ``_state_kwargs_from_dict`` — serialize and deserialize.
"""

import abc
import logging
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["Individual"]


class Individual(abc.ABC):
    """
    Abstract base class for any member of an evolving pool.

    Attributes:
        individual_id (str): Unique identifier, a UUID4 string unless supplied.
        creation_date (datetime): Timestamp of creation.
        history (list): Chronological list of lifecycle event dictionaries.
        source_generation_params (dict): Parameters describing how this
            individual came to exist (crossover parents, replenishment, etc.).

    Class Attributes:
        ID_FIELD (str): The key under which the identifier is written by
            ``to_dict`` and read by ``from_dict``. Subclasses override it to
            keep a historical field name (``Peptide`` uses ``peptide_id``).
    """

    ID_FIELD: str = "individual_id"

    def __init__(self, individual_id: Optional[str] = None,
                 creation_date: Optional[datetime] = None,
                 history: Optional[list] = None,
                 source_generation_params: Optional[dict] = None):
        """
        Initializes the generic part of an individual.

        Args:
            individual_id (Optional[str]): Unique identifier. Generated if None.
            creation_date (Optional[datetime]): Timestamp of creation. Defaults
                to the current local time.
            history (Optional[list]): Pre-existing history entries. Defaults to
                an empty list.
            source_generation_params (Optional[dict]): Generation metadata.
                Defaults to an empty dict.
        """
        self.individual_id = individual_id if individual_id else str(uuid.uuid4())
        self.creation_date = creation_date if creation_date else datetime.now()
        self.history = history if history is not None else []
        self.source_generation_params = (
            source_generation_params if source_generation_params is not None else {}
        )

    # --- Evolvable state protocol -------------------------------------------

    @abc.abstractmethod
    def get_state(self) -> Any:
        """
        Returns the evolvable state of this individual.

        The state is what operators read and write: a list of residue SMILES for
        a peptide, a canonical SMILES string for a molecule. It must be a value
        that compares with ``==`` and that ``set_state`` accepts back.

        Returns:
            Any: The evolvable state, as an independent copy where the state is
                mutable, so that callers cannot corrupt this individual.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def set_state(self, state: Any) -> None:
        """
        Replaces the evolvable state of this individual in place.

        Implementations are responsible for refreshing any derived
        representation (1-letter sequence, cached RDKit molecule, ...).

        Args:
            state (Any): The new state, of the type returned by ``get_state``.
        """
        raise NotImplementedError

    @classmethod
    @abc.abstractmethod
    def from_state(cls, state: Any, **kwargs) -> "Individual":
        """
        Builds a new individual from a bare state.

        Args:
            state (Any): The evolvable state, as returned by ``get_state``.
            **kwargs: Generic constructor arguments, such as
                ``source_generation_params``.

        Returns:
            Individual: A new instance of this class carrying that state.
        """
        raise NotImplementedError

    @classmethod
    def default_crossover(cls, state_a: Any, state_b: Any,
                          rng: Optional[np.random.Generator] = None) -> List[Any]:
        """
        Recombines two states into zero or more child states.

        This is the hook the chemistry-agnostic crossover step calls when no
        explicit crossover function is configured. The base implementation
        declares the contract and refuses, so that a subclass which never
        defined a crossover fails loudly rather than silently doing nothing.

        Args:
            state_a (Any): State of the first parent.
            state_b (Any): State of the second parent.
            rng (Optional[numpy.random.Generator]): Random number generator for
                every stochastic choice.

        Returns:
            List[Any]: The child states, possibly empty.

        Raises:
            NotImplementedError: If the subclass defines no default crossover.
        """
        raise NotImplementedError(
            f"{cls.__name__} defines no default_crossover; pass an explicit "
            "crossover_function to the crossover step."
        )

    # --- History -------------------------------------------------------------

    def add_history_entry(self, event_type: str, details: dict) -> None:
        """
        Adds an entry to this individual's history log.

        Args:
            event_type (str): The type of event (e.g. "mutation", "crossover",
                "replenishment").
            details (dict): A dictionary of event-specific details.
        """
        entry: Dict[str, Any] = {
            "type": event_type,
            "timestamp": datetime.now().isoformat(),
        }
        entry.update(self._history_state_fields())
        entry["details"] = details
        self.history.append(entry)
        self._on_history_entry_added()

    def _history_state_fields(self) -> Dict[str, Any]:
        """
        Returns extra state-dependent fields to store in a history entry.

        Subclasses override it to record what changed (a peptide records its
        length before and after). The base implementation records nothing.

        Returns:
            Dict[str, Any]: Fields merged into the history entry.
        """
        return {}

    def _on_history_entry_added(self) -> None:
        """
        Hook called right after a history entry has been appended.

        Subclasses override it to refresh bookkeeping attributes (a peptide
        updates its cached length). The base implementation does nothing.
        """
        return None

    # --- Serialization -------------------------------------------------------

    def _state_dict(self) -> Dict[str, Any]:
        """
        Returns the subclass-specific fields to serialize.

        Returns:
            Dict[str, Any]: Fields merged into ``to_dict`` between the
                identifier and the generic metadata.
        """
        return {}

    @classmethod
    def _state_kwargs_from_dict(cls, data: Dict) -> Dict[str, Any]:
        """
        Extracts the subclass-specific constructor arguments from a dictionary.

        Args:
            data (Dict): A dictionary produced by ``to_dict``.

        Returns:
            Dict[str, Any]: Keyword arguments for the subclass constructor.
        """
        return {}

    def to_dict(self) -> Dict:
        """
        Converts this individual to a dictionary representation.

        The identifier is written under ``ID_FIELD``, then the subclass state,
        then the generic metadata.

        Returns:
            Dict: A dictionary containing all attributes of the individual.
        """
        data: Dict[str, Any] = {self.ID_FIELD: self.individual_id}
        data.update(self._state_dict())
        data.update({
            "creation_date": self.creation_date.isoformat(),
            "history": self.history,
            "source_generation_params": self.source_generation_params,
        })
        return data

    @classmethod
    def _read_id(cls, data: Dict) -> Optional[str]:
        """
        Reads the identifier from a serialized dictionary.

        Accepts the subclass field name, the generic ``individual_id`` and the
        historical ``peptide_id``, so that files written by any version load.

        Args:
            data (Dict): A dictionary produced by ``to_dict``.

        Returns:
            Optional[str]: The identifier, or None if absent.
        """
        for key in (cls.ID_FIELD, "individual_id", "peptide_id"):
            value = data.get(key)
            if value:
                return value
        return None

    @classmethod
    def _read_creation_date(cls, data: Dict) -> Optional[datetime]:
        """
        Reads and parses the creation date from a serialized dictionary.

        Args:
            data (Dict): A dictionary produced by ``to_dict``.

        Returns:
            Optional[datetime]: The parsed date, or None if absent or unparsable.
        """
        raw = data.get("creation_date")
        if raw is None:
            return None
        if isinstance(raw, datetime):
            return raw
        try:
            return datetime.fromisoformat(str(raw))
        except (TypeError, ValueError):
            logger.warning("Could not parse creation_date %r; using current time.", raw)
            return None

    @classmethod
    def from_dict(cls, data: Dict) -> "Individual":
        """
        Creates an individual from a dictionary representation.

        Args:
            data (Dict): A dictionary produced by ``to_dict``.

        Returns:
            Individual: A new instance of this class.
        """
        return cls(
            individual_id=cls._read_id(data),
            creation_date=cls._read_creation_date(data),
            history=data.get("history", []),
            source_generation_params=data.get("source_generation_params", {}),
            **cls._state_kwargs_from_dict(data),
        )

    # --- Identity ------------------------------------------------------------

    def __repr__(self) -> str:
        return f"{type(self).__name__}(ID={self.individual_id[:8]})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Individual):
            return NotImplemented
        return self.individual_id == other.individual_id

    def __hash__(self) -> int:
        return hash(self.individual_id)
