# -*- coding: utf-8 -*-

"""
Pool management.

``PoolManager`` is the chemistry-agnostic successor of ``PeptidePoolManager``:
a dictionary mapping identifier to ``Individual``, with parquet/csv/json
serialization. It accepts any ``Individual`` subclass, so the same manager holds
peptides or small molecules.
"""

import json
import logging
from typing import Dict, List, Optional, Type

import pandas as pd

from .individual import Individual

logger = logging.getLogger(__name__)

__all__ = ["PoolManager"]

#: Raised message for a parquet read/write attempted without an engine. The
#: default of ``save_pool`` and ``load_pool`` is parquet, and it is kept that
#: way deliberately -- changing it would silently alter the on-disk format for
#: every existing user -- but pandas needs pyarrow or fastparquet to honour it,
#: and PepFlex does not declare either as a hard dependency. So the failure is
#: caught and turned into an actionable one instead of pandas' bare ImportError.
_PARQUET_INSTALL_HINT = (
    "Reading and writing parquet requires a parquet engine, which PepFlex does "
    "not install by default. Either install one:\n"
    "    pip install pepflex[parquet]\n"
    "or directly:\n"
    "    pip install pyarrow\n"
    "or use a format that needs no extra dependency, by passing "
    "file_format='csv' or file_format='json'."
)


def _reraise_parquet_import_error(exc: ImportError) -> "ImportError":
    """
    Wraps pandas' missing-engine ImportError in an actionable one.

    Args:
        exc (ImportError): The error pandas raised.

    Returns:
        ImportError: An error naming the missing engine and how to fix it.
    """
    return ImportError(f"{_PARQUET_INSTALL_HINT}\n\nOriginal error: {exc}")


class PoolManager:
    """
    Manages a collection of ``Individual`` objects.

    Provides methods for adding, retrieving, removing and saving/loading the
    pool. The pool is keyed by ``individual_id``.

    Attributes:
        individuals (Dict[str, Individual]): The pool, keyed by identifier.
        individual_cls (Type[Individual]): The class used to rebuild individuals
            when loading from a DataFrame.

    Class Attributes:
        DEFAULT_INDIVIDUAL_CLS (Optional[Type[Individual]]): Default value for
            ``individual_cls``. Subclasses set it to their concrete type.
    """

    DEFAULT_INDIVIDUAL_CLS: Optional[Type[Individual]] = None

    def __init__(self, individual_cls: Optional[Type[Individual]] = None):
        """
        Initializes an empty pool.

        Args:
            individual_cls (Optional[Type[Individual]]): The class used to
                rebuild individuals in ``from_dataframe``. Defaults to this
                manager's ``DEFAULT_INDIVIDUAL_CLS``.
        """
        self.individuals: Dict[str, Individual] = {}
        self.individual_cls: Optional[Type[Individual]] = (
            individual_cls if individual_cls is not None else self.DEFAULT_INDIVIDUAL_CLS
        )

    # --- Backwards-compatible alias -----------------------------------------

    @property
    def peptides(self) -> Dict[str, Individual]:
        """
        Alias of ``individuals``, kept for backwards compatibility.

        Returns:
            Dict[str, Individual]: The pool dictionary itself, not a copy.
        """
        return self.individuals

    @peptides.setter
    def peptides(self, value: Dict[str, Individual]) -> None:
        self.individuals = value

    # --- Pool operations -----------------------------------------------------

    def new_empty(self) -> "PoolManager":
        """
        Creates an empty manager of the same type and individual class.

        Returns:
            PoolManager: A new, empty manager configured like this one.
        """
        return type(self)(individual_cls=self.individual_cls)

    def add_individual(self, individual: Individual) -> None:
        """
        Adds an individual to the pool.

        Args:
            individual (Individual): The individual to add.

        Raises:
            TypeError: If the object is not an ``Individual`` instance.
        """
        if not isinstance(individual, Individual):
            raise TypeError("Only Individual objects can be added to the pool.")
        self.individuals[individual.individual_id] = individual

    def get_individual(self, individual_id: str) -> Optional[Individual]:
        """
        Retrieves an individual by its identifier.

        Args:
            individual_id (str): The identifier of the individual.

        Returns:
            Optional[Individual]: The individual if found, else None.
        """
        return self.individuals.get(individual_id)

    def get_all_individuals(self) -> List[Individual]:
        """
        Returns every individual in the pool.

        Returns:
            List[Individual]: A list of all individuals.
        """
        return list(self.individuals.values())

    def remove_individual(self, individual_id: str) -> None:
        """
        Removes an individual from the pool by its identifier.

        Args:
            individual_id (str): The identifier of the individual to remove.
        """
        if individual_id in self.individuals:
            del self.individuals[individual_id]

    def clear_pool(self) -> None:
        """Clears all individuals from the pool."""
        self.individuals = {}

    def get_pool_size(self) -> int:
        """
        Returns the current number of individuals in the pool.

        Returns:
            int: The number of individuals.
        """
        return len(self.individuals)

    # --- Legacy peptide-named aliases ---------------------------------------

    def add_peptide(self, peptide: Individual) -> None:
        """
        Adds an individual to the pool. Alias of ``add_individual``.

        Args:
            peptide (Individual): The individual to add.
        """
        self.add_individual(peptide)

    def get_peptide(self, peptide_id: str) -> Optional[Individual]:
        """
        Retrieves an individual by identifier. Alias of ``get_individual``.

        Args:
            peptide_id (str): The identifier of the individual.

        Returns:
            Optional[Individual]: The individual if found, else None.
        """
        return self.get_individual(peptide_id)

    def get_all_peptides(self) -> List[Individual]:
        """
        Returns every individual. Alias of ``get_all_individuals``.

        Returns:
            List[Individual]: A list of all individuals.
        """
        return self.get_all_individuals()

    def remove_peptide(self, peptide_id: str) -> None:
        """
        Removes an individual by identifier. Alias of ``remove_individual``.

        Args:
            peptide_id (str): The identifier of the individual to remove.
        """
        self.remove_individual(peptide_id)

    # --- Serialization -------------------------------------------------------

    def to_dataframe(self) -> pd.DataFrame:
        """
        Converts the pool into a pandas DataFrame.

        ``history`` and ``source_generation_params`` are serialized to JSON
        strings for storage.

        Returns:
            pd.DataFrame: A DataFrame representation of the pool.
        """
        data = [i.to_dict() for i in self.individuals.values()]
        df = pd.DataFrame(data)
        if not df.empty:
            df['history'] = df['history'].apply(json.dumps)
            df['source_generation_params'] = df['source_generation_params'].apply(json.dumps)
        return df

    def from_dataframe(self, df: pd.DataFrame,
                       individual_cls: Optional[Type[Individual]] = None) -> None:
        """
        Loads individuals into the pool from a pandas DataFrame.

        ``history`` and ``source_generation_params`` are deserialized from their
        JSON string form. A ``smiles_sequence`` stored as a bracketed string is
        decoded back into a list.

        Args:
            df (pd.DataFrame): The DataFrame containing the individuals' data.
            individual_cls (Optional[Type[Individual]]): The class to rebuild the
                individuals with. Defaults to this manager's ``individual_cls``.

        Raises:
            ValueError: If no individual class is available to rebuild with.
        """
        cls = individual_cls if individual_cls is not None else self.individual_cls
        if cls is None:
            raise ValueError(
                "No individual class available to rebuild the pool. Pass "
                "individual_cls to from_dataframe or to the manager's constructor."
            )

        self.clear_pool()
        for _, row in df.iterrows():
            row_dict = row.to_dict()
            if isinstance(row_dict.get('history'), str):
                try:
                    row_dict['history'] = json.loads(row_dict['history'])
                except json.JSONDecodeError:
                    logger.warning("Could not decode history string; keeping as is.")

            if isinstance(row_dict.get('source_generation_params'), str):
                try:
                    row_dict['source_generation_params'] = json.loads(
                        row_dict['source_generation_params'])
                except json.JSONDecodeError:
                    logger.warning(
                        "Could not decode source_generation_params string: %s. Keeping as is.",
                        row_dict['source_generation_params'])

            smiles_sequence = row_dict.get('smiles_sequence')
            if (isinstance(smiles_sequence, str) and smiles_sequence.startswith('[')
                    and smiles_sequence.endswith(']')):
                try:
                    row_dict['smiles_sequence'] = json.loads(smiles_sequence.replace("'", '"'))
                except json.JSONDecodeError:
                    logger.warning(
                        "Could not decode smiles_sequence string: %s. Keeping as is.",
                        smiles_sequence)

            self.add_individual(cls.from_dict(row_dict))

    def save_pool(self, file_path: str, file_format: str = 'parquet') -> None:
        """
        Saves the current pool to a file.

        Args:
            file_path (str): The path to save the file to.
            file_format (str): 'parquet', 'csv' or 'json'. Defaults to 'parquet'.
                The parquet default needs a parquet engine, which is not a hard
                dependency of PepFlex: install it with
                ``pip install pepflex[parquet]``, or pass 'csv' or 'json',
                which need nothing extra.

        Raises:
            ValueError: If the file format is not supported.
            ImportError: If 'parquet' is requested and no parquet engine is
                installed. The message names the extra to install.
        """
        df = self.to_dataframe()
        if file_format.lower() == 'parquet':
            try:
                df.to_parquet(file_path, index=False)
            except ImportError as exc:
                raise _reraise_parquet_import_error(exc) from exc
        elif file_format.lower() == 'csv':
            df.copy().to_csv(file_path, index=False)
        elif file_format.lower() == 'json':
            df.to_json(file_path, orient='records', indent=4)
        else:
            raise ValueError(f"Unsupported file format: {file_format}")
        logger.info("Pool saved to %s", file_path)

    def load_pool(self, file_path: str, file_format: str = 'parquet',
                  individual_cls: Optional[Type[Individual]] = None) -> None:
        """
        Loads a pool from a file into this manager, replacing its contents.

        Args:
            file_path (str): The path of the file to load.
            file_format (str): 'parquet', 'csv' or 'json'. Defaults to 'parquet'.
                The parquet default needs a parquet engine, which is not a hard
                dependency of PepFlex: install it with
                ``pip install pepflex[parquet]``, or pass 'csv' or 'json'.
            individual_cls (Optional[Type[Individual]]): The class to rebuild the
                individuals with. Defaults to this manager's ``individual_cls``.

        Raises:
            ValueError: If the file format is not supported.
            ImportError: If 'parquet' is requested and no parquet engine is
                installed. The message names the extra to install.
        """
        if file_format.lower() == 'parquet':
            try:
                df = pd.read_parquet(file_path)
            except ImportError as exc:
                raise _reraise_parquet_import_error(exc) from exc
        elif file_format.lower() == 'csv':
            df = pd.read_csv(file_path)
        elif file_format.lower() == 'json':
            df = pd.read_json(file_path, orient='records')
        else:
            raise ValueError(f"Unsupported file format: {file_format}")
        self.from_dataframe(df, individual_cls=individual_cls)
        logger.info("Pool loaded from %s. Size: %d", file_path, self.get_pool_size())

    def __len__(self) -> int:
        return len(self.individuals)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(size={self.get_pool_size()})"
