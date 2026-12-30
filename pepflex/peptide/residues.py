# -*- coding: utf-8 -*-

"""
Amino acid data and code/SMILES converters.

This module owns ``AMINO_ACID_DF``, the global table of amino acids indexed by
3-letter code, and every conversion helper built on top of it. The table can be
extended at run time with non-canonical or modified residues through
``add_amino_acid``, or replaced wholesale from a file with
``load_amino_acid_data``.

Note on ordering: the private helpers are defined *before* the DataFrame is
built, because building it canonicalizes every SMILES. Defining them afterwards
raised a ``NameError`` at import time whenever RDKit was installed.
"""

import logging
from typing import List

import pandas as pd

logger = logging.getLogger(__name__)

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem import rdmolops
    from rdkit.Chem import Descriptors
except ImportError:  # pragma: no cover - exercised only without RDKit
    logger.warning("RDKit is not installed. Please install it to use chemical functionalities.")
    Chem = None
    AllChem = None
    rdmolops = None
    Descriptors = None

__all__ = [
    "AMINO_ACID_DF", "add_amino_acid",
    "get_smiles_from_3L", "get_1L_from_3L", "get_smiles_from_1L", "get_3L_from_1L",
    "get_1L_from_smiles", "get_3L_from_smiles", "LEGACY_SMILES_ALIASES",
    "save_amino_acid_data", "load_amino_acid_data",
    "convert_1L_to_smiles_list", "convert_smiles_list_to_3L", "convert_1L_str_to_3L",
    "convert_3L_str_to_1L", "convert_smiles_list_to_1L",
]


def _canonicalize_smiles(smiles: str) -> str:
    """
    Converts a SMILES string to its canonical RDKit form for reliable comparison.

    Returns an empty string if the SMILES is not valid or RDKit is not available.

    Args:
        smiles (str): The SMILES string to canonicalize.

    Returns:
        str: The canonical SMILES string, or an empty string if invalid or if
            RDKit is not installed.
    """
    if Chem is None:
        return ""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            return Chem.MolToSmiles(mol, canonical=True)
        return ""
    except Exception:
        return ""


# --- Global Amino Acid Data ---
# This DataFrame stores information about amino acids, indexed by their 3-letter
# code. It can be extended with non-canonical or modified amino acids.
AMINO_ACID_DF = pd.DataFrame([
    {"1L": "A", "3L": "Ala", "SMILES": "N[C@@H](C)C(=O)O"},
    {"1L": "R", "3L": "Arg", "SMILES": "N[C@@H](CCCNC(=N)N)C(=O)O"},
    {"1L": "N", "3L": "Asn", "SMILES": "N[C@@H](CC(=O)N)C(=O)O"},
    {"1L": "D", "3L": "Asp", "SMILES": "N[C@@H](CC(=O)O)C(=O)O"},
    {"1L": "C", "3L": "Cys", "SMILES": "N[C@@H](CS)C(=O)O"},
    {"1L": "Q", "3L": "Gln", "SMILES": "N[C@@H](CCC(=O)N)C(=O)O"},
    {"1L": "E", "3L": "Glu", "SMILES": "N[C@@H](CCC(=O)O)C(=O)O"},
    {"1L": "G", "3L": "Gly", "SMILES": "NCC(=O)O"},
    {"1L": "H", "3L": "His", "SMILES": "N[C@@H](CC1=CNC=N1)C(=O)O"},
    {"1L": "I", "3L": "Ile", "SMILES": "N[C@@H]([C@@H](C)CC)C(=O)O"},
    {"1L": "L", "3L": "Leu", "SMILES": "N[C@@H](CC(C)C)C(=O)O"},
    {"1L": "K", "3L": "Lys", "SMILES": "N[C@@H](CCCCN)C(=O)O"},
    {"1L": "M", "3L": "Met", "SMILES": "N[C@@H](CCSC)C(=O)O"},
    {"1L": "F", "3L": "Phe", "SMILES": "N[C@@H](CC1=CC=CC=C1)C(=O)O"},
    {"1L": "P", "3L": "Pro", "SMILES": "N1CCC[C@H]1C(=O)O"},
    {"1L": "S", "3L": "Ser", "SMILES": "N[C@@H](CO)C(=O)O"},
    {"1L": "T", "3L": "Thr", "SMILES": "N[C@@H]([C@@H](C)O)C(=O)O"},
    {"1L": "W", "3L": "Trp", "SMILES": "N[C@@H](CC1=CNC2=CC=CC=C21)C(=O)O"},
    {"1L": "Y", "3L": "Tyr", "SMILES": "N[C@@H](CC1=CC=C(O)C=C1)C(=O)O"},
    {"1L": "V", "3L": "Val", "SMILES": "N[C@@H](C(C)C)C(=O)O"},
])
AMINO_ACID_DF.set_index("3L", inplace=True)
AMINO_ACID_DF['SMILES_Canon'] = AMINO_ACID_DF['SMILES'].apply(
    lambda s: _canonicalize_smiles(s) if Chem else "")


#: Canonical SMILES that an earlier release stored for a residue, mapped to the
#: 3-letter code it meant.
#:
#: Isoleucine and threonine were stored with the beta carbon left unassigned --
#: ``N[C@@H](C(C)CC)C(=O)O`` and ``N[C@@H](C(C)O)C(=O)O`` -- so every peptide
#: built from them was an epimeric mixture at CB. They now carry the L
#: configuration, (2S,3S) for Ile and (2S,3R) for Thr, which changes their
#: ``SMILES_Canon`` and therefore the lookup key used by
#: :func:`get_1L_from_smiles` and :func:`get_3L_from_smiles`. A pool or an amino
#: acid CSV saved before that change still holds the old strings, and a silent
#: failure to convert them back would be a worse regression than the defect, so
#: the two superseded forms are resolved explicitly, with a warning.
#:
#: This is deliberately an exact, auditable alias table rather than a general
#: "ignore unassigned stereocentres" fallback: stripping stereochemistry to
#: force a match would also silently accept D-residues and allo-diastereomers as
#: their L counterparts, which is the same class of bug being fixed here. The
#: table is consulted only after a miss against ``AMINO_ACID_DF``, so a
#: deliberately registered residue with one of these SMILES still wins.
LEGACY_SMILES_ALIASES = {
    "N[C@@H](C(C)CC)C(=O)O": "Ile",
    "N[C@@H](C(C)O)C(=O)O": "Thr",
}


def _resolve_legacy_smiles(canonical_smiles: str) -> str:
    """
    Maps a superseded canonical residue SMILES to its 3-letter code.

    Args:
        canonical_smiles (str): A canonical SMILES that missed ``AMINO_ACID_DF``.

    Returns:
        str: The 3-letter code, or an empty string if it is not a known legacy
            form or that code is no longer in the table.
    """
    for legacy_smiles, three_letter_code in LEGACY_SMILES_ALIASES.items():
        if _canonicalize_smiles(legacy_smiles) != canonical_smiles:
            continue
        if three_letter_code not in AMINO_ACID_DF.index:
            return ""
        logger.warning(
            "SMILES '%s' is the superseded stereo-unspecified form of '%s'; "
            "resolving it for backwards compatibility. Re-save the data to "
            "store the stereochemically correct form.",
            canonical_smiles, three_letter_code)
        return three_letter_code
    return ""


def add_amino_acid(three_letter_code: str, one_letter_code: str, smiles: str) -> None:
    """
    Adds or updates an amino acid in the global amino acid DataFrame.

    Canonical, non-canonical and modified residues are all supported; the
    3-letter code is the primary key.

    Args:
        three_letter_code (str): The 3-letter code (e.g. "Ala", "Cys").
        one_letter_code (str): The 1-letter code (e.g. "A", "C").
        smiles (str): The SMILES string representation of the amino acid.
    """
    global AMINO_ACID_DF
    canonical_smiles = _canonicalize_smiles(smiles)
    if not canonical_smiles and smiles != "InvalidSMILES":
        logger.error("Provided SMILES for '%s' is invalid: %s", three_letter_code, smiles)
        return

    new_data = {
        "1L": one_letter_code,
        "SMILES": smiles,
        "SMILES_Canon": canonical_smiles,
    }

    if three_letter_code in AMINO_ACID_DF.index:
        logger.warning("Code '%s' already exists. Updating information.", three_letter_code)
    AMINO_ACID_DF.loc[three_letter_code] = new_data
    logger.info("Amino acid '%s' added/updated successfully.", three_letter_code)


def get_smiles_from_3L(three_letter_code: str) -> str:
    """
    Retrieves the original SMILES for a given 3-letter code.

    Args:
        three_letter_code (str): The 3-letter code of the amino acid.

    Returns:
        str: The SMILES string.

    Raises:
        ValueError: If the 3-letter code is not found.
    """
    if three_letter_code in AMINO_ACID_DF.index:
        return AMINO_ACID_DF.loc[three_letter_code, "SMILES"]
    raise ValueError(f"3-letter code '{three_letter_code}' not found in the dictionary.")


def get_1L_from_3L(three_letter_code: str) -> str:
    """
    Retrieves the 1-letter code for a given 3-letter code.

    Args:
        three_letter_code (str): The 3-letter code of the amino acid.

    Returns:
        str: The 1-letter code.

    Raises:
        ValueError: If the 3-letter code is not found.
    """
    if three_letter_code in AMINO_ACID_DF.index:
        return AMINO_ACID_DF.loc[three_letter_code, "1L"]
    raise ValueError(f"3-letter code '{three_letter_code}' not found in the dictionary.")


def get_smiles_from_1L(one_letter_code: str) -> str:
    """
    Retrieves the SMILES for a given 1-letter code.

    Args:
        one_letter_code (str): The 1-letter code of the amino acid.

    Returns:
        str: The SMILES string.

    Raises:
        ValueError: If the 1-letter code is not found.
    """
    result = AMINO_ACID_DF[AMINO_ACID_DF['1L'] == one_letter_code]
    if not result.empty:
        if len(result) > 1:
            logger.warning("Multiple matches found for 1L code '%s'. Returning the first one.",
                           one_letter_code)
        return result.iloc[0]["SMILES"]
    raise ValueError(f"1-letter code '{one_letter_code}' not found in the dictionary.")


def get_3L_from_1L(one_letter_code: str) -> str:
    """
    Retrieves the 3-letter code for a given 1-letter code.

    Args:
        one_letter_code (str): The 1-letter code of the amino acid.

    Returns:
        str: The 3-letter code.

    Raises:
        ValueError: If the 1-letter code is not found.
    """
    result = AMINO_ACID_DF[AMINO_ACID_DF['1L'] == one_letter_code]
    if not result.empty:
        if len(result) > 1:
            logger.warning("Multiple matches found for 1L code '%s'. Returning the first one.",
                           one_letter_code)
        return result.index[0]
    raise ValueError(f"1-letter code '{one_letter_code}' not found in the dictionary.")


def get_1L_from_smiles(smiles: str) -> str:
    """
    Retrieves the 1-letter code for a given SMILES, using the canonical form.

    Args:
        smiles (str): The SMILES string of the amino acid.

    Returns:
        str: The 1-letter code.

    Raises:
        ValueError: If the SMILES is invalid or not found.
    """
    canonical_smiles_input = _canonicalize_smiles(smiles)
    if not canonical_smiles_input:
        raise ValueError(f"The provided SMILES is invalid: {smiles}")

    result = AMINO_ACID_DF[AMINO_ACID_DF['SMILES_Canon'] == canonical_smiles_input]
    if not result.empty:
        if len(result) > 1:
            logger.warning("Multiple matches found for SMILES '%s'. Returning the first one.",
                           smiles)
        return result.iloc[0]["1L"]

    legacy_code = _resolve_legacy_smiles(canonical_smiles_input)
    if legacy_code:
        return AMINO_ACID_DF.loc[legacy_code, "1L"]
    raise ValueError(f"SMILES '{smiles}' not found in the dictionary (or its canonical form).")


def get_3L_from_smiles(smiles: str) -> str:
    """
    Retrieves the 3-letter code for a given SMILES, using the canonical form.

    Args:
        smiles (str): The SMILES string of the amino acid.

    Returns:
        str: The 3-letter code.

    Raises:
        ValueError: If the SMILES is invalid or not found.
    """
    canonical_smiles_input = _canonicalize_smiles(smiles)
    if not canonical_smiles_input:
        raise ValueError(f"The provided SMILES is invalid: {smiles}")

    result = AMINO_ACID_DF[AMINO_ACID_DF['SMILES_Canon'] == canonical_smiles_input]
    if not result.empty:
        if len(result) > 1:
            logger.warning("Multiple matches found for SMILES '%s'. Returning the first one.",
                           smiles)
        return result.index[0]

    legacy_code = _resolve_legacy_smiles(canonical_smiles_input)
    if legacy_code:
        return legacy_code
    raise ValueError(f"SMILES '{smiles}' not found in the dictionary (or its canonical form).")


def save_amino_acid_data(file_path: str, file_format: str = 'csv') -> None:
    """
    Saves the global amino acid DataFrame to a file.

    Args:
        file_path (str): The path to save the file to.
        file_format (str): The format to save in ('csv' or 'parquet').
            Defaults to 'csv'.
    """
    try:
        df_to_save = AMINO_ACID_DF[['1L', 'SMILES']].reset_index()
        df_to_save = df_to_save[['3L', '1L', 'SMILES']]

        if file_format.lower() == 'csv':
            df_to_save.to_csv(file_path, index=False)
            logger.info("DataFrame successfully saved in CSV format: %s", file_path)
        elif file_format.lower() == 'parquet':
            df_to_save.to_parquet(file_path, index=False)
            logger.info("DataFrame successfully saved in Parquet format: %s", file_path)
        else:
            logger.error("Unsupported file format '%s'. Please use 'csv' or 'parquet'.",
                         file_format)
    except Exception as e:
        logger.error("Error saving DataFrame: %s", e)


def load_amino_acid_data(file_path: str, file_format: str = 'csv',
                         overwrite: bool = True) -> None:
    """
    Loads an amino acid DataFrame from a file and updates the global table.

    Args:
        file_path (str): The path of the file to load.
        file_format (str): The format of the file ('csv' or 'parquet').
            Defaults to 'csv'.
        overwrite (bool): If True, replaces the global DataFrame. If False, the
            loaded rows are merged into it, the loaded ones winning on conflict.
    """
    global AMINO_ACID_DF
    try:
        loaded_df = None
        if file_format.lower() == 'csv':
            loaded_df = pd.read_csv(file_path, index_col='3L')
        elif file_format.lower() == 'parquet':
            loaded_df = pd.read_parquet(file_path)
            if '3L' in loaded_df.columns:
                loaded_df.set_index('3L', inplace=True)
            else:
                raise ValueError("Column '3L' not found in Parquet file for indexing.")
        else:
            logger.error("Unsupported file format '%s'. Please use 'csv' or 'parquet'.",
                         file_format)
            return

        loaded_df['SMILES_Canon'] = loaded_df['SMILES'].apply(_canonicalize_smiles)
        if (loaded_df['SMILES_Canon'] == "").any():
            logger.warning("Some SMILES in the loaded file are invalid and have not been "
                           "canonicalized.")

        if overwrite:
            AMINO_ACID_DF = loaded_df
            logger.info("DataFrame successfully loaded and overwritten from: %s", file_path)
        else:
            combined_df = pd.concat([AMINO_ACID_DF, loaded_df])
            AMINO_ACID_DF = combined_df[~combined_df.index.duplicated(keep='last')]
            logger.info("DataFrame successfully loaded and merged from: %s", file_path)

    except FileNotFoundError:
        logger.error("File '%s' not found.", file_path)
    except Exception as e:
        logger.error("Error loading DataFrame: %s", e)


def convert_1L_to_smiles_list(one_letter_str: str) -> List[str]:
    """
    Converts a 1-letter amino acid string to a list of SMILES strings.

    Args:
        one_letter_str (str): A string of 1-letter codes (e.g. "AEDG").

    Returns:
        List[str]: The corresponding list of SMILES strings.
    """
    return [get_smiles_from_1L(letter) for letter in one_letter_str]


def convert_smiles_list_to_3L(smiles_list: List[str]) -> str:
    """
    Converts a list of SMILES strings to a hyphen-separated 3-letter string.

    Args:
        smiles_list (List[str]): A list of SMILES strings.

    Returns:
        str: A string of 3-letter codes (e.g. "Ala-Glu-Asp-Gly").
    """
    return "-".join([get_3L_from_smiles(smi) for smi in smiles_list])


def convert_1L_str_to_3L(one_letter_str: str) -> str:
    """
    Converts a 1-letter amino acid string to a hyphen-separated 3-letter string.

    Note: this only works for residues present in the global DataFrame.

    Args:
        one_letter_str (str): A string of 1-letter codes (e.g. "AEDG").

    Returns:
        str: A string of 3-letter codes (e.g. "Ala-Glu-Asp-Gly").
    """
    return convert_smiles_list_to_3L(convert_1L_to_smiles_list(one_letter_str))


def convert_3L_str_to_1L(three_letter_str: str) -> str:
    """
    Converts a hyphen-separated 3-letter string to a 1-letter string.

    Note: this only works for residues present in the global DataFrame.

    Args:
        three_letter_str (str): A string of 3-letter codes (e.g. "Ala-Glu-Asp-Gly").

    Returns:
        str: A string of 1-letter codes (e.g. "AEDG").
    """
    return "".join([get_1L_from_3L(aa_code) for aa_code in three_letter_str.split("-")])


def convert_smiles_list_to_1L(smiles_list: List[str]) -> str:
    """
    Converts a list of SMILES strings to a 1-letter amino acid string.

    Note: this only works for residues present in the global DataFrame.

    Args:
        smiles_list (List[str]): A list of SMILES strings.

    Returns:
        str: A string of 1-letter codes (e.g. "AEDG").
    """
    return "".join([get_1L_from_smiles(smi) for smi in smiles_list])
