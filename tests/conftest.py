# -*- coding: utf-8 -*-

"""Shared fixtures for the PepFlex test suite."""

import numpy as np
import pytest

from pepflex.peptide import AMINO_ACID_DF, Peptide


@pytest.fixture
def rng():
    """
    Returns a seeded random generator.

    Returns:
        numpy.random.Generator: A generator seeded with 20261226.
    """
    return np.random.default_rng(20261226)


@pytest.fixture
def gly():
    """
    Returns the glycine SMILES as stored in the amino acid table.

    Returns:
        str: The SMILES of glycine.
    """
    return AMINO_ACID_DF.loc["Gly", "SMILES"]


@pytest.fixture
def tripeptide_smiles():
    """
    Returns a three-residue SMILES sequence (Ala-Gly-Ser).

    Returns:
        list: The residue SMILES strings.
    """
    return [AMINO_ACID_DF.loc[code, "SMILES"] for code in ("Ala", "Gly", "Ser")]


@pytest.fixture
def peptide(tripeptide_smiles):
    """
    Returns a Peptide built from the Ala-Gly-Ser sequence.

    Returns:
        Peptide: The peptide.
    """
    return Peptide(smiles_sequence=list(tripeptide_smiles))
