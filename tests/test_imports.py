# -*- coding: utf-8 -*-

"""Import-level regression tests."""

import importlib
import subprocess
import sys
import warnings

import pytest


def test_rdkit_is_installed():
    """RDKit must be present, otherwise the regression below proves nothing."""
    from rdkit import Chem
    assert Chem.MolFromSmiles("CCO") is not None


def test_package_imports_cleanly_with_rdkit():
    """
    Regression for the step-0 NameError.

    ``AMINO_ACID_DF['SMILES_Canon']`` used to be computed before
    ``_canonicalize_smiles`` was defined, so importing the module raised a
    NameError whenever RDKit was installed. A subprocess is used so the check
    runs against a cold interpreter rather than an already-imported module.
    """
    result = subprocess.run(
        [sys.executable, "-c",
         "import pepflex; assert pepflex.AMINO_ACID_DF.loc['Ala', 'SMILES_Canon']"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "NameError" not in result.stderr


def test_canonical_column_is_populated():
    """Every canonical amino acid must have a non-empty canonical SMILES."""
    from pepflex import AMINO_ACID_DF
    assert len(AMINO_ACID_DF) == 20
    assert (AMINO_ACID_DF["SMILES_Canon"] != "").all()


def test_library_installs_no_logging_handlers():
    """A library must not call basicConfig; only a NullHandler is allowed."""
    import logging

    import pepflex  # noqa: F401
    handlers = logging.getLogger("pepflex").handlers
    assert len(handlers) == 1
    assert isinstance(handlers[0], logging.NullHandler)


def test_pepflex_lib_emits_deprecation_warning():
    """Importing the legacy shim must warn and point at the new package."""
    sys.modules.pop("pepflex_lib", None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        importlib.import_module("pepflex_lib")
    messages = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
    assert messages, "no DeprecationWarning emitted by pepflex_lib"
    assert "pepflex" in messages[0]


LEGACY_NAMES = [
    "AMINO_ACID_DF", "Peptide", "PeptidePoolManager", "PeptideMutator", "Evaluator",
    "PoolRoundProcessor", "PeptideGenerator", "assemble_peptide", "peptide_crossover",
    "add_amino_acid", "get_smiles_from_3L", "get_1L_from_3L", "get_smiles_from_1L",
    "get_3L_from_1L", "get_1L_from_smiles", "get_3L_from_smiles", "save_amino_acid_data",
    "load_amino_acid_data", "convert_1L_to_smiles_list", "convert_smiles_list_to_3L",
    "convert_1L_str_to_3L", "convert_3L_str_to_1L", "convert_smiles_list_to_1L",
    "custom_reverse_segment", "add_length_feature", "add_dummy_score_feature",
    "filter_by_length_in_df", "rank_by_dummy_score_and_reconstruct",
]


@pytest.mark.parametrize("name", LEGACY_NAMES)
def test_pepflex_lib_reexports_legacy_name(name):
    """Every name the old single-file module exported must still be reachable."""
    import pepflex_lib
    assert getattr(pepflex_lib, name) is not None


@pytest.mark.parametrize("name", [n for n in LEGACY_NAMES if n != "AMINO_ACID_DF"])
def test_new_package_exports_legacy_name(name):
    """The same names must be exported by the new package too."""
    import pepflex
    assert getattr(pepflex, name) is not None


def test_amino_acid_df_is_the_same_object_in_both_packages():
    """The shim must hand out the live table, not a stale copy."""
    import pepflex_lib
    from pepflex.peptide import residues
    assert pepflex_lib.AMINO_ACID_DF is residues.AMINO_ACID_DF


def test_legacy_aliases_are_the_new_classes():
    """The legacy names must alias the renamed, generic classes."""
    import pepflex_lib
    from pepflex.core import PoolManager, RoundProcessor
    assert pepflex_lib.PoolRoundProcessor is RoundProcessor
    assert issubclass(pepflex_lib.PeptidePoolManager, PoolManager)
