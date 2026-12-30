# -*- coding: utf-8 -*-

"""
Stereochemistry of the stored residue templates.

Isoleucine and threonine have a second stereocentre at the beta carbon, which the
residue table used to leave unassigned: ``N[C@@H](C(C)CC)C(=O)O`` and
``N[C@@H](C(C)O)C(=O)O`` pin only CA, so every peptide built from them was an
epimeric mixture at CB. L-Ile is (2S,3S) and L-Thr is (2S,3R); these tests pin
the CIP labels RDKit derives, rather than the SMILES strings, so a later rewrite
of the templates in a different atom order cannot silently invert a centre.
"""

import pytest
from rdkit import Chem
from rdkit.Chem import rdCIPLabeler

from pepflex.peptide import assemble_peptide
from pepflex.peptide.residues import (AMINO_ACID_DF, LEGACY_SMILES_ALIASES,
                                      get_1L_from_smiles, get_3L_from_smiles,
                                      get_smiles_from_3L)

#: The residue SMILES an earlier release stored, kept here by name so the
#: compatibility tests read as what they are.
LEGACY_ILE = "N[C@@H](C(C)CC)C(=O)O"
LEGACY_THR = "N[C@@H](C(C)O)C(=O)O"

#: The expected CIP labels, alpha carbon first, for the residues that have two
#: stereocentres. Both are the L (natural) diastereomer.
EXPECTED_CIP = {"Ile": ("S", "S"), "Thr": ("S", "R")}


def cip_labels(mol):
    """
    Returns the CIP labels of a molecule's stereocentres, in atom order.

    Uses the accurate CIP labeller rather than the legacy implementation.

    Args:
        mol (Chem.Mol): The molecule to label.

    Returns:
        list: One ``(atom index, label)`` pair per assigned centre.
    """
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    rdCIPLabeler.AssignCIPLabels(mol)
    return [(atom.GetIdx(), atom.GetProp("_CIPCode"))
            for atom in mol.GetAtoms() if atom.HasProp("_CIPCode")]


def unassigned_centre_count(mol):
    """
    Counts stereocentres RDKit could not assign.

    Args:
        mol (Chem.Mol): The molecule to inspect.

    Returns:
        int: The number of potential stereocentres left unspecified.
    """
    centres = Chem.FindMolChiralCenters(mol, includeUnassigned=True,
                                        useLegacyImplementation=False)
    return sum(1 for _, label in centres if label == "?")


@pytest.mark.parametrize("code", ["Ile", "Thr"])
def test_residue_template_has_both_centres_assigned(code):
    """The stored template must leave no stereocentre unspecified."""
    mol = Chem.MolFromSmiles(get_smiles_from_3L(code))

    assert unassigned_centre_count(mol) == 0
    assert len(cip_labels(mol)) == 2


@pytest.mark.parametrize("code", ["Ile", "Thr"])
def test_residue_template_is_the_l_diastereomer(code):
    """
    Ile is exactly (2S,3S) and Thr exactly (2S,3R).

    The alpha carbon is the one bonded to the nitrogen; everything else assigned
    is the beta carbon.
    """
    mol = Chem.MolFromSmiles(get_smiles_from_3L(code))
    labels = dict(cip_labels(mol))

    alpha = [atom.GetIdx() for atom in mol.GetAtoms()
             if atom.GetIdx() in labels
             and any(neighbour.GetSymbol() == "N"
                     for neighbour in atom.GetNeighbors())]
    assert len(alpha) == 1
    beta = [idx for idx in labels if idx != alpha[0]]
    assert len(beta) == 1

    expected_alpha, expected_beta = EXPECTED_CIP[code]
    assert labels[alpha[0]] == expected_alpha
    assert labels[beta[0]] == expected_beta


@pytest.mark.parametrize("code", ["Ile", "Thr"])
def test_residue_template_matches_an_independent_reference(code):
    """
    The template is the same molecule as the reference SMILES for the L residue.

    Written in a different atom order, so agreement after canonicalization is a
    check on the configuration and not on the string.
    """
    reference = {
        # (2S,3S)-2-amino-3-methylpentanoic acid
        "Ile": "CC[C@H](C)[C@@H](C(=O)O)N",
        # (2S,3R)-2-amino-3-hydroxybutanoic acid
        "Thr": "C[C@H]([C@@H](C(=O)O)N)O",
    }[code]

    assert Chem.CanonSmiles(get_smiles_from_3L(code)) == Chem.CanonSmiles(reference)


@pytest.mark.parametrize("code", ["Ile", "Thr"])
def test_peptide_containing_the_residue_has_no_unassigned_centre(code):
    """A tripeptide around Ile or Thr is a single diastereomer."""
    mol = assemble_peptide(f"Ala-{code}-Gly", input_type=1)

    assert mol is not None
    assert unassigned_centre_count(mol) == 0


def test_peptide_containing_both_has_no_unassigned_centre():
    """Ile and Thr together, with other residues, leave nothing unspecified."""
    mol = assemble_peptide("Ile-Thr-Ala-Val-Leu-Pro", input_type=1)

    assert unassigned_centre_count(mol) == 0


@pytest.mark.parametrize("code", ["Ile", "Thr"])
def test_converters_resolve_the_new_canonical_form(code):
    """The corrected template round-trips through the SMILES lookups."""
    smiles = get_smiles_from_3L(code)

    assert get_3L_from_smiles(smiles) == code
    assert get_1L_from_smiles(smiles) == AMINO_ACID_DF.loc[code, "1L"]
    assert get_3L_from_smiles(Chem.CanonSmiles(smiles)) == code


@pytest.mark.parametrize("legacy_smiles,code",
                         sorted(LEGACY_SMILES_ALIASES.items()))
def test_converters_tolerate_the_legacy_stereo_unspecified_form(legacy_smiles, code):
    """
    A residue SMILES saved before the fix still converts, with a warning.

    A pool or an amino acid CSV written by an earlier release holds the
    stereo-unspecified string; resolving it to ``N/A`` on load would be a worse
    regression than the defect itself.
    """
    assert get_3L_from_smiles(legacy_smiles) == code
    assert get_1L_from_smiles(legacy_smiles) == AMINO_ACID_DF.loc[code, "1L"]
    assert Chem.CanonSmiles(legacy_smiles) != Chem.CanonSmiles(get_smiles_from_3L(code))


@pytest.mark.parametrize("legacy_smiles,code",
                         sorted(LEGACY_SMILES_ALIASES.items()))
def test_legacy_resolution_is_logged_not_silent(legacy_smiles, code, caplog):
    """The compatibility path must say so, so stale data can be re-saved."""
    with caplog.at_level("WARNING"):
        get_3L_from_smiles(legacy_smiles)

    assert any("superseded" in record.getMessage() for record in caplog.records)


def test_a_wrong_diastereomer_is_not_accepted_as_the_l_residue():
    """
    The compatibility path is an exact alias table, not stereo-blindness.

    allo-isoleucine (2S,3R) and allo-threonine (2S,3S) are different molecules;
    a fallback that merely ignored stereochemistry would resolve them to Ile and
    Thr, which is the same class of silent error being fixed.
    """
    for allo in ("N[C@@H]([C@H](C)CC)C(=O)O", "N[C@@H]([C@H](C)O)C(=O)O"):
        with pytest.raises(ValueError):
            get_3L_from_smiles(allo)


def test_a_pool_saved_before_the_fix_still_names_its_residues():
    """
    A peptide holding the old Ile/Thr strings must not be marked ``N/A``.

    ``Peptide.set_sequences_from_global_converter`` falls back to ``"N/A"`` for
    the whole sequence as soon as one residue SMILES misses the table, so
    without the compatibility path a saved pool would lose its sequences
    entirely on load -- a far worse regression than the unassigned centre.
    """
    from pepflex.peptide.peptide import Peptide

    legacy = Peptide([LEGACY_ILE, LEGACY_THR, get_smiles_from_3L("Ala")],
                     peptide_id="legacy_pool_entry")
    legacy.set_sequences_from_global_converter()

    assert legacy.one_letter_sequence == "ITA"
    assert legacy.three_letter_sequence == "Ile-Thr-Ala"
