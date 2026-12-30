# -*- coding: utf-8 -*-

"""Tests for peptide assembly."""

import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from rdkit.Chem import AllChem

from pepflex.peptide import assemble_peptide
from pepflex.peptide.assembly import BACKBONE_PEPTIDE_BOND_SMARTS
from pepflex.peptide.residues import AMINO_ACID_DF, get_smiles_from_3L

#: Ala + Gly + Ser condensed twice: C8H19N3O7 minus two water molecules.
EXPECTED_TRIPEPTIDE_FORMULA = "C8H15N3O5"

#: Every canonical residue, in table order.
THREE_LETTER_CODES = list(AMINO_ACID_DF.index)

#: Residues with no free side-chain acid or amine, for which the backbone and
#: legacy paths must be indistinguishable.
UNREACTIVE_SIDE_CHAIN_CODES = [code for code in THREE_LETTER_CODES
                               if code not in ("Asp", "Glu", "Lys")]


def test_assemble_from_smiles_list(tripeptide_smiles):
    """A SMILES list assembles into a tripeptide of the expected formula."""
    mol = assemble_peptide(tripeptide_smiles, input_type=0)
    assert mol is not None
    assert rdMolDescriptors.CalcMolFormula(mol) == EXPECTED_TRIPEPTIDE_FORMULA


def test_assemble_from_three_letter_string():
    """A 3-letter code string assembles into the same tripeptide."""
    mol = assemble_peptide("Ala-Gly-Ser", input_type=1)
    assert mol is not None
    assert rdMolDescriptors.CalcMolFormula(mol) == EXPECTED_TRIPEPTIDE_FORMULA


def test_both_input_types_give_the_same_molecule(tripeptide_smiles):
    """The two input types must produce the very same structure."""
    from_list = assemble_peptide(tripeptide_smiles, input_type=0)
    from_codes = assemble_peptide("Ala-Gly-Ser", input_type=1)
    assert Chem.MolToSmiles(from_list) == Chem.MolToSmiles(from_codes)


def test_assembled_tripeptide_has_two_amide_bonds(tripeptide_smiles):
    """Two condensations must leave exactly two peptide bonds."""
    mol = assemble_peptide(tripeptide_smiles, input_type=0)
    amide = Chem.MolFromSmarts("[NX3][CX3](=[OX1])")
    assert len(mol.GetSubstructMatches(amide)) == 2


def test_single_residue_is_returned_unchanged(gly):
    """A one-residue "peptide" is just the free amino acid."""
    mol = assemble_peptide([gly], input_type=0)
    assert rdMolDescriptors.CalcMolFormula(mol) == "C2H5NO2"


def test_empty_input_returns_none():
    """An empty sequence has no molecule to build."""
    assert assemble_peptide([], input_type=0) is None
    assert assemble_peptide("", input_type=1) is None


def test_invalid_smiles_raises(tripeptide_smiles):
    """An unparsable residue must raise rather than return a broken molecule."""
    with pytest.raises(ValueError):
        assemble_peptide(["not_a_smiles"], input_type=0)


def test_unknown_three_letter_code_raises():
    """An unknown residue code must raise."""
    with pytest.raises(ValueError):
        assemble_peptide("Ala-Xyz", input_type=1)


def test_wrong_input_type_raises(tripeptide_smiles):
    """Mismatched input and input_type must raise a TypeError."""
    with pytest.raises(TypeError):
        assemble_peptide(tripeptide_smiles, input_type=1)
    with pytest.raises(TypeError):
        assemble_peptide("Ala-Gly", input_type=0)


def test_invalid_input_type_value_raises(tripeptide_smiles):
    """An input_type outside {0, 1} must raise a ValueError."""
    with pytest.raises(ValueError):
        assemble_peptide(tripeptide_smiles, input_type=7)


# ---------------------------------------------------------------------------
# Regiospecificity
#
# ``PEPTIDE_BOND_SMARTS`` matches any free acid against any free amine, so a
# sequence containing Asp, Glu or Lys could condense through a side chain and
# return a *branched* isomer with the right molecular formula and the right
# number of amide bonds. Counting amides is therefore not a test: the buggy
# output satisfies it too. These tests check connectivity instead, against an
# oracle built by splicing residue SMILES strings, which does not use the
# reaction machinery at all.
# ---------------------------------------------------------------------------

#: Sequences that returned a branched product from the old permissive default.
BRANCHING_REPRODUCERS = [
    "Ala-Glu-Ala-Ala-Ala",
    "Asp-Ala-Ala",
    "Glu-Ala-Gly-Ser-Lys",
    "Cys-Ala-Gly-Cys-Lys-Glu-Cys-Ala-Cys",
]

#: Sequences chosen to stress side-chain condensation: several Asp/Glu, a Lys
#: next to an Asp, reactive side chains at both termini, and a long chain.
BRANCHING_PANEL = BRANCHING_REPRODUCERS + [
    "Asp-Asp-Asp",
    "Glu-Glu-Glu-Glu",
    "Lys-Asp-Lys-Asp",
    "Asp-Lys-Glu-Lys-Asp",
    "Asp-Ala-Gly-Ser-Val-Leu-Glu",
    "Lys-Ala-Ala-Ala-Ala-Ala-Lys",
    "Glu-Asp-Ala-Lys-Gly-Glu-Ser-Asp-Ala-Lys",
    "-".join(THREE_LETTER_CODES),
]


def spliced_linear_peptide(codes):
    """
    Builds the expected linear peptide SMILES without any RDKit reaction.

    Every residue SMILES in the table is ``N<core>C(=O)O``, so the linear
    peptide is the cores joined by ``C(=O)N`` with a free N-terminus in front and
    a free acid behind. This is an independent oracle: it cannot be fooled by the
    same regiochemistry bug as the reaction, because it never chooses a site.

    Args:
        codes (list): 3-letter residue codes, N to C.

    Returns:
        str: The canonical SMILES of the expected linear peptide.
    """
    cores = []
    for code in codes:
        smiles = get_smiles_from_3L(code)
        assert smiles.startswith("N") and smiles.endswith("C(=O)O"), (
            f"residue template for {code} is not N<core>C(=O)O: {smiles}")
        cores.append(smiles[1:-len("C(=O)O")])
    return Chem.CanonSmiles("N" + "C(=O)N".join(cores) + "C(=O)O")


def side_chain_acid_count(mol):
    """
    Counts free side-chain carboxyls: an acid whose carbon is not an alpha-carboxyl.

    Args:
        mol (Chem.Mol): The molecule to inspect.

    Returns:
        int: The number of free carboxyl groups that are not alpha-carboxyls.
    """
    free_acid = Chem.MolFromSmarts("[CX3](=[OX1])[OX2H1]")
    alpha_acid = Chem.MolFromSmarts("[CX3;$([CX3]([OX2H1])(=[OX1])[CX4][NX3])](=[OX1])[OX2H1]")
    return (len(mol.GetSubstructMatches(free_acid))
            - len(mol.GetSubstructMatches(alpha_acid)))


def free_primary_side_chain_amine_count(mol):
    """
    Counts free Lys-like side-chain amines.

    A primary amine on an sp3 carbon that does not itself carry a carbonyl, so
    an alpha-amine -- free or already condensed -- is not counted.

    Args:
        mol (Chem.Mol): The molecule to inspect.

    Returns:
        int: The number of free side-chain primary amines.
    """
    pattern = Chem.MolFromSmarts(
        "[NX3;H2;!$([NX3][CX3]=[OX1]);!$([NX3]C=N);"
        "!$([NX3][CX4][CX3]=[OX1])][CX4]")
    return len(mol.GetSubstructMatches(pattern))


@pytest.mark.parametrize("sequence", BRANCHING_REPRODUCERS)
def test_reproducer_assembles_the_correct_linear_peptide(sequence):
    """
    Each known branching reproducer now yields the linear peptide.

    Connectivity is compared against the spliced oracle, so a branched isomer of
    the same formula and the same amide count cannot pass.
    """
    codes = sequence.split("-")
    mol = assemble_peptide(sequence, input_type=1)

    assert mol is not None
    assert Chem.MolToSmiles(mol) == spliced_linear_peptide(codes)
    assert len(Chem.GetMolFrags(mol)) == 1
    assert len(mol.GetSubstructMatches(Chem.MolFromSmarts(
        "[NX3][CX4][CX3](=[OX1])[NX3]"))) == len(codes) - 1
    assert side_chain_acid_count(mol) == sum(
        code in ("Asp", "Glu") for code in codes)
    assert free_primary_side_chain_amine_count(mol) == sum(
        code == "Lys" for code in codes)


@pytest.mark.parametrize("sequence", BRANCHING_PANEL)
def test_default_path_never_returns_a_branched_product(sequence):
    """
    No sequence in the stress panel may branch through a side chain.

    Multiple Asp/Glu, Lys adjacent to Asp, reactive side chains at both termini,
    a long chain, and the full canonical set in one peptide.
    """
    codes = sequence.split("-")
    mol = assemble_peptide(sequence, input_type=1)

    assert Chem.MolToSmiles(mol) == spliced_linear_peptide(codes)
    assert side_chain_acid_count(mol) == sum(
        code in ("Asp", "Glu") for code in codes)
    assert free_primary_side_chain_amine_count(mol) == sum(
        code == "Lys" for code in codes)


@pytest.mark.parametrize("sequence", BRANCHING_REPRODUCERS)
def test_legacy_path_still_reaches_the_old_behaviour(sequence):
    """
    ``backbone_only=False`` remains reachable, and still mis-assembles.

    The escape hatch exists only to reproduce output generated before the
    default changed; this pins that it is still the *old* behaviour, including
    the branching, rather than quietly becoming an alias of the correct path.
    """
    legacy = assemble_peptide(sequence, input_type=1, backbone_only=False)
    correct = assemble_peptide(sequence, input_type=1, backbone_only=True)

    assert legacy is not None
    assert Chem.MolToSmiles(legacy) != Chem.MolToSmiles(correct)
    assert rdMolDescriptors.CalcMolFormula(legacy) == rdMolDescriptors.CalcMolFormula(correct)


@pytest.mark.parametrize("code", UNREACTIVE_SIDE_CHAIN_CODES)
def test_backbone_and_legacy_paths_agree_without_a_reactive_side_chain(code):
    """
    The fix changes nothing for a residue with no side-chain acid or amine.

    Checked for every canonical residue other than Asp, Glu and Lys, in three
    positions, rather than assumed.
    """
    for sequence in (f"{code}-Ala-Gly", f"Ala-{code}-Gly", f"Gly-Ala-{code}"):
        backbone = assemble_peptide(sequence, input_type=1, backbone_only=True)
        legacy = assemble_peptide(sequence, input_type=1, backbone_only=False)
        assert Chem.MolToSmiles(backbone) == Chem.MolToSmiles(legacy), sequence


def test_both_input_types_honour_the_backbone_default(tripeptide_smiles):
    """
    The default applies to a SMILES list as much as to a 3-letter string.

    ``input_type=0`` was the path macrocyclization had to opt out of by hand.
    """
    sequence = "Asp-Ala-Lys"
    codes = sequence.split("-")
    smiles_list = [get_smiles_from_3L(code) for code in codes]

    from_codes = assemble_peptide(sequence, input_type=1)
    from_list = assemble_peptide(smiles_list, input_type=0)

    expected = spliced_linear_peptide(codes)
    assert Chem.MolToSmiles(from_codes) == expected
    assert Chem.MolToSmiles(from_list) == expected


def test_backbone_coupling_is_unambiguous_for_every_residue_pair():
    """
    Every dipeptide coupling has exactly one possible product.

    This is what licenses taking the single product instead of guessing at
    ``products[0][0]``: over all 400 ordered pairs of canonical residues the
    backbone reaction matches exactly one acid/amine pair.
    """
    reaction = AllChem.ReactionFromSmarts(BACKBONE_PEPTIDE_BOND_SMARTS)
    for first in THREE_LETTER_CODES:
        acid = Chem.MolFromSmiles(get_smiles_from_3L(first))
        for second in THREE_LETTER_CODES:
            amine = Chem.MolFromSmiles(get_smiles_from_3L(second))
            products = reaction.RunReactants((acid, amine))
            assert len(products) == 1, f"{first}-{second} gave {len(products)} matches"


def test_ambiguous_backbone_coupling_raises_instead_of_guessing():
    """
    An ambiguous step must fail loudly, not silently pick the first product.

    Fed a dipeptide-like residue with two free alpha-carboxyls, the reaction has
    two distinct products; the assembler must refuse rather than choose.
    """
    two_alpha_acids = "OC(=O)[C@@H](N)CCCC[C@@H](N)C(=O)O"
    with pytest.raises(RuntimeError, match="Ambiguous backbone coupling"):
        assemble_peptide([two_alpha_acids, get_smiles_from_3L("Ala")], input_type=0)
