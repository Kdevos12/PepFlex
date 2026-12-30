# -*- coding: utf-8 -*-

"""
Tests for peptide macrocyclization.

Every assertion here is about chemistry -- ring counts, ring sizes in atoms,
fragment counts, stereocentre assignments, which functional groups are left
free -- rather than about code having run. The ring sizes asserted are the ones
the chemistry predicts, derived in the module docstring of
``pepflex.peptide.macrocycle`` and written out again next to each test.
"""

import logging

import numpy as np
import pytest
from rdkit import Chem

from pepflex.core.operators import OPERATOR_REGISTRY
from pepflex.core.round import RoundProcessor
from pepflex.peptide import (AMINO_ACID_DF, Peptide, PeptideMutator, PeptidePoolManager,
                             assemble_peptide, backbone_residues, build_peptide_mol,
                             cyclize, cyclize_head_to_sidechain, cyclize_head_to_tail,
                             cyclize_sidechain_lactam, cyclize_sidechain_to_tail,
                             cyclize_state, cysteine_residue_indices,
                             enumerate_disulfide_pairings, form_disulfide,
                             is_cyclic_state, make_topology_token, open_state,
                             parse_topology_token, peptide_crossover, reduce_disulfides,
                             residue_count, split_state, topologies_of_state)
from pepflex.peptide.macrocycle import (CYCLIZATION_MODES, DEFAULT_MIN_RESIDUES,
                                        MACROCYCLE_OPERATOR_NAMES)

SEED = 20261226


def codes(sequence):
    """
    Converts a hyphenated 3-letter code string to a residue SMILES list.

    Args:
        sequence (str): Codes separated by hyphens, e.g. "Ala-Gly-Ser".

    Returns:
        list: The residue SMILES strings.
    """
    return [AMINO_ACID_DF.loc[code, "SMILES"] for code in sequence.split("-")]


def build(sequence):
    """
    Assembles a linear peptide from a hyphenated 3-letter code string.

    Args:
        sequence (str): Codes separated by hyphens.

    Returns:
        Chem.Mol: The assembled linear peptide.
    """
    return assemble_peptide(codes(sequence), input_type=0, backbone_only=True)


def cip_codes(mol):
    """
    Returns the multiset of CIP descriptors of a molecule's stereocentres.

    Atom indices necessarily change across a cyclization, because forming the
    amide deletes the acid's hydroxyl oxygen and RDKit renumbers. The invariant
    that matters chemically is therefore the *multiset of assignments*, plus the
    absence of any centre RDKit could no longer assign.

    Args:
        mol (Chem.Mol): The molecule to inspect.

    Returns:
        list: The sorted CIP codes of every assigned stereocentre.
    """
    copy = Chem.Mol(mol)
    Chem.AssignStereochemistry(copy, cleanIt=True, force=True)
    return sorted(atom.GetPropsAsDict()["_CIPCode"] for atom in copy.GetAtoms()
                  if atom.HasProp("_CIPCode"))


def unassigned_centres(mol):
    """
    Counts the potential stereocentres RDKit could not assign.

    Args:
        mol (Chem.Mol): The molecule to inspect.

    Returns:
        int: The number of unassigned stereocentres.
    """
    copy = Chem.Mol(mol)
    Chem.AssignStereochemistry(copy, cleanIt=True, force=True)
    return len(Chem.FindMolChiralCenters(copy, includeUnassigned=True,
                                         useLegacyImplementation=False)) - len(cip_codes(mol))


def ring_sizes(mol):
    """
    Returns the sizes, in atoms, of every ring of a molecule.

    Args:
        mol (Chem.Mol): The molecule to inspect.

    Returns:
        list: The sorted ring sizes.
    """
    return sorted(len(ring) for ring in mol.GetRingInfo().AtomRings())


#: The free alpha-amino group of an N-terminal residue.
FREE_N_TERMINUS = Chem.MolFromSmarts(
    "[NX3;H1,H2;!$([NX3][CX3]=[OX1]);!$([NX3]C=N);!$([n])][CX4][CX3](=[OX1])[#7,#8]")
#: The free alpha-carboxyl of a C-terminal residue.
FREE_C_TERMINUS = Chem.MolFromSmarts("[OX2H1][CX3;$([CX3](=[OX1])[CX4][NX3])](=[OX1])")


@pytest.fixture
def pentapeptide():
    """
    Returns the linear reference pentapeptide H-Ala-Gly-Ser-Leu-Val-OH.

    Returns:
        Chem.Mol: The assembled linear peptide.
    """
    return build("Ala-Gly-Ser-Leu-Val")


@pytest.fixture
def tetracysteine():
    """
    Returns a linear nonapeptide carrying four cysteines, at 0, 3, 6 and 8.

    Returns:
        Chem.Mol: The assembled linear peptide.
    """
    return build("Cys-Ala-Gly-Cys-Ala-Gly-Cys-Ala-Cys")


@pytest.fixture
def lys_glu():
    """
    Returns H-Lys-Ala-Gly-Ser-Glu-OH, a Lys/Glu pair at i and i+4.

    Returns:
        Chem.Mol: The assembled linear peptide.
    """
    return build("Lys-Ala-Gly-Ser-Glu")


# ---------------------------------------------------------------------------
# Head-to-tail
# ---------------------------------------------------------------------------

def test_head_to_tail_of_a_pentapeptide_is_a_fifteen_membered_macrolactam(pentapeptide):
    """
    cyclo(-Ala-Gly-Ser-Leu-Val-) must be one 15-membered ring and nothing else.

    Each residue puts three atoms into the ring -- N, C-alpha and the carbonyl
    carbon -- so five residues give 3 * 5 = 15. None of these five residues
    carries a ring of its own, so the linear peptide has zero rings and the
    product must have exactly one.
    """
    product = cyclize_head_to_tail(pentapeptide)

    assert product is not None
    assert pentapeptide.GetRingInfo().NumRings() == 0
    assert product.GetRingInfo().NumRings() == pentapeptide.GetRingInfo().NumRings() + 1
    assert ring_sizes(product) == [15]
    assert len(Chem.GetMolFrags(product)) == 1


def test_head_to_tail_consumes_both_termini(pentapeptide):
    """
    The macrolactam must leave no free alpha-amine and no free alpha-acid.

    Both are consumed by the condensation; a product that still shows either is
    a peptide that was not actually closed.
    """
    product = cyclize_head_to_tail(pentapeptide)

    assert pentapeptide.GetSubstructMatches(FREE_N_TERMINUS)
    assert pentapeptide.GetSubstructMatches(FREE_C_TERMINUS)
    assert product.GetSubstructMatches(FREE_N_TERMINUS) == ()
    assert product.GetSubstructMatches(FREE_C_TERMINUS) == ()


def test_head_to_tail_loses_exactly_one_water(pentapeptide):
    """Condensation must remove one O and two H, and no other atom."""
    product = cyclize_head_to_tail(pentapeptide)

    assert product.GetNumAtoms() == pentapeptide.GetNumAtoms() - 1
    assert (Chem.AddHs(product).GetNumAtoms()
            == Chem.AddHs(pentapeptide).GetNumAtoms() - 3)


@pytest.mark.parametrize("sequence,expected", [
    ("Ala-Gly-Ser-Leu", 12),
    ("Ala-Gly-Ser-Leu-Val", 15),
    ("Ala-Gly-Ser-Leu-Val-Ala", 18),
    ("Ala-Gly-Ser-Leu-Val-Ala-Gly", 21),
])
def test_head_to_tail_ring_size_is_three_atoms_per_residue(sequence, expected):
    """A head-to-tail macrolactam of n residues must be a 3n-membered ring."""
    product = cyclize_head_to_tail(build(sequence))

    assert product is not None
    assert ring_sizes(product) == [expected]


def test_head_to_tail_of_a_proline_peptide_fuses_the_pyrrolidine():
    """
    Proline contributes three macrocycle atoms like any residue, plus its ring.

    cyclo(-Pro-Ala-Gly-Ser-Val-) must therefore show a 15-membered macrocycle and
    proline's own 5-membered ring, and the two must share atoms rather than being
    separate fragments.
    """
    product = cyclize_head_to_tail(build("Pro-Ala-Gly-Ser-Val"))

    assert product is not None
    assert ring_sizes(product) == [5, 15]
    assert len(Chem.GetMolFrags(product)) == 1


@pytest.mark.parametrize("sequence", ["Ala-Gly", "Ala-Gly-Ser"])
def test_head_to_tail_of_a_too_short_peptide_returns_none(sequence):
    """
    Two and three residues are below the documented minimum and give None.

    A dipeptide would need a 6-membered diketopiperazine and a tripeptide a
    9-membered ring at the transannular-strain maximum. Neither is produced by
    macrolactamization, and neither may raise: a refused cyclization is an
    ordinary outcome.
    """
    assert cyclize_head_to_tail(build(sequence)) is None


def test_head_to_tail_minimum_is_configurable():
    """
    The default minimum is four residues, and it can be lowered deliberately.

    Passing ``min_residues=2`` is how a caller asks for a diketopiperazine, which
    is a real compound even though macrolactamization is not how it forms.
    """
    assert DEFAULT_MIN_RESIDUES == 4
    assert cyclize_head_to_tail(build("Ala-Gly-Ser"), min_residues=3) is not None
    product = cyclize_head_to_tail(build("Ala-Gly"), min_residues=2)
    assert product is not None
    assert ring_sizes(product) == [6]


def test_head_to_tail_respects_an_upper_bound(pentapeptide):
    """A residue count above max_residues is refused, not clipped."""
    assert cyclize_head_to_tail(pentapeptide, max_residues=4) is None
    assert cyclize_head_to_tail(pentapeptide, max_residues=5) is not None


def test_head_to_tail_min_residues_below_two_is_a_programming_error(pentapeptide):
    """Asking for a ring in a single residue is a bad parameter, so it raises."""
    with pytest.raises(ValueError):
        cyclize_head_to_tail(pentapeptide, min_residues=1)


def test_head_to_tail_accepts_a_mol_a_smiles_and_a_residue_list(pentapeptide):
    """The three accepted input forms must give the very same product."""
    reference = Chem.MolToSmiles(cyclize_head_to_tail(pentapeptide))

    from_smiles = cyclize_head_to_tail(Chem.MolToSmiles(pentapeptide))
    from_list = cyclize_head_to_tail(codes("Ala-Gly-Ser-Leu-Val"))

    assert Chem.MolToSmiles(from_smiles) == reference
    assert Chem.MolToSmiles(from_list) == reference


def test_head_to_tail_of_a_macrocycle_returns_none(pentapeptide):
    """
    A peptide already closed head to tail has no terminus left to close.

    It must be refused as an ordinary outcome, not raised on, because an
    operator may legitimately try the move twice.
    """
    once = cyclize_head_to_tail(pentapeptide)
    assert cyclize_head_to_tail(once) is None


# ---------------------------------------------------------------------------
# Stereochemistry
# ---------------------------------------------------------------------------

def test_the_reference_peptides_carry_the_stereocentres_we_claim(pentapeptide,
                                                                 tetracysteine, lys_glu):
    """
    The fixtures must really have assigned stereocentres, or the next test is
    vacuous: Ala-Gly-Ser-Leu-Val has four (glycine is achiral).
    """
    assert len(cip_codes(pentapeptide)) == 4
    assert len(cip_codes(tetracysteine)) == 7
    assert len(cip_codes(lys_glu)) == 4
    assert unassigned_centres(pentapeptide) == 0


def test_head_to_tail_preserves_every_stereocentre(pentapeptide):
    """
    Cyclization must neither drop nor scramble a configuration.

    This is the single most likely silent failure of a reaction-based
    implementation, so it is asserted on the real product: same number of
    assigned centres, same multiset of CIP codes, nothing left unassigned.
    """
    product = cyclize_head_to_tail(pentapeptide)

    assert cip_codes(product) == cip_codes(pentapeptide)
    assert len(cip_codes(product)) == 4
    assert unassigned_centres(product) == 0


def test_disulfide_preserves_every_stereocentre(tetracysteine):
    """A disulfide bridge must leave all seven alpha centres assigned."""
    product = form_disulfide(tetracysteine, (0, 3))

    assert cip_codes(product) == cip_codes(tetracysteine)
    assert unassigned_centres(product) == 0


def test_sidechain_lactam_preserves_every_stereocentre(lys_glu):
    """A side-chain lactam must leave all four alpha centres assigned."""
    product = cyclize_sidechain_lactam(lys_glu, 0, 4)

    assert cip_codes(product) == cip_codes(lys_glu)
    assert unassigned_centres(product) == 0


def test_head_to_sidechain_preserves_every_stereocentre(lys_glu):
    """A head-to-side-chain bridge must leave all four alpha centres assigned."""
    product = cyclize_head_to_sidechain(lys_glu, 4)

    assert cip_codes(product) == cip_codes(lys_glu)
    assert unassigned_centres(product) == 0


def test_sidechain_to_tail_preserves_every_stereocentre(lys_glu):
    """A side-chain-to-tail bridge must leave all four alpha centres assigned."""
    product = cyclize_sidechain_to_tail(lys_glu, 0)

    assert cip_codes(product) == cip_codes(lys_glu)
    assert unassigned_centres(product) == 0


def test_stereocentres_survive_a_peptide_of_every_chiral_residue():
    """
    A ten-residue peptide of ten different chiral residues closes unchanged.

    A per-atom check is impossible across the renumbering, so the invariant is
    the multiset of assignments plus the count of centres RDKit could not assign:
    cyclization must neither reassign a centre nor turn an assigned one into an
    unassigned one.
    """
    sequence = "Ala-Arg-Asn-Asp-Cys-Gln-Glu-His-Ile-Leu"
    linear = build(sequence)
    product = cyclize_head_to_tail(linear)

    assert product is not None
    assert len(cip_codes(linear)) >= 10
    assert cip_codes(product) == cip_codes(linear)
    assert unassigned_centres(product) == unassigned_centres(linear)


@pytest.mark.parametrize("code,expected_unassigned", [
    ("Ile", 0), ("Thr", 0), ("Leu", 0), ("Val", 0), ("Ala", 0),
])
def test_cyclization_never_creates_an_unassigned_stereocentre(code, expected_unassigned):
    """
    A residue's own unassigned centres are carried through, never added to.

    Isoleucine and threonine used to be stored in ``AMINO_ACID_DF`` without their
    beta-carbon configuration -- ``N[C@@H](C(C)CC)C(=O)O`` left CB as ``?`` --
    so a peptide containing either began life as an epimeric mixture and this
    test pinned one unassigned centre per such residue. The templates now carry
    the L configuration, (2S,3S) for Ile and (2S,3R) for Thr, so every canonical
    residue is fully specified and the expected count is zero throughout. The
    guarantee this module owes is unchanged: cyclization must not add a centre
    RDKit cannot assign. See ``tests/test_residue_stereochemistry.py`` for the
    CIP labels themselves.
    """
    linear = build("-".join([code] + ["Ala"] * 4))
    product = cyclize_head_to_tail(linear)

    assert unassigned_centres(linear) == expected_unassigned
    assert unassigned_centres(product) == expected_unassigned
    assert cip_codes(product) == cip_codes(linear)


# ---------------------------------------------------------------------------
# Backbone indexing
# ---------------------------------------------------------------------------

def test_backbone_walk_counts_residues_independently_of_atom_order(tetracysteine):
    """
    The walk must report nine residues for a nonapeptide.

    ``assemble_peptide`` renumbers its product on every condensation, so a
    residue index can only come from walking the backbone, never from an atom
    index.
    """
    residues = backbone_residues(tetracysteine)

    assert len(residues) == 9
    assert residue_count(tetracysteine) == 9
    assert all(set(entry) == {"n", "ca", "c"} for entry in residues)
    assert len({entry["ca"] for entry in residues}) == 9


def test_backbone_walk_refuses_a_head_to_tail_macrocycle(pentapeptide):
    """
    A closed macrolactam has no N-terminus, so positional indices are undefined.

    That is a caller error rather than a chemical outcome, so it raises.
    """
    macrocycle = cyclize_head_to_tail(pentapeptide)
    with pytest.raises(ValueError, match="N-terminal"):
        backbone_residues(macrocycle)


def test_cysteine_positions_are_found_by_position_not_by_atom(tetracysteine):
    """The four cysteines sit at positions 0, 3, 6 and 8."""
    assert cysteine_residue_indices(tetracysteine) == [0, 3, 6, 8]
    assert cysteine_residue_indices(build("Ala-Gly-Ser-Leu-Val")) == []


def test_a_bridged_cysteine_is_no_longer_free(tetracysteine):
    """After bridging 0 to 3 only positions 6 and 8 still offer a free thiol."""
    bridged = form_disulfide(tetracysteine, (0, 3))

    assert cysteine_residue_indices(bridged) == [6, 8]


# ---------------------------------------------------------------------------
# Disulfides
# ---------------------------------------------------------------------------

def test_four_cysteines_admit_exactly_three_distinct_pairings(tetracysteine):
    """
    The reason pairing is a required argument: four cysteines, three answers.

    Guessing one of the three would be a silent chemical error, so the API
    enumerates them instead.
    """
    pairings = enumerate_disulfide_pairings(tetracysteine)

    assert len(pairings) == 3
    assert set(pairings) == {((0, 3), (6, 8)), ((0, 6), (3, 8)), ((0, 8), (3, 6))}


def test_an_odd_number_of_cysteines_admits_no_complete_pairing():
    """Three cysteines cannot all be paired, so the enumeration is empty."""
    assert enumerate_disulfide_pairings(build("Cys-Ala-Cys-Ala-Cys")) == []


@pytest.mark.parametrize("pair,expected", [
    ((0, 3), 14),
    ((0, 6), 23),
    ((0, 8), 29),
    ((3, 6), 14),
    ((3, 8), 20),
    ((6, 8), 11),
])
def test_each_disulfide_gives_the_ring_size_the_chemistry_predicts(tetracysteine,
                                                                   pair, expected):
    """
    Cysteines i and j must give a 3*(j-i)+5-membered ring.

    The path is S-CH2-C-alpha(i), then three backbone atoms per intervening
    residue, then C-alpha(j)-CH2-S: 3*(j-i)+1 backbone atoms plus two CH2 and two
    S. An i,i+3 bridge is therefore 14-membered, which is the size seen in
    natural cystine loops.
    """
    product = form_disulfide(tetracysteine, pair)

    assert product is not None
    assert ring_sizes(product) == [expected]
    assert len(Chem.GetMolFrags(product)) == 1


@pytest.mark.parametrize("pairing", [((0, 3), (6, 8)), ((0, 6), (3, 8)), ((0, 8), (3, 6))])
def test_all_three_complete_pairings_build_two_bridges(tetracysteine, pairing):
    """
    Each of the three pairings must give two disulfides and two rings.

    Two bridges on one peptide is the point: a peptide with four cysteines is
    normally doubly bridged, and the two rings must both form in one call.
    """
    product = form_disulfide(tetracysteine, pairing)

    assert product is not None
    assert len(ring_sizes(product)) == 2
    assert len(product.GetSubstructMatches(Chem.MolFromSmarts("[SX2]-[SX2]"))) == 2
    assert cysteine_residue_indices(product) == []
    assert len(Chem.GetMolFrags(product)) == 1


def test_two_bridges_have_the_ring_sizes_the_chemistry_predicts(tetracysteine):
    """The 0-3 and 6-8 bridges must be 14- and 11-membered respectively."""
    product = form_disulfide(tetracysteine, [(0, 3), (6, 8)])

    assert ring_sizes(product) == [11, 14]


def test_a_pairing_on_a_non_cysteine_residue_raises(tetracysteine):
    """
    Requesting a bridge on an alanine is a programming error, not a failed
    reaction, so it raises rather than returning None.
    """
    with pytest.raises(ValueError, match="free thiols"):
        form_disulfide(tetracysteine, (1, 2))
    with pytest.raises(ValueError, match="free thiols"):
        form_disulfide(tetracysteine, (0, 1))


def test_a_pairing_outside_the_peptide_raises(tetracysteine):
    """A residue index beyond the sequence is a bad argument."""
    with pytest.raises(IndexError):
        form_disulfide(tetracysteine, (0, 99))


def test_a_pairing_of_a_residue_with_itself_raises(tetracysteine):
    """A cysteine cannot bridge to itself."""
    with pytest.raises(ValueError, match="itself"):
        form_disulfide(tetracysteine, (3, 3))


def test_an_empty_pairing_raises(tetracysteine):
    """The pairing is never inferred, so omitting it is an error."""
    with pytest.raises(ValueError, match="explicitly"):
        form_disulfide(tetracysteine, [])


def test_a_disulfide_below_the_ring_size_floor_is_refused():
    """
    Adjacent cysteines would need an 8-membered ring, and 9 is above that.

    The guard is a parameter, so the test pins the behaviour at both sides of the
    threshold rather than a hardcoded verdict.
    """
    peptide = build("Cys-Cys-Ala-Ala")

    assert form_disulfide(peptide, (0, 1), min_ring_size=9) is None
    assert form_disulfide(peptide, (0, 1), min_ring_size=8) is not None


def test_reducing_a_disulfide_restores_the_linear_peptide(tetracysteine):
    """
    S-S is the one bond whose opening is unambiguous, so it is reversible.

    Reduction must give back exactly the molecule the bridge was formed from.
    """
    bridged = form_disulfide(tetracysteine, [(0, 3), (6, 8)])
    reduced = reduce_disulfides(bridged)

    assert Chem.MolToSmiles(reduced) == Chem.MolToSmiles(tetracysteine)
    assert cip_codes(reduced) == cip_codes(tetracysteine)


def test_reducing_a_peptide_without_a_bridge_is_a_no_op(pentapeptide):
    """Nothing to reduce is an ordinary outcome, returning the input."""
    assert Chem.MolToSmiles(reduce_disulfides(pentapeptide)) == Chem.MolToSmiles(pentapeptide)


# ---------------------------------------------------------------------------
# Side-chain bridges
# ---------------------------------------------------------------------------

def test_lys_glu_i_i_plus_four_lactam_is_a_twenty_one_membered_ring(lys_glu):
    """
    The classical i,i+4 lactam staple: Lys(0) to Glu(4) is 21-membered.

    Thirteen backbone atoms span C-alpha(0) to C-alpha(4), plus five atoms of the
    lysine side chain beyond its alpha carbon (four carbons and the nitrogen) and
    three of the glutamate's (two carbons and the carbonyl): 13 + 5 + 3 = 21.
    """
    product = cyclize_sidechain_lactam(lys_glu, 0, 4)

    assert product is not None
    assert ring_sizes(product) == [21]
    assert len(Chem.GetMolFrags(product)) == 1
    assert product.GetNumAtoms() == lys_glu.GetNumAtoms() - 1


def test_lys_asp_i_i_plus_four_lactam_is_one_atom_smaller():
    """Aspartate's side chain is a methylene shorter, so the ring is 20."""
    product = cyclize_sidechain_lactam(build("Lys-Ala-Gly-Ser-Asp"), 0, 4)

    assert product is not None
    assert ring_sizes(product) == [20]


def test_the_lactam_leaves_both_termini_free(lys_glu):
    """
    A side-chain staple must not touch the backbone termini.

    That is exactly what distinguishes it from head-to-tail: the peptide stays a
    linear chain with a bridge across it.
    """
    product = cyclize_sidechain_lactam(lys_glu, 0, 4)

    assert len(product.GetSubstructMatches(FREE_N_TERMINUS)) == 1
    assert len(product.GetSubstructMatches(FREE_C_TERMINUS)) == 1


def test_the_lactam_direction_is_free():
    """Glu(0)/Lys(4) must give the same 21-membered ring as Lys(0)/Glu(4)."""
    product = cyclize_sidechain_lactam(build("Glu-Ala-Gly-Ser-Lys"), 4, 0)

    assert product is not None
    assert ring_sizes(product) == [21]


def test_a_lactam_on_a_residue_without_the_right_side_chain_raises(lys_glu):
    """Asking alanine for an amine or an acid is a programming error."""
    with pytest.raises(ValueError, match="primary amine"):
        cyclize_sidechain_lactam(lys_glu, 1, 4)
    with pytest.raises(ValueError, match="carboxylic acid"):
        cyclize_sidechain_lactam(lys_glu, 0, 1)


def test_a_lactam_between_one_residue_and_itself_raises(lys_glu):
    """A bridge needs two residues."""
    with pytest.raises(ValueError, match="two different residues"):
        cyclize_sidechain_lactam(lys_glu, 0, 0)


def test_head_to_sidechain_is_seventeen_membered_for_glu_at_four(lys_glu):
    """
    N-terminus to Glu(4) gives 3*4+5 = 17 atoms, and leaves the C-terminus free.

    Fourteen backbone atoms run from the N-terminal nitrogen to C-alpha(4), plus
    three glutamate side-chain atoms.
    """
    product = cyclize_head_to_sidechain(lys_glu, 4)

    assert product is not None
    assert ring_sizes(product) == [17]
    assert product.GetSubstructMatches(FREE_N_TERMINUS) == ()
    assert len(product.GetSubstructMatches(FREE_C_TERMINUS)) == 1


def test_sidechain_to_tail_is_nineteen_membered_for_lys_at_zero(lys_glu):
    """
    Lys(0) to the C-terminus of a pentapeptide gives 3*4+7 = 19 atoms.

    Twelve backbone atoms run from C-alpha(0) to the C-terminal carbonyl, plus
    the lysine's five side-chain atoms and its alpha carbon. The N-terminus stays
    free.
    """
    product = cyclize_sidechain_to_tail(lys_glu, 0)

    assert product is not None
    assert ring_sizes(product) == [19]
    assert len(product.GetSubstructMatches(FREE_N_TERMINUS)) == 1
    assert product.GetSubstructMatches(FREE_C_TERMINUS) == ()


def test_head_to_sidechain_on_residue_zero_raises(lys_glu):
    """Residue 0 cannot donate both the N-terminal amine and the side-chain acid."""
    with pytest.raises(ValueError, match="N-terminal amine"):
        cyclize_head_to_sidechain(lys_glu, 0)


def test_sidechain_to_tail_on_the_last_residue_raises(lys_glu):
    """The C-terminal residue cannot donate both the acid and the side-chain amine."""
    with pytest.raises(ValueError, match="alpha-carboxyl"):
        cyclize_sidechain_to_tail(lys_glu, 4)


# ---------------------------------------------------------------------------
# The mode dispatcher
# ---------------------------------------------------------------------------

def test_every_advertised_mode_is_dispatchable(lys_glu):
    """All five advertised modes must reach an implementation."""
    assert set(CYCLIZATION_MODES) == {"head_to_tail", "disulfide", "sidechain_lactam",
                                      "head_to_sidechain", "sidechain_to_tail"}
    assert cyclize(lys_glu, "head_to_tail") is not None
    assert cyclize(lys_glu, "sidechain_lactam", amine_residue=0, acid_residue=4) is not None
    assert cyclize(lys_glu, "head_to_sidechain", acid_residue=4) is not None
    assert cyclize(lys_glu, "sidechain_to_tail", amine_residue=0) is not None
    assert cyclize(build("Cys-Ala-Gly-Cys"), "disulfide", pairs=(0, 3)) is not None


def test_an_unknown_mode_raises(lys_glu):
    """A mode name that does not exist is a programming error."""
    with pytest.raises(ValueError, match="Unknown cyclization mode"):
        cyclize(lys_glu, "ring_closing_metathesis")


def test_an_unsupported_input_type_raises():
    """Only a Mol, a SMILES string or a residue list are accepted."""
    with pytest.raises(TypeError):
        cyclize_head_to_tail(42)


def test_an_unparseable_smiles_is_an_ordinary_failure():
    """A broken SMILES returns None rather than raising."""
    assert cyclize_head_to_tail("this is not a smiles") is None


# ---------------------------------------------------------------------------
# The evolvable state
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode,indices,token", [
    ("head_to_tail", (), "!topology:head_to_tail"),
    ("disulfide", (0, 3), "!topology:disulfide:0-3"),
    ("disulfide", (3, 0), "!topology:disulfide:0-3"),
    ("sidechain_lactam", (0, 4), "!topology:sidechain_lactam:0-4"),
    ("head_to_sidechain", (4,), "!topology:head_to_sidechain:4"),
    ("sidechain_to_tail", (0,), "!topology:sidechain_to_tail:0"),
])
def test_topology_tokens_round_trip_through_their_grammar(mode, indices, token):
    """A token must encode and decode to the same mode and indices."""
    assert make_topology_token(mode, *indices) == token
    assert parse_topology_token(token) == (mode, tuple(sorted(indices)))


def test_a_token_can_never_be_mistaken_for_a_residue():
    """
    The prefix must not parse as a SMILES, or a state would be ambiguous.

    This is the whole reason ``!`` was chosen.
    """
    assert Chem.MolFromSmiles(make_topology_token("head_to_tail")) is None


@pytest.mark.parametrize("mode,indices", [
    ("head_to_tail", (0,)),
    ("disulfide", (0,)),
    ("disulfide", (0, 0)),
    ("sidechain_lactam", (0, 1, 2)),
    ("head_to_sidechain", ()),
    ("nonsense", ()),
])
def test_a_malformed_token_request_raises(mode, indices):
    """Wrong mode or wrong index count is a programming error."""
    with pytest.raises(ValueError):
        make_topology_token(mode, *indices)


def test_a_linear_state_is_byte_identical_to_what_it_always_was(pentapeptide):
    """
    A linear peptide must carry no token, so no existing code path changes.

    This is the compatibility guarantee the whole representation rests on.
    """
    residues = codes("Ala-Gly-Ser-Leu-Val")
    peptide = Peptide(smiles_sequence=list(residues))

    assert peptide.get_state() == residues
    assert peptide.smiles_sequence == residues
    assert peptide.length == 5
    assert peptide.one_letter_sequence == "AGSLV"
    assert peptide.topology == ()
    assert peptide.is_cyclic is False
    assert is_cyclic_state(peptide.get_state()) is False


def test_a_cyclic_state_keeps_its_residues_clean():
    """
    The token must not leak into the residue list or the derived sequences.

    A macrocyclic pentapeptide is still five residues long and still reads AGSLV.
    """
    state = cyclize_state(codes("Ala-Gly-Ser-Leu-Val"), "head_to_tail")[0]
    peptide = Peptide(smiles_sequence=state)

    assert peptide.smiles_sequence == codes("Ala-Gly-Ser-Leu-Val")
    assert peptide.length == 5
    assert peptide.one_letter_sequence == "AGSLV"
    assert peptide.topology == ("!topology:head_to_tail",)
    assert peptide.is_cyclic is True
    assert peptide.get_state() == state


def test_a_cyclic_peptide_survives_a_dict_round_trip():
    """Serialization must not lose the ring, nor add a column."""
    state = cyclize_state(codes("Ala-Gly-Ser-Leu-Val"), "head_to_tail")[0]
    peptide = Peptide(smiles_sequence=state)

    restored = Peptide.from_dict(peptide.to_dict())

    assert restored.get_state() == state
    assert restored.topology == peptide.topology
    assert restored.one_letter_sequence == "AGSLV"


def test_cyclize_state_proves_the_bond_before_recording_it():
    """
    A state is only returned if the molecule it describes actually builds.

    A three-residue peptide cannot close head to tail, so no token is emitted --
    an empty list, the operator contract's ordinary failure signal.
    """
    assert cyclize_state(codes("Ala-Gly-Ser"), "head_to_tail") == []
    assert cyclize_state(codes("Ala-Gly-Ser-Leu-Val"), "head_to_tail") != []


def test_cyclize_state_refuses_to_record_the_same_bond_twice():
    """A bond already declared is not a change, so nothing is returned."""
    state = cyclize_state(codes("Ala-Gly-Ser-Leu-Val"), "head_to_tail")[0]

    assert cyclize_state(state, "head_to_tail") == []


def test_cyclize_state_refuses_a_disulfide_where_there_is_no_cysteine():
    """A bridge the chemistry cannot make must not be recorded in the state."""
    assert cyclize_state(codes("Ala-Gly-Ser-Leu-Val"), "disulfide", 0, 3) == []


def test_build_peptide_mol_realizes_every_declared_bond():
    """
    The state-to-molecule bridge must reproduce exactly the direct chemistry.

    This is what makes the token more than a label.
    """
    residues = codes("Cys-Ala-Gly-Cys-Ala-Gly-Cys-Ala-Cys")
    state = list(residues) + [make_topology_token("disulfide", 0, 3),
                              make_topology_token("disulfide", 6, 8)]

    built = build_peptide_mol(state)
    direct = form_disulfide(residues, [(0, 3), (6, 8)])

    assert Chem.MolToSmiles(built) == Chem.MolToSmiles(direct)
    assert ring_sizes(built) == [11, 14]


def test_build_peptide_mol_applies_head_to_tail_last():
    """
    An index-bearing bridge must be formed while the N-terminus still exists.

    Head-to-tail destroys the free N-terminus that positional indexing walks
    from, so a state combining a disulfide with head-to-tail only builds if the
    disulfide is made first. The token order in the state must not matter.

    The product is bicyclic, so RDKit's smallest set of smallest rings no longer
    contains the 18-membered macrolactam: the 0-3 disulfide bridges it into two
    14-membered rings. Ten of the eighteen macrolactam atoms lie on the C-alpha(0)
    to C-alpha(3) arc and ten on the complementary arc, and each arc plus the
    two methylenes and two sulfurs of the bridge is 14.
    """
    residues = codes("Cys-Ala-Gly-Cys-Ala-Gly")
    head_first = list(residues) + [make_topology_token("head_to_tail"),
                                   make_topology_token("disulfide", 0, 3)]
    bridge_first = list(residues) + [make_topology_token("disulfide", 0, 3),
                                     make_topology_token("head_to_tail")]

    built = build_peptide_mol(head_first)

    assert built is not None
    assert Chem.MolToSmiles(built) == Chem.MolToSmiles(build_peptide_mol(bridge_first))
    assert ring_sizes(built) == [14, 14]
    assert len(built.GetSubstructMatches(Chem.MolFromSmarts("[SX2]-[SX2]"))) == 1
    assert built.GetSubstructMatches(FREE_N_TERMINUS) == ()
    assert built.GetSubstructMatches(FREE_C_TERMINUS) == ()


def test_build_peptide_mol_refuses_a_self_contradictory_state():
    """
    Head-to-tail and a terminal side-chain bridge would need one terminus twice.

    A hand-written state is data, so this is an ordinary failure, not a raise.
    """
    state = codes("Lys-Ala-Gly-Ser-Glu") + [make_topology_token("head_to_tail"),
                                            make_topology_token("head_to_sidechain", 4)]

    assert build_peptide_mol(state) is None


def test_build_peptide_mol_of_an_empty_state_is_none():
    """Nothing to build is None, matching assemble_peptide's own convention."""
    assert build_peptide_mol([]) is None
    assert build_peptide_mol([make_topology_token("head_to_tail")]) is None


def test_topologies_of_state_decodes_every_token():
    """Reading back a state must give the bonds that were written into it."""
    state = codes("Cys-Ala-Gly-Cys") + [make_topology_token("disulfide", 0, 3)]

    assert topologies_of_state(state) == (("disulfide", (0, 3)),)
    assert split_state(state) == (codes("Cys-Ala-Gly-Cys"),
                                  ("!topology:disulfide:0-3",))


# ---------------------------------------------------------------------------
# Round trip
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sequence,mode,indices", [
    ("Ala-Gly-Ser-Leu-Val", "head_to_tail", ()),
    ("Cys-Ala-Gly-Cys", "disulfide", (0, 3)),
    ("Lys-Ala-Gly-Ser-Glu", "sidechain_lactam", (0, 4)),
    ("Lys-Ala-Gly-Ser-Glu", "head_to_sidechain", (4,)),
    ("Lys-Ala-Gly-Ser-Glu", "sidechain_to_tail", (0,)),
])
def test_cyclize_then_open_returns_the_original_state(sequence, mode, indices):
    """
    Closing and reopening must give back a state *equal* to the original.

    This is exact rather than approximate because the residue list is never
    altered by cyclization: only a token is added, and opening removes it. An
    implementation that represented the macrocycle as a flat molecular graph
    could not do this -- reopening cyclo(-Ala-Gly-Ser-Leu-Val-) is a choice
    between five chemically indistinguishable backbone amides and five different
    linear sequences.
    """
    original = codes(sequence)
    closed = cyclize_state(original, mode, *indices)

    assert closed, f"{mode} did not apply to {sequence}"
    assert is_cyclic_state(closed[0])

    reopened = open_state(closed[0])

    assert reopened == [original]
    assert Peptide(smiles_sequence=reopened[0]).get_state() == original


def test_opening_a_linear_state_is_an_ordinary_no_op():
    """There is nothing to open, so the operator contract says: empty list."""
    assert open_state(codes("Ala-Gly-Ser-Leu-Val")) == []


def test_opening_can_select_one_bond_by_mode():
    """With two bonds declared, only the requested one is removed."""
    residues = codes("Cys-Ala-Gly-Cys-Ala-Gly")
    state = list(residues) + [make_topology_token("disulfide", 0, 3),
                              make_topology_token("head_to_tail")]

    opened = open_state(state, mode="head_to_tail")[0]

    assert opened == list(residues) + [make_topology_token("disulfide", 0, 3)]
    assert open_state(state, mode="sidechain_lactam") == []


def test_opening_with_an_unknown_mode_raises():
    """A mode that does not exist is a programming error."""
    with pytest.raises(ValueError, match="Unknown cyclization mode"):
        open_state(codes("Ala-Gly"), mode="nonsense")


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key", MACROCYCLE_OPERATOR_NAMES)
def test_each_operator_is_registered_and_resolves(key):
    """Each advertised key must resolve to a callable carrying that name."""
    operator = OPERATOR_REGISTRY.resolve(key)

    assert callable(operator)
    assert OPERATOR_REGISTRY.get(key) is operator
    assert operator.name == key


def test_the_advertised_operator_keys_are_the_three_we_document():
    """The registry keys are part of the public API and must stay stable."""
    assert MACROCYCLE_OPERATOR_NAMES == ("peptide_cyclize", "peptide_open_macrocycle",
                                         "peptide_introduce_cysteine_pair")


def test_the_cyclize_operator_produces_a_cyclic_child():
    """The operator must emit a peptide whose state declares a ring."""
    parent = Peptide(smiles_sequence=codes("Ala-Gly-Ser-Leu-Val"))
    children = OPERATOR_REGISTRY.get("peptide_cyclize")(parent, np.random.default_rng(SEED))

    assert len(children) == 1
    child = children[0]
    assert child.is_cyclic
    assert child.smiles_sequence == parent.smiles_sequence
    assert child.individual_id != parent.individual_id
    assert build_peptide_mol(child.get_state()) is not None


def test_the_cyclize_operator_declines_a_peptide_that_is_too_short():
    """A dipeptide cannot be closed, so the operator yields nothing."""
    parent = Peptide(smiles_sequence=codes("Ala-Gly"))

    assert OPERATOR_REGISTRY.get("peptide_cyclize")(
        parent, np.random.default_rng(SEED)) == []


def test_the_cyclize_operator_can_be_forced_to_a_disulfide():
    """With two cysteines present, the disulfide mode must be reachable."""
    parent = Peptide(smiles_sequence=codes("Cys-Ala-Gly-Cys-Ala"))
    children = OPERATOR_REGISTRY.get("peptide_cyclize")(
        parent, np.random.default_rng(SEED), mode="disulfide")

    assert len(children) == 1
    assert topologies_of_state(children[0].get_state()) == (("disulfide", (0, 3)),)


def test_the_cyclize_operator_rejects_a_mode_it_cannot_choose_indices_for():
    """
    A side-chain lactam needs explicit indices, which an operator cannot invent.

    Saying so is better than guessing a pair.
    """
    parent = Peptide(smiles_sequence=codes("Lys-Ala-Gly-Ser-Glu"))
    with pytest.raises(ValueError, match="explicit residue indices"):
        OPERATOR_REGISTRY.get("peptide_cyclize")(
            parent, np.random.default_rng(SEED), mode="sidechain_lactam")


def test_the_open_operator_undoes_the_cyclize_operator():
    """
    Evolution must be able to reverse a move, exactly.

    Without this the population ratchets into one topology and can no longer
    compare a constrained analogue with its linear parent.
    """
    rng = np.random.default_rng(SEED)
    parent = Peptide(smiles_sequence=codes("Ala-Gly-Ser-Leu-Val"))

    cyclic = OPERATOR_REGISTRY.get("peptide_cyclize")(parent, rng)[0]
    linear = OPERATOR_REGISTRY.get("peptide_open_macrocycle")(cyclic, rng)[0]

    assert linear.get_state() == parent.get_state()
    assert linear.is_cyclic is False


def test_the_open_operator_declines_a_linear_peptide():
    """Nothing to undo is an ordinary outcome."""
    parent = Peptide(smiles_sequence=codes("Ala-Gly-Ser-Leu-Val"))

    assert OPERATOR_REGISTRY.get("peptide_open_macrocycle")(
        parent, np.random.default_rng(SEED)) == []


def test_the_cysteine_pair_operator_enables_a_later_bridge():
    """
    The companion move: seed a pair, then the bridge becomes available.

    A peptide with no cysteine can never acquire a disulfide, so the GA needs a
    way in.
    """
    rng = np.random.default_rng(SEED)
    parent = Peptide(smiles_sequence=codes("Ala-Gly-Ser-Leu-Val"))

    child = OPERATOR_REGISTRY.get("peptide_introduce_cysteine_pair")(parent, rng)[0]

    assert child.one_letter_sequence.count("C") == 2
    assert child.length == parent.length
    assert len(cysteine_residue_indices(child.smiles_sequence)) == 2
    assert OPERATOR_REGISTRY.get("peptide_cyclize")(child, rng, mode="disulfide")


def test_the_cysteine_pair_operator_declines_a_short_or_cyclic_peptide():
    """Too short to place the pair, or cyclic, both yield nothing."""
    rng = np.random.default_rng(SEED)
    operator = OPERATOR_REGISTRY.get("peptide_introduce_cysteine_pair")

    assert operator(Peptide(smiles_sequence=codes("Ala-Gly")), rng, separation=3) == []
    cyclic = Peptide(smiles_sequence=cyclize_state(
        codes("Ala-Gly-Ser-Leu-Val"), "head_to_tail")[0])
    assert operator(cyclic, rng) == []


@pytest.mark.parametrize("key", MACROCYCLE_OPERATOR_NAMES)
def test_every_operator_carries_the_round_pipeline_adapter(key):
    """
    Each operator must work as a bare ``apply_mutations(state) -> state`` step.

    That adapter is how ``RoundProcessor`` drives a mutation step, and an
    operator missing ``individual_cls`` would raise there rather than mutate.
    """
    operator = OPERATOR_REGISTRY.get(key)
    operator.rng = np.random.default_rng(SEED)
    state = cyclize_state(codes("Cys-Ala-Gly-Cys-Ala-Gly"), "head_to_tail")[0]

    result = operator.apply_mutations(list(state))

    assert isinstance(result, list)
    assert all(isinstance(item, str) for item in result)


def test_the_cyclize_operator_is_reproducible_from_a_seed():
    """The same seed must give the same child state, twice in a row."""
    parent = Peptide(smiles_sequence=codes("Cys-Ala-Gly-Cys-Ala-Gly"))
    operator = OPERATOR_REGISTRY.get("peptide_cyclize")

    first = operator(parent, np.random.default_rng(SEED))[0].get_state()
    second = operator(parent, np.random.default_rng(SEED))[0].get_state()

    assert first == second


# ---------------------------------------------------------------------------
# A real round
# ---------------------------------------------------------------------------

def test_a_round_processor_round_turns_some_linear_peptides_cyclic():
    """
    The operators must drive a real round: a pool of linear peptides goes in,
    some come out cyclic, and no stage reports an error.
    """
    rng = np.random.default_rng(SEED)
    processor = RoundProcessor(rng=rng)
    operator = OPERATOR_REGISTRY.get("peptide_cyclize")
    operator.rng = rng
    processor.add_pipeline_step('mutation', processor._execute_mutation_step, 'Cyclize',
                                mutator=operator, probability_of_application=1.0)

    pool = PeptidePoolManager()
    for length in range(5, 13):
        pool.add_peptide(Peptide(smiles_sequence=codes("-".join(["Ala", "Gly", "Ser",
                                                                 "Leu", "Val"][:5]
                                                                * (length // 5) + ["Ala"]
                                                                * (length % 5)))))

    output, logs = processor.run_round(pool, round_name="Macrocyclization")

    assert not any("Error" in stage for stage in logs["stage"])
    individuals = output.get_all_individuals()
    assert len(individuals) == 8
    assert any(peptide.is_cyclic for peptide in individuals)
    assert all(build_peptide_mol(peptide.get_state()) is not None
               for peptide in individuals if peptide.is_cyclic)


def test_a_round_can_open_macrocycles_again():
    """
    A round built from the opening operator must linearize a cyclic pool.

    Evolution needs the move to be available in a pipeline, not only by hand.
    """
    rng = np.random.default_rng(SEED)
    processor = RoundProcessor(rng=rng)
    operator = OPERATOR_REGISTRY.get("peptide_open_macrocycle")
    operator.rng = rng
    processor.add_pipeline_step('mutation', processor._execute_mutation_step, 'Open',
                                mutator=operator, probability_of_application=1.0)

    pool = PeptidePoolManager()
    for _ in range(4):
        pool.add_peptide(Peptide(smiles_sequence=cyclize_state(
            codes("Ala-Gly-Ser-Leu-Val"), "head_to_tail")[0]))

    output, logs = processor.run_round(pool, round_name="Linearization")

    assert not any("Error" in stage for stage in logs["stage"])
    assert all(not peptide.is_cyclic for peptide in output.get_all_individuals())


def test_a_two_step_round_cyclizes_then_opens_without_error():
    """Both operators in one pipeline must coexist and leave no error stage."""
    rng = np.random.default_rng(SEED)
    processor = RoundProcessor(rng=rng)
    for name, key in (("Cyclize", "peptide_cyclize"), ("Open", "peptide_open_macrocycle")):
        operator = OPERATOR_REGISTRY.get(key)
        operator.rng = rng
        processor.add_pipeline_step('mutation', processor._execute_mutation_step, name,
                                    mutator=operator, probability_of_application=0.5)

    pool = PeptidePoolManager()
    for _ in range(6):
        pool.add_peptide(Peptide(smiles_sequence=codes("Ala-Gly-Ser-Leu-Val-Ala")))

    output, logs = processor.run_round(pool, round_name="Both")

    assert not any("Error" in stage for stage in logs["stage"])
    assert output.get_pool_size() == 6


# ---------------------------------------------------------------------------
# The existing peptide operators
# ---------------------------------------------------------------------------

def test_the_twelve_sequence_rules_are_unaffected_on_a_linear_peptide():
    """
    A linear state must behave exactly as it always did.

    The regression this guards against is the topology split touching a state
    that carries no token.
    """
    from pepflex.peptide import PREDEFINED_MUTATION_TYPES

    sequence = codes("Ala-Gly-Ser-Leu-Val")
    target = AMINO_ACID_DF.loc[["Trp"]]
    changed = []
    for mutation_type in PREDEFINED_MUTATION_TYPES:
        for seed in range(8):
            mutator = PeptideMutator(rng=np.random.default_rng(seed))
            mutator.add_mutation_rule(mutation_type, 1.0, target_amino_acids_df=target)
            result = mutator.apply_mutations(sequence)
            assert all(not item.startswith("!topology:") for item in result)
            if result != sequence:
                changed.append(mutation_type)
                break
    assert set(changed) == set(PREDEFINED_MUTATION_TYPES)


def test_a_sequence_rule_refuses_a_cyclic_peptide_explicitly(caplog):
    """
    A macrocycle must make a sequence rule say so, not quietly renumber.

    Deleting a bridged cysteine or shifting the positions a bridge refers to
    would leave the state declaring a bond that no longer exists, so the rules
    refuse and return the state untouched -- with an error in the log naming the
    topology, so the refusal is visible rather than silent.
    """
    state = codes("Cys-Ala-Gly-Cys-Ala") + [make_topology_token("disulfide", 0, 3)]
    mutator = PeptideMutator(rng=np.random.default_rng(SEED))
    mutator.add_mutation_rule('n_terminal_suppression', 1.0)

    with caplog.at_level(logging.ERROR, logger="pepflex.peptide.mutators"):
        result = mutator.apply_mutations(state)

    assert result == state
    assert any("macrocyclic" in record.message for record in caplog.records)
    assert any("!topology:disulfide:0-3" in record.getMessage()
               for record in caplog.records)


def test_a_cyclic_individual_is_not_corrupted_by_a_round_of_sequence_rules():
    """
    Driving the sequence mutator over a cyclic state must change nothing.

    The round processor compares states before and after, so a refusal shows up
    as "no mutation" rather than as a corrupted individual.
    """
    state = cyclize_state(codes("Ala-Gly-Ser-Leu-Val"), "head_to_tail")[0]
    mutator = PeptideMutator(rng=np.random.default_rng(SEED))
    for mutation_type in ('intra_sequence_suppression', 'c_terminal_addition',
                          'segment_inversion'):
        mutator.add_mutation_rule(mutation_type, 1.0)

    assert mutator.apply_mutations(state) == state
    assert build_peptide_mol(state) is not None


def test_crossover_strips_the_ring_and_says_so(caplog):
    """
    A crossover with a macrocyclic parent must give linear children.

    Which backbone bond of a head-to-tail macrocycle the cut corresponds to is
    undefined, and a bridge's positions are renumbered by the splice, so a ring
    is not inheritable. Dropping it is correct; dropping it silently is not.
    """
    cyclic = codes("Ala-Gly-Ser-Leu-Val") + [make_topology_token("head_to_tail")]
    linear = codes("Trp-Trp-Trp-Trp")

    with caplog.at_level(logging.INFO, logger="pepflex.peptide.mutators"):
        first, second = peptide_crossover(cyclic, linear, rng=np.random.default_rng(SEED))

    assert all(not is_cyclic_state(child) for child in (first, second))
    assert len(first) + len(second) == 9
    assert any("macrocyclic" in record.getMessage() for record in caplog.records)
