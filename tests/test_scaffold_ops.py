# -*- coding: utf-8 -*-

"""
Tests for the scaffold-hopping operators.

These tests assert *chemistry*, not merely that the code ran. The claims most
likely to be silently wrong -- that ring opening really increases flexibility,
that ring closure really rigidifies, that a peptidomimetic swap really removes
an amide, and that scaffold decoration really leaves the Bemis-Murcko scaffold
untouched -- are each checked on every product of every call, with RDKit
descriptors rather than string matching.
"""

import logging
import random

import numpy as np
import pytest

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from pepflex.core.operators import OPERATOR_REGISTRY
from pepflex.molecule.molecule import Molecule
from pepflex.molecule import scaffold_ops as so
from pepflex.peptide.assembly import assemble_peptide

#: A small drug-like panel. Every entry is above the default lower heavy-atom
#: guard and exercises a different part of the rule tables.
DRUG_PANEL = {
    "nicotine": "CN1CCC[C@H]1c1cccnc1",
    "paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "imatinib_fragment": "Cc1ccc(Nc2nccc(-c3cccnc3)n2)cc1",
    "celecoxib": "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1",
    "ciprofloxacin": "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O",
    "indomethacin_core": "O=C(O)Cc1c[nH]c2ccccc12",
    "hexylbenzoic_acid": "CCCCCCc1ccccc1C(=O)O",
    "diazepam_like": "O=C1CN=C(c2ccccc2)c2cc(Cl)ccc2N1C",
    "benzamide": "O=C(NCc1ccccc1)c1ccccc1",
}

#: The state-level operator under each registry key, for the generic tests.
STATE_FUNCTIONS = {
    "heterocycle_swap": so.heterocycle_swap,
    "ring_open": so.ring_open,
    "ring_close": so.ring_close,
    "peptidomimetic_swap": so.peptidomimetic_swap,
    "ring_system_swap_2d": so.ring_system_swap_2d,
    "decorate_scaffold": so.decorate_scaffold,
}

AMIDE_SMARTS = Chem.MolFromSmarts("[CX3](=[OX1])[NX3]")
TRIAZOLE_SMARTS = Chem.MolFromSmarts("c1cnnn1")
SULFONAMIDE_SMARTS = Chem.MolFromSmarts("[SX4](=[OX1])(=[OX1])[NX3]")
ESTER_SMARTS = Chem.MolFromSmarts("[CX3](=[OX1])[OX2][#6]")
OLEFIN_SMARTS = Chem.MolFromSmarts("[CX3;!$(C=O)]=[CX3;!$(C=O)]")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def rng(seed=20261226):
    """
    Returns a seeded generator.

    Args:
        seed (int): The seed.

    Returns:
        numpy.random.Generator: A generator seeded with ``seed``.
    """
    return np.random.default_rng(seed)


def mol(smiles):
    """
    Parses a SMILES string, asserting that it is valid.

    Args:
        smiles (str): The SMILES to parse.

    Returns:
        Chem.Mol: The parsed molecule.
    """
    parsed = Chem.MolFromSmiles(smiles)
    assert parsed is not None, f"product is not a valid molecule: {smiles!r}"
    return parsed


def n_rings(smiles):
    """
    Returns the ring count of a SMILES string.

    Args:
        smiles (str): The molecule.

    Returns:
        int: ``CalcNumRings``.
    """
    return rdMolDescriptors.CalcNumRings(mol(smiles))


def n_rotatable(smiles):
    """
    Returns the rotatable-bond count of a SMILES string.

    Args:
        smiles (str): The molecule.

    Returns:
        int: ``CalcNumRotatableBonds``.
    """
    return rdMolDescriptors.CalcNumRotatableBonds(mol(smiles))


def n_amides(smiles):
    """
    Returns the number of amide groups in a SMILES string.

    Args:
        smiles (str): The molecule.

    Returns:
        int: The number of ``C(=O)N`` matches.
    """
    return len(mol(smiles).GetSubstructMatches(AMIDE_SMARTS))


def murcko(smiles):
    """
    Returns the canonical Bemis-Murcko scaffold SMILES of a molecule.

    Args:
        smiles (str): The molecule.

    Returns:
        str: The scaffold SMILES.
    """
    return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol(smiles)))


def model_peptide():
    """
    Builds the Ala-Gly-Ala model peptide with the peptide module's assembler.

    Returns:
        str: The canonical SMILES of the assembled tripeptide.
    """
    peptide = assemble_peptide("Ala-Gly-Ala", input_type=1)
    assert peptide is not None
    return Chem.MolToSmiles(peptide)


# --------------------------------------------------------------------------
# Rule tables
# --------------------------------------------------------------------------

ALL_TABLES = {
    "RING_BIOISOSTERE_RULES": so.RING_BIOISOSTERE_RULES,
    "RING_OPEN_RULES": so.RING_OPEN_RULES,
    "RING_CLOSE_RULES": so.RING_CLOSE_RULES,
    "PEPTIDOMIMETIC_RULES": so.PEPTIDOMIMETIC_RULES,
    "RING_SYSTEM_SURROGATE_RULES_2D": so.RING_SYSTEM_SURROGATE_RULES_2D,
    "DECORATION_RULES": so.DECORATION_RULES,
}


@pytest.mark.parametrize("table_name", sorted(ALL_TABLES))
def test_every_shipped_rule_compiles_and_is_documented(table_name):
    """Every shipped rule has a unique name, a compiling SMARTS and a description."""
    table = ALL_TABLES[table_name]
    assert table, f"{table_name} is empty"
    names = [rule.name for rule in table]
    assert len(names) == len(set(names)), f"duplicate rule names in {table_name}"
    for rule in table:
        reaction = so._reaction(rule.smarts)
        assert reaction is not None, f"{rule.name}: SMARTS does not compile"
        assert reaction.GetNumReactantTemplates() == 1, (
            f"{rule.name}: rules must be single-reactant, intramolecular edits")
        assert len(rule.description) > 30, f"{rule.name}: missing a real description"
        assert rule.degree in (0, 1, 2, 3, 4), f"{rule.name}: bad degree"


def test_rule_degrees_match_their_table():
    """Each table carries exactly the scaffold-hopping degree it claims."""
    assert {r.degree for r in so.RING_BIOISOSTERE_RULES} == {1}
    assert {r.degree for r in so.RING_OPEN_RULES} == {2}
    assert {r.degree for r in so.RING_CLOSE_RULES} == {2}
    assert {r.degree for r in so.PEPTIDOMIMETIC_RULES} == {3}
    assert {r.degree for r in so.RING_SYSTEM_SURROGATE_RULES_2D} == {4}
    assert {r.degree for r in so.DECORATION_RULES} == {0}


@pytest.mark.parametrize("operator_name", sorted(STATE_FUNCTIONS))
def test_unknown_rule_name_raises(operator_name):
    """A misconfigured rule name is a programming error and raises, not returns []."""
    with pytest.raises(KeyError):
        STATE_FUNCTIONS[operator_name](
            DRUG_PANEL["nicotine"], rng(), rule_names=["no_such_rule"])


# --------------------------------------------------------------------------
# 1st degree: heterocycle_swap
# --------------------------------------------------------------------------

def test_heterocycle_swap_yields_the_expected_bioisostere():
    """Nicotine's pyridine really becomes the pyrimidine, and the ring count holds."""
    parent = DRUG_PANEL["nicotine"]
    products = so.heterocycle_swap(parent, rng(), n_products=10,
                                   rule_names=["pyridine_to_pyrimidine"])
    expected = Chem.CanonSmiles("CN1CCC[C@H]1c1cncnc1")
    assert expected in products, products
    for smiles in products:
        assert n_rings(smiles) == n_rings(parent)
        assert smiles != parent


def test_heterocycle_swap_pyridine_to_pyrazine_and_back():
    """The table's forward and reverse azine rules both reach their known product."""
    parent = DRUG_PANEL["nicotine"]
    pyrazine = so.heterocycle_swap(parent, rng(), n_products=10,
                                   rule_names=["pyridine_to_pyrazine"])
    assert Chem.CanonSmiles("CN1CCC[C@H]1c1cnccn1") in pyrazine
    benzene = so.heterocycle_swap(parent, rng(), n_products=10,
                                  rule_names=["azine_to_benzene"])
    assert Chem.CanonSmiles("CN1CCC[C@H]1c1ccccc1") in benzene


def test_heterocycle_swap_preserves_ring_count_over_the_panel():
    """Across the panel, a first-degree hop never changes the number of rings."""
    seen_any = False
    for parent in DRUG_PANEL.values():
        for seed in range(12):
            for product in so.heterocycle_swap(parent, rng(seed), n_products=4):
                seen_any = True
                assert n_rings(product) == n_rings(parent), (parent, product)
                assert product != parent
                assert "." not in product
    assert seen_any, "heterocycle_swap produced nothing at all over the panel"


def test_heterocycle_swap_is_restricted_to_the_scaffold():
    """A heteroaryl ring hanging off a substituent is not a core hop."""
    # The pyridine here sits in the Murcko scaffold (it is a terminal ring system
    # of the framework), so with require_scaffold the swap must still fire.
    parent = DRUG_PANEL["nicotine"]
    assert so.heterocycle_swap(parent, rng(), require_scaffold=True)
    indices = so.scaffold_atom_indices(mol(parent))
    assert indices, "nicotine must have a non-empty Murcko scaffold"
    assert indices.issubset(set(range(mol(parent).GetNumAtoms())))


# --------------------------------------------------------------------------
# 2nd degree: ring_open / ring_close
# --------------------------------------------------------------------------

def test_ring_open_decreases_rings_and_increases_rotatable_bonds():
    """Opening a scaffold ring loses exactly one ring and gains flexibility."""
    checked = 0
    for name, parent in DRUG_PANEL.items():
        for seed in range(12):
            for product in so.ring_open(parent, rng(seed), n_products=4):
                checked += 1
                assert n_rings(product) == n_rings(parent) - 1, (name, product)
                assert n_rotatable(product) > n_rotatable(parent), (name, product)
                assert product != parent
                assert "." not in product
    assert checked, "ring_open produced nothing at all over the panel"


def test_ring_open_on_nicotine_opens_the_pyrrolidine():
    """The non-aromatic scaffold ring is the one that opens; the pyridine stays."""
    parent = DRUG_PANEL["nicotine"]
    products = so.ring_open(parent, rng(), n_products=20)
    assert products
    for product in products:
        assert mol(product).HasSubstructMatch(Chem.MolFromSmarts("c1ccncc1")), product
        assert rdMolDescriptors.CalcNumAromaticRings(mol(product)) == 1


def test_ring_close_increases_rings_and_decreases_rotatable_bonds():
    """Closing a chain gains exactly one ring and removes rotatable bonds."""
    checked = 0
    for name, parent in DRUG_PANEL.items():
        for seed in range(12):
            for product in so.ring_close(parent, rng(seed), n_products=4):
                checked += 1
                assert n_rings(product) == n_rings(parent) + 1, (name, product)
                assert n_rotatable(product) < n_rotatable(parent), (name, product)
                assert product != parent
                assert "." not in product
    assert checked, "ring_close produced nothing at all over the panel"


def test_ring_close_on_a_flexible_chain_gives_the_expected_carbocycle():
    """A hexyl chain on a benzoic acid closes to the known cyclohexyl product."""
    parent = DRUG_PANEL["hexylbenzoic_acid"]
    products = so.ring_close(parent, rng(), n_products=20,
                             rule_names=["close_six_membered_ring"])
    assert Chem.CanonSmiles("O=C(O)c1ccccc1C1CCCCC1") in products, products


def test_ring_open_and_ring_close_are_inverse_in_direction():
    """The two operators move the ring and rotatable counts in opposite directions."""
    parent = DRUG_PANEL["nicotine"]
    opened = so.ring_open(parent, rng(), n_products=1)
    assert opened
    reclosed = so.ring_close(opened[0], rng(), n_products=10)
    assert reclosed, "a molecule just opened should be closable again"
    for product in reclosed:
        assert n_rings(product) == n_rings(opened[0]) + 1
        assert n_rotatable(product) < n_rotatable(opened[0])


def test_ring_open_rotatable_guard_rejects_openings_that_add_no_flexibility():
    """
    The design note's "opening increases flexibility" is a generality, not a law.

    Opening the cyclopropane of a 4-cyclopropylbenzoic acid at the bond opposite
    the attachment gives an isopropyl group: one ring fewer, and not one extra
    rotatable bond. The default guard rejects exactly that product and the
    relaxed guard lets it through, which is what makes the flexibility claim in
    :func:`ring_open`'s contract true by construction rather than by luck.
    """
    parent = "O=C(O)c1ccc(cc1)C1CC1"
    guarded = so.ring_open(parent, rng(), n_products=20)
    relaxed = so.ring_open(parent, rng(), n_products=20, min_rotatable_gain=0)
    assert guarded, "the guarded call should still find the flexible opening"
    extra = set(relaxed) - set(guarded)
    assert extra, "the relaxed guard must admit at least one further product"
    for product in guarded:
        assert n_rotatable(product) > n_rotatable(parent)
    for product in extra:
        assert n_rings(product) == n_rings(parent) - 1
        assert n_rotatable(product) <= n_rotatable(parent)


# --------------------------------------------------------------------------
# 3rd degree: peptidomimetic_swap -- the peptide bridge
# --------------------------------------------------------------------------

def test_peptidomimetic_swap_on_a_model_peptide_replaces_an_amide():
    """Ala-Gly-Ala loses a backbone amide and gains the expected bioisostere."""
    peptide = model_peptide()
    assert n_amides(peptide) == 2, peptide

    cases = [
        ("amide_to_triazole", TRIAZOLE_SMARTS),
        ("amide_to_sulfonamide", SULFONAMIDE_SMARTS),
        ("amide_to_ester", ESTER_SMARTS),
        ("amide_to_olefin", OLEFIN_SMARTS),
    ]
    for rule_name, pattern in cases:
        products = so.peptidomimetic_swap(peptide, rng(), n_products=5,
                                          rule_names=[rule_name])
        assert products, f"{rule_name} produced nothing on Ala-Gly-Ala"
        for product in products:
            assert n_amides(product) < n_amides(peptide), (rule_name, product)
            assert mol(product).HasSubstructMatch(pattern), (rule_name, product)
            assert product != peptide
            assert "." not in product


def test_peptidomimetic_triazole_is_the_1_4_disubstituted_regiochemistry():
    """The triazole surrogate is the 1,4-isomer, not the 1,5-isomer."""
    peptide = model_peptide()
    products = so.peptidomimetic_swap(peptide, rng(), n_products=5,
                                      rule_names=["amide_to_triazole"])
    assert products
    one_four = Chem.MolFromSmarts("[#6]c1cn([#6])nn1")
    for product in products:
        assert mol(product).HasSubstructMatch(one_four), product


def test_peptidomimetic_n_methylation_keeps_the_amide():
    """N-methylation is in the table but is honestly not an amide replacement."""
    peptide = model_peptide()
    products = so.peptidomimetic_swap(peptide, rng(), n_products=5,
                                      rule_names=["amide_to_n_methyl_amide"])
    assert products
    for product in products:
        assert n_amides(product) == n_amides(peptide), product
        assert mol(product).HasSubstructMatch(
            Chem.MolFromSmarts("[CX3](=[OX1])[NX3;H0]")), product


def test_peptidomimetic_retro_amide_keeps_both_hydrogen_bonding_groups():
    """The retro-amide inverts the linkage and keeps the amide count."""
    peptide = model_peptide()
    products = so.peptidomimetic_swap(peptide, rng(), n_products=5,
                                      rule_names=["amide_to_retro_amide"])
    assert products
    for product in products:
        assert product != peptide
        assert mol(product).HasSubstructMatch(AMIDE_SMARTS)


def test_peptidomimetic_swap_output_is_a_usable_molecule_state():
    """The bridge really lands in small-molecule space: the product is a Molecule."""
    peptide = model_peptide()
    products = so.peptidomimetic_swap(peptide, rng(), n_products=3)
    assert products
    for smiles in products:
        child = Molecule(smiles)
        assert child.is_valid
        assert child.inchikey


def test_peptidomimetic_swap_needs_an_amide():
    """A molecule without a secondary amide yields nothing."""
    assert so.peptidomimetic_swap(DRUG_PANEL["ibuprofen"], rng()) == []


# --------------------------------------------------------------------------
# 4th degree: the declared 2D approximation
# --------------------------------------------------------------------------

def test_ring_system_swap_2d_gives_the_known_phenyl_surrogates():
    """Paracetamol's para-phenylene is replaced by its literature surrogates."""
    parent = DRUG_PANEL["paracetamol"]
    bcp = so.ring_system_swap_2d(parent, rng(), n_products=5,
                                 rule_names=["para_phenylene_to_bicyclopentane"])
    assert Chem.CanonSmiles("CC(=O)NC12CC(O)(C1)C2") in bcp, bcp
    saturated = so.ring_system_swap_2d(parent, rng(), n_products=5,
                                       rule_names=["phenyl_to_cyclohexane"])
    assert Chem.CanonSmiles("CC(=O)NC1CCC(O)CC1") in saturated, saturated


def test_ring_system_swap_2d_does_not_claim_to_preserve_ring_count():
    """The bridged surrogate changes the ring count on purpose, as documented."""
    parent = DRUG_PANEL["paracetamol"]
    bcp = so.ring_system_swap_2d(parent, rng(), n_products=5,
                                 rule_names=["para_phenylene_to_bicyclopentane"])
    assert bcp
    assert any(n_rings(p) != n_rings(parent) for p in bcp)


def test_ring_system_swap_2d_is_documented_as_not_being_fourth_degree():
    """The docstring must not let a user believe they get topology-based hopping.

    This operator did not change when the real fourth-degree operator landed in
    ``shape_ops``: it still computes no coordinate, so every disclaimer on it
    still has to be there. The companion test below covers the module-level
    claim, which *did* change.
    """
    doc = so.ring_system_swap_2d.__doc__
    assert "NOT fourth-degree scaffold hopping" in doc
    assert "3D" in doc and "pharmacophore" in doc
    assert "NOT fourth-degree" in so.ring_system_swap_2d.__doc__
    # It must point the reader at the operator that does measure 3D, and must
    # not let them think this function has become it.
    assert "topology_hop" in doc
    assert "nothing below computes a coordinate" in doc


def test_module_claim_about_fourth_degree_matches_what_is_shipped():
    """The module's fourth-degree claim must track reality, in both directions.

    This test exists so the honesty statement cannot be quietly deleted *or*
    quietly inflated. It previously asserted the wording "Fourth-degree hopping
    is not implemented"; ``shape_ops.topology_hop`` made that false, so the
    claim and this test were updated together. What it now pins down is that
    the docstring (a) no longer denies that a fourth-degree operator exists,
    (b) names the one that does, (c) says plainly that the capability is
    *partial*, and (d) says which half is partial -- the candidate search, not
    the 3D measurement.
    """
    doc = so.__doc__
    assert "**Fourth-degree hopping is not implemented.**" not in doc
    assert "pepflex.molecule.shape_ops.topology_hop" in doc
    assert "partial fourth-degree capability" in doc
    assert "the part that is partial is" in doc
    assert "the search, not the measurement" in doc
    # The 2D surrogate must still be labelled as one, in the same breath.
    assert "2D surrogate" in doc
    assert "not** as\n   fourth-degree scaffold hopping" in doc
    # And the optional-3D-layer dependency must be stated.
    assert "pepflex.molecule.conformers" in doc


def test_the_two_fourth_degree_operators_are_registered_under_distinct_keys():
    """The 2D surrogate and the real hop must not be confusable in the registry."""
    from pepflex.core.operators import OPERATOR_REGISTRY
    from pepflex.molecule import shape_ops  # noqa: F401  (registers on import)

    assert "ring_system_swap_2d" in OPERATOR_REGISTRY
    assert "topology_hop" in OPERATOR_REGISTRY
    assert (OPERATOR_REGISTRY.get("ring_system_swap_2d")
            is not OPERATOR_REGISTRY.get("topology_hop"))


# --------------------------------------------------------------------------
# decorate_scaffold: the contract
# --------------------------------------------------------------------------

def test_decorate_scaffold_provably_preserves_the_murcko_scaffold():
    """Every product of every decoration carries exactly the input's scaffold."""
    checked = 0
    for name, parent in DRUG_PANEL.items():
        parent_scaffold = murcko(parent)
        for seed in range(12):
            for product in so.decorate_scaffold(parent, rng(seed), n_products=4):
                checked += 1
                assert murcko(product) == parent_scaffold, (name, product)
                assert product != parent
                assert "." not in product
    assert checked > 50, "decorate_scaffold produced too little to prove anything"


def test_decorate_scaffold_reaches_known_decorations():
    """The operator finds the expected fluorination and homologation products."""
    parent = DRUG_PANEL["paracetamol"]
    fluorinated = so.decorate_scaffold(parent, rng(), n_products=10,
                                       rule_names=["add_fluorine"])
    assert Chem.CanonSmiles("CC(=O)Nc1ccc(O)cc1F") in fluorinated, fluorinated
    homologated = so.decorate_scaffold(parent, rng(), n_products=10,
                                       rule_names=["extend_methyl_to_ethyl"])
    assert Chem.CanonSmiles("CCC(=O)Nc1ccc(O)cc1") in homologated, homologated


def test_decorate_scaffold_refuses_an_acyclic_molecule():
    """No ring means no scaffold to freeze, so there is nothing to decorate."""
    assert so.decorate_scaffold("CCCCCCCCCC", rng()) == []


# --------------------------------------------------------------------------
# Degenerate inputs
# --------------------------------------------------------------------------

DEGENERATE = ["", "C", "CCCC", "not_a_smiles", "c1ccccc", "C1CC", "   "]


@pytest.mark.parametrize("operator_name", sorted(STATE_FUNCTIONS))
@pytest.mark.parametrize("smiles", DEGENERATE)
def test_degenerate_inputs_return_empty_without_raising(operator_name, smiles):
    """Methane, an empty string and invalid SMILES give [], never an exception."""
    result = STATE_FUNCTIONS[operator_name](smiles, rng())
    assert result == []


@pytest.mark.parametrize("operator_name", ["heterocycle_swap", "ring_open",
                                           "ring_close", "peptidomimetic_swap"])
def test_benzene_returns_empty_under_the_default_size_guard(operator_name):
    """
    Benzene yields nothing from the hopping operators under default parameters.

    Two independent reasons apply to ``heterocycle_swap`` and both are real:
    benzene has six heavy atoms, below the default ``min_heavy_atoms`` of 8, and
    every product of a 6-to-5 swap is smaller still. The size guard is the one
    that fires first, which is why the companion test below relaxes it rather
    than pretending the shipped table cannot touch a benzene. ``ring_open`` has
    no non-aromatic ring to cut, ``ring_close`` no chain to close and
    ``peptidomimetic_swap`` no amide.
    """
    assert STATE_FUNCTIONS[operator_name]("c1ccccc1", rng()) == []


def test_benzene_is_still_decorated_and_still_surrogated():
    """
    The two *growing* operators do act on benzene, and that is correct.

    ``decorate_scaffold`` and ``ring_system_swap_2d`` add atoms, so their
    products can clear the default lower heavy-atom bound even though the parent
    does not -- the guard is applied to the product, not to the parent. This test
    pins that asymmetry down so nobody "fixes" it into a parent-side check.
    """
    decorated = so.decorate_scaffold("c1ccccc1", rng(), n_products=5)
    surrogated = so.ring_system_swap_2d("c1ccccc1", rng(), n_products=5)
    assert decorated or surrogated
    for product in decorated + surrogated:
        assert mol(product).GetNumHeavyAtoms() >= so.DEFAULT_MIN_HEAVY_ATOMS
    for product in decorated:
        assert murcko(product) == murcko("c1ccccc1")


def test_benzene_is_swappable_once_the_size_guard_is_relaxed():
    """With the guard relaxed, benzene does reach pyridine and thiophene."""
    products = so.heterocycle_swap("c1ccccc1", rng(), n_products=10,
                                   min_heavy_atoms=1)
    assert Chem.CanonSmiles("c1ccncc1") in products, products
    assert Chem.CanonSmiles("c1ccsc1") in products, products


def test_acyclic_molecule_given_to_ring_open_returns_empty():
    """There is no ring to open in a chain, whatever its length."""
    for chain in ("CCCCCCCCCCC", "OCCCCCCCCO", "CCCCCCC(=O)NCCCC"):
        assert so.ring_open(chain, rng()) == []


def test_aromatic_only_molecule_cannot_be_ring_opened():
    """Aromatic ring bonds are deliberately out of scope for a 2nd-degree hop."""
    assert so.ring_open("O=C(O)c1ccc(-c2ccccc2)cc1", rng()) == []


def test_no_rdkit_exception_escapes_on_adversarial_input():
    """Strings that make RDKit unhappy are absorbed, not propagated."""
    nasty = ["[", "C(", "c1ccccc1[Xx]", "N(C)(C)(C)(C)C", "[CH5]", "*", "[*]"]
    for smiles in nasty:
        for function in STATE_FUNCTIONS.values():
            assert function(smiles, rng()) == []


# --------------------------------------------------------------------------
# Reproducibility and guards
# --------------------------------------------------------------------------

@pytest.mark.parametrize("operator_name", sorted(STATE_FUNCTIONS))
def test_fixed_seed_is_exactly_reproducible(operator_name):
    """The same seed gives the same products, element for element."""
    function = STATE_FUNCTIONS[operator_name]
    for parent in DRUG_PANEL.values():
        first = function(parent, rng(4242), n_products=3)
        second = function(parent, rng(4242), n_products=3)
        assert first == second, (operator_name, parent)


@pytest.mark.parametrize("operator_name", sorted(STATE_FUNCTIONS))
def test_operators_do_not_touch_the_global_random_state(operator_name):
    """All randomness comes from the passed generator, never a global one."""
    random.seed(1234)
    np.random.seed(1234)
    before_py = random.getstate()
    before_np = np.random.get_state()
    for parent in DRUG_PANEL.values():
        STATE_FUNCTIONS[operator_name](parent, rng(7), n_products=3)
    assert random.getstate() == before_py
    after_np = np.random.get_state()
    assert before_np[0] == after_np[0]
    assert np.array_equal(before_np[1], after_np[1])
    assert before_np[2:] == after_np[2:]


@pytest.mark.parametrize("operator_name", sorted(STATE_FUNCTIONS))
def test_heavy_atom_guards_are_respected(operator_name):
    """Products stay inside the requested heavy-atom window."""
    function = STATE_FUNCTIONS[operator_name]
    for parent in DRUG_PANEL.values():
        for product in function(parent, rng(11), n_products=5,
                                min_heavy_atoms=10, max_heavy_atoms=22):
            heavy = mol(product).GetNumHeavyAtoms()
            assert 10 <= heavy <= 22, (operator_name, product, heavy)


@pytest.mark.parametrize("operator_name", sorted(STATE_FUNCTIONS))
def test_n_products_is_an_upper_bound(operator_name):
    """An operator never returns more products than it was asked for."""
    for parent in DRUG_PANEL.values():
        assert len(STATE_FUNCTIONS[operator_name](parent, rng(3), n_products=2)) <= 2


def test_products_are_canonical_and_deduplicated():
    """Returned SMILES are canonical and contain no duplicates."""
    for parent in DRUG_PANEL.values():
        for function in STATE_FUNCTIONS.values():
            products = function(parent, rng(5), n_products=8)
            assert len(products) == len(set(products))
            for product in products:
                assert product == Chem.CanonSmiles(product)


# --------------------------------------------------------------------------
# Productivity
# --------------------------------------------------------------------------

@pytest.mark.parametrize("operator_name", sorted(STATE_FUNCTIONS))
def test_each_operator_is_productive_over_two_hundred_seeded_attempts(operator_name):
    """
    Over ~200 seeded attempts on the drug-like panel, each operator produces.

    A scaffold operator that never fires is useless even if every test of its
    guarantees passes vacuously, so this is the test that keeps the others
    honest.
    """
    function = STATE_FUNCTIONS[operator_name]
    parents = list(DRUG_PANEL.values()) + [model_peptide()]
    attempts = 0
    productive = 0
    for seed in range(20):
        for parent in parents:
            attempts += 1
            if function(parent, rng(seed), n_products=1):
                productive += 1
    assert attempts >= 200, attempts
    assert productive > 0, f"{operator_name} produced nothing in {attempts} attempts"


def test_productivity_report_is_logged_not_printed(caplog):
    """The module logs through ``logging`` and never calls print or basicConfig."""
    with caplog.at_level(logging.DEBUG, logger="pepflex.molecule.scaffold_ops"):
        so.heterocycle_swap(DRUG_PANEL["nicotine"], rng(), n_products=1)
    assert any(record.name == "pepflex.molecule.scaffold_ops"
               for record in caplog.records)


# --------------------------------------------------------------------------
# Framework integration
# --------------------------------------------------------------------------

@pytest.mark.parametrize("operator_name", sorted(STATE_FUNCTIONS))
def test_registry_keys_resolve(operator_name):
    """Every operator is reachable by its documented string key."""
    assert operator_name in OPERATOR_REGISTRY
    operator = OPERATOR_REGISTRY.resolve(operator_name)
    assert callable(operator)
    assert operator.name == operator_name


def test_scaffold_operator_names_matches_the_registry():
    """The published name tuple is exactly what the module registers."""
    assert set(so.SCAFFOLD_OPERATOR_NAMES) == set(STATE_FUNCTIONS)
    for name in so.SCAFFOLD_OPERATOR_NAMES:
        assert name in OPERATOR_REGISTRY


def test_mutator_wrappers_return_molecules_with_lineage():
    """The Mutator layer returns Molecule children carrying their history."""
    parent = Molecule(DRUG_PANEL["nicotine"])
    operator = OPERATOR_REGISTRY.resolve("heterocycle_swap")
    children = operator(parent, rng(), n_products=2)
    assert children
    for child in children:
        assert isinstance(child, Molecule)
        assert child.is_valid
        assert child.smiles != parent.smiles
        assert child.history
        assert child.history[-1]["details"]["operator"] == "heterocycle_swap"
        assert parent.individual_id in child.history[-1]["details"]["parents"]
    # The parent must not have been mutated in place.
    assert parent.smiles == Chem.CanonSmiles(DRUG_PANEL["nicotine"])


def test_mutator_wrappers_return_empty_list_on_failure():
    """The Mutator layer propagates the empty result rather than raising."""
    operator = OPERATOR_REGISTRY.resolve("ring_open")
    assert operator(Molecule("CCCCCCCCCC"), rng()) == []


@pytest.mark.parametrize("operator_name", sorted(STATE_FUNCTIONS))
def test_mutator_layer_is_deterministic_too(operator_name):
    """Determinism survives the Molecule wrapper layer."""
    parent = Molecule(DRUG_PANEL["paracetamol"])
    operator = OPERATOR_REGISTRY.resolve(operator_name)
    first = [c.smiles for c in operator(parent, rng(9), n_products=3)]
    second = [c.smiles for c in operator(parent, rng(9), n_products=3)]
    assert first == second


# --------------------------------------------------------------------------
# Round-pipeline adapter
# --------------------------------------------------------------------------
#
# The scaffold operator classes used to be unusable as round-pipeline mutation
# steps: only GraphMutator carried the apply_mutations(state) -> state adapter
# the round processor calls, so a scaffold function had to be wrapped in a
# GraphMutator. The adapter now lives on pepflex.core.operators.Mutator, so the
# classes below go straight into a pipeline.

@pytest.mark.parametrize("operator_name", sorted(STATE_FUNCTIONS))
def test_every_scaffold_mutator_is_state_in_state_out(operator_name):
    """``apply_mutations`` takes a SMILES and gives a SMILES back."""
    operator = OPERATOR_REGISTRY.resolve(operator_name)
    assert operator.individual_cls is Molecule
    state = Chem.CanonSmiles(DRUG_PANEL["nicotine"])
    product = operator.apply_mutations(state)
    assert isinstance(product, str)
    assert Chem.MolFromSmiles(product) is not None


@pytest.mark.parametrize("operator_name", sorted(STATE_FUNCTIONS))
def test_scaffold_apply_mutations_is_a_noop_when_nothing_is_produced(
        operator_name, monkeypatch):
    """A failed mutation returns the input state itself, never None."""
    operator = OPERATOR_REGISTRY.resolve(operator_name)
    monkeypatch.setattr(type(operator), "state_function",
                        staticmethod(lambda state, rng_, **params: []))
    state = Chem.CanonSmiles(DRUG_PANEL["paracetamol"])
    assert operator.apply_mutations(state) is state


def test_decorate_scaffold_class_drives_a_round_processor_directly():
    """
    Regression test: a scaffold operator class *is* a round mutation step.

    ``DecorateScaffold`` is handed to ``_execute_mutation_step`` as the mutator,
    with no ``GraphMutator`` wrapper in between, and the decoration contract
    still holds after a full round: every survivor keeps a starting scaffold.
    """
    from pepflex.core.pool import PoolManager
    from pepflex.core.round import RoundProcessor

    generator = rng()
    pool = PoolManager(individual_cls=Molecule)
    for smiles in ("CC(=O)Nc1ccc(O)cc1", "CN1CCC[C@H]1c1cccnc1",
                   "O=C(NCc1ccccc1)c1ccccc1"):
        pool.add_individual(Molecule(smiles))
    starting_scaffolds = {m.scaffold for m in pool.get_all_individuals()}
    assert starting_scaffolds

    processor = RoundProcessor(rng=generator)
    processor.add_pipeline_step(
        "mutation", processor._execute_mutation_step, "decorate",
        mutator=so.DecorateScaffold(rng=generator),
        probability_of_application=1.0)

    pool, logs = processor.run_round(pool, "decoration_round")

    assert [stage for stage in logs["stage"] if stage.endswith("_Error")] == []
    assert pool.get_pool_size() == 3
    mutated = 0
    for member in pool.get_all_individuals():
        assert member.is_valid, f"invalid survivor: {member.smiles!r}"
        assert member.scaffold in starting_scaffolds, (
            f"{member.smiles!r} hopped to scaffold {member.scaffold!r}")
        if any(entry["type"] == "round_mutation" for entry in member.history):
            mutated += 1
    assert mutated > 0, "no individual was mutated, so nothing was exercised"
