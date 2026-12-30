# -*- coding: utf-8 -*-

"""
Tests for :mod:`pepflex.molecule.reaction_ops`.

Three things are audited here that the other operator modules do not have to
audit, because they are what this module claims:

1. **Every shipped reaction fires**, rule by rule, on a substrate chosen for it,
   and gives the chemically expected product. A template that never fires is
   dead code, which this project has shipped once already.
2. **Every shipped building-block class is consumed by at least one rule**, and
   every rule's class has blocks. A block class no rule consumes is dead data in
   exactly the same way.
3. **The synthesizability claim is measured, not asserted**: the SA-score
   distributions and the unmakeable-motif rates of this module's products are
   compared with Graph-GA's over a common panel with a fixed seed.
"""

import os
import statistics
import time

import numpy as np
import pytest

from rdkit import Chem, rdBase

from pepflex.core import OPERATOR_REGISTRY, Evaluator, PoolManager, RoundProcessor
from pepflex.core.operators import Mutator
from pepflex.molecule import graph_ops
from pepflex.molecule.filters import sa_score
from pepflex.molecule.molecule import Molecule
from pepflex.molecule import reaction_ops as ro
from pepflex.molecule.reaction_ops import (BLOCK_CLASSES, BLOCK_CLASS_PATTERNS,
                                           BuildingBlock,
                                           DEFAULT_BUILDING_BLOCKS,
                                           REACTION_OPERATOR_NAMES,
                                           REACTION_RULES,
                                           REACTION_RULES_BY_NAME,
                                           ReactionDecorator, ReactionRule,
                                           RouteMutator, RouteRecord,
                                           apply_reaction, block_class_of,
                                           blocks_by_class, blocks_for_class,
                                           clear_route_cache, compatible_rules,
                                           load_building_blocks, lookup_route,
                                           reaction_decorate, reaction_rules,
                                           recover_routes,
                                           register_reaction_operators,
                                           route_cache_info, route_mutate)

#: A drug-like panel chosen so that every shipped rule has at least one parent
#: it can act on: acids, amines, phenols, an aryl halide, an aldehyde, an
#: alkyne, an activated heteroaryl halide.
PANEL = {
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "benzocaine": "CCOC(=O)c1ccc(N)cc1",
    "4-bromobenzoic acid": "O=C(O)c1ccc(Br)cc1",
    "tyramine": "NCCc1ccc(O)cc1",
    "2-chloronicotinic acid": "O=C(O)c1cccnc1Cl",
    "salicylaldehyde": "O=Cc1ccccc1O",
    "4-ethynylbenzoic acid": "C#Cc1ccc(C(=O)O)cc1",
    "sulfanilamide": "NS(=O)(=O)c1ccc(N)cc1",
}

#: One substrate per shipped rule, with the product that rule must give with at
#: least one shipped block. The expected product is written as a *canonical
#: SMILES computed by RDKit at test time* rather than a hand-typed string, so
#: the audit pins the chemistry and not RDKit's output formatting.
RULE_AUDIT = {
    "amide_from_acid": ("CC(=O)Oc1ccccc1C(=O)O", "benzylamine",
                        "CC(=O)Oc1ccccc1C(=O)NCc1ccccc1"),
    "amide_from_amine": ("Nc1ccc(O)cc1", "benzoic acid",
                         "Oc1ccc(NC(=O)c2ccccc2)cc1"),
    "reductive_amination_from_amine": ("NCc1ccccc1", "benzaldehyde",
                                       "C(NCc1ccccc1)c1ccccc1"),
    "reductive_amination_from_aldehyde": ("O=Cc1ccc(C(=O)O)cc1", "morpholine",
                                          "O=C(O)c1ccc(CN2CCOCC2)cc1"),
    "snar_heteroaryl": ("Clc1ccc(C(=O)O)cn1", "morpholine",
                        "O=C(O)c1ccc(N2CCOCC2)nc1"),
    "suzuki_coupling": ("O=C(O)c1ccc(Br)cc1", "phenylboronic acid",
                        "O=C(O)c1ccc(-c2ccccc2)cc1"),
    "buchwald_amination": ("O=C(O)c1ccc(Br)cc1", "morpholine",
                           "O=C(O)c1ccc(N2CCOCC2)cc1"),
    "buchwald_from_amine": ("NCCc1ccccc1", "4-bromoanisole",
                            "COc1ccc(NCCc2ccccc2)cc1"),
    "sonogashira_coupling": ("O=C(O)c1ccc(Br)cc1", "phenylacetylene",
                             "O=C(O)c1ccc(C#Cc2ccccc2)cc1"),
    "sulfonamide_from_amine": ("Nc1ccc(O)cc1", "methanesulfonyl chloride",
                               "CS(=O)(=O)Nc1ccc(O)cc1"),
    "ester_from_acid": ("CC(=O)Oc1ccccc1C(=O)O", "ethanol",
                        "CCOC(=O)c1ccccc1OC(C)=O"),
    "click_triazole_from_alkyne": ("C#Cc1ccc(C(=O)O)cc1", "1-azidopropane",
                                   "CCCn1cc(-c2ccc(C(=O)O)cc2)nn1"),
    "ether_from_alcohol": ("OCCc1ccccc1", "benzyl bromide",
                           "C(COCc1ccccc1)c1ccccc1"),
    "urea_from_amine": ("Nc1ccc(O)cc1", "piperidine",
                        "O=C(Nc1ccc(O)cc1)N1CCCCC1"),
}

#: Motifs no chemist would want to see coming out of a generator, as SMARTS.
#: ``[r3,r4;R2]`` is an atom in a three- or four-membered ring that is also in a
#: second ring, i.e. a strained ring fused or spiro-fused to something else.
UNMAKEABLE_MOTIFS = {
    "strained_fused_small_ring": "[r3,r4;R2]",
    "acyclic_triene": ("[CX3;!R]=[CX3;!R]-[CX3;!R]=[CX3;!R]-[CX3;!R]"
                       "=[CX3;!R]"),
    "allene_or_cumulene": "[CX2]([#6])=[CX2]=[*]",
    "exotic_heteroatom": "[!#1;!#6;!#7;!#8;!#9;!#16;!#17;!#35;!#53]",
}


def canonical(smiles):
    """Returns the RDKit canonical SMILES of a string, for comparisons."""
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, f"test fixture {smiles!r} is not a valid SMILES"
    return Chem.MolToSmiles(mol)


def motif_hits(smiles, motif):
    """Reports whether a product carries one of the unmakeable motifs."""
    mol = Chem.MolFromSmiles(smiles)
    query = Chem.MolFromSmarts(UNMAKEABLE_MOTIFS[motif])
    return bool(mol is not None and mol.HasSubstructMatch(query))


@pytest.fixture(autouse=True)
def _clean_route_cache():
    """Isolates each test from the process-local route cache."""
    clear_route_cache()
    yield
    clear_route_cache()


# ---------------------------------------------------------------------------
# The rule table, audited rule by rule
# ---------------------------------------------------------------------------

def test_rule_table_is_consistent():
    """Every rule compiles, is documented, and names a known block class."""
    assert REACTION_RULES, "the shipped reaction table must not be empty"
    assert len(REACTION_RULES_BY_NAME) == len(REACTION_RULES), "duplicate rule name"
    for rule in REACTION_RULES:
        assert isinstance(rule, ReactionRule)
        reaction = ro._reaction(rule.smarts)
        assert reaction is not None, f"{rule.name}: forward SMARTS does not compile"
        assert reaction.GetNumReactantTemplates() == 2, (
            f"{rule.name}: a forward rule takes the parent and one block")
        assert Chem.MolFromSmarts(rule.substrate_smarts) is not None, (
            f"{rule.name}: substrate SMARTS does not compile")
        assert rule.block_class in BLOCK_CLASS_PATTERNS, (
            f"{rule.name}: unknown block class {rule.block_class!r}")
        assert len(rule.description) > 40, f"{rule.name}: undocumented"
        assert rule.reference, f"{rule.name}: no source cited"


def test_reaction_rule_is_frozen():
    """The rule dataclass is immutable, like ``ScaffoldRule``."""
    with pytest.raises(Exception):
        REACTION_RULES[0].name = "something else"


@pytest.mark.parametrize("rule_name", sorted(RULE_AUDIT))
def test_every_shipped_rule_fires_and_gives_the_expected_product(rule_name):
    """
    Audits one rule: it fires on its substrate and gives the expected product.

    This is the test that keeps a dead template out of the shipped table.
    """
    substrate, block_name, expected = RULE_AUDIT[rule_name]
    rule = REACTION_RULES_BY_NAME[rule_name]
    block = next(b for b in DEFAULT_BUILDING_BLOCKS if b.name == block_name)
    assert block.block_class == rule.block_class
    products = apply_reaction(substrate, rule_name, block, max_products=0,
                              min_heavy_atoms=1, max_heavy_atoms=60)
    assert products, f"{rule_name} did not fire on {substrate!r}"
    assert canonical(expected) in products, (
        f"{rule_name} on {substrate!r} + {block_name} gave {products}, "
        f"expected {canonical(expected)}")


def test_rule_audit_covers_the_whole_table():
    """The audit above is exhaustive, so a new rule cannot slip in untested."""
    assert set(RULE_AUDIT) == set(REACTION_RULES_BY_NAME)


@pytest.mark.parametrize("rule_name", sorted(
    name for name, rule in REACTION_RULES_BY_NAME.items() if rule.retro_smarts))
def test_every_retro_template_recovers_its_own_product(rule_name):
    """
    Each ``retro_smarts`` cleaves the bond its forward rule formed.

    The recovered route must name the same rule and must propose a core
    carrying the rule's substrate group and a block of the rule's class.
    """
    substrate, block_name, expected = RULE_AUDIT[rule_name]
    routes = recover_routes(canonical(expected), rule_names=[rule_name])
    assert routes, f"{rule_name}: retro template recovered no route"
    assert all(route.rule_name == rule_name and route.recovered
               for route in routes)
    cores = {route.core_smiles for route in routes}
    assert canonical(substrate) in cores or any(
        apply_reaction(route.core_smiles, rule_name, route.block_smiles,
                       max_products=0, min_heavy_atoms=1, max_heavy_atoms=60)
        for route in routes), (
        f"{rule_name}: recovered route does not re-make its product")


def test_rules_without_retro_are_declared_not_silent():
    """A rule with no retro template is a documented gap, not an accident."""
    without = [rule.name for rule in REACTION_RULES if not rule.retro_smarts]
    assert without == ["reductive_amination_from_aldehyde"], (
        "the set of rules lacking a retro template changed; update the module "
        "docstring and this test together")


# ---------------------------------------------------------------------------
# The building-block set
# ---------------------------------------------------------------------------

def test_every_shipped_block_matches_its_declared_class():
    """A block that does not match its class would silently never react."""
    for block in DEFAULT_BUILDING_BLOCKS:
        assert Chem.MolFromSmiles(block.smiles) is not None, block.name
        assert block.block_class in BLOCK_CLASS_PATTERNS, block.name
        assert block.block_class in block_class_of(block.smiles), (
            f"{block.name} ({block.smiles}) does not carry the group of its "
            f"declared class {block.block_class!r}")


def test_block_names_are_unique():
    """``block_names=`` selects by name, so names must identify a block."""
    names = [block.name for block in DEFAULT_BUILDING_BLOCKS]
    assert len(set(names)) == len(names)


def test_every_block_class_is_consumed_and_every_rule_has_blocks():
    """No dead block class, and no rule without a reagent to react with."""
    consumed = {rule.block_class for rule in REACTION_RULES}
    assert set(BLOCK_CLASSES) == consumed, (
        f"block classes no rule consumes: {set(BLOCK_CLASSES) - consumed}")
    grouped = blocks_by_class()
    for rule in REACTION_RULES:
        assert grouped.get(rule.block_class), (
            f"{rule.name} consumes {rule.block_class!r}, which has no blocks")


def test_blocks_for_class_and_grouping_agree():
    """``blocks_for_class`` is a view on the same grouping."""
    for name in BLOCK_CLASSES:
        assert blocks_for_class(name) == blocks_by_class().get(name, ())
    assert blocks_for_class("not_a_class") == ()


# ---------------------------------------------------------------------------
# Loading a user's own blocks
# ---------------------------------------------------------------------------

def test_load_building_blocks_from_csv(tmp_path):
    """A CSV with the documented columns loads, canonicalized."""
    path = tmp_path / "blocks.csv"
    path.write_text("name,smiles,block_class\n"
                    "my amine,NCCCC,amine\n"
                    "my acid,OC(=O)CCC,carboxylic_acid\n", encoding="utf-8")
    blocks = load_building_blocks(str(path))
    assert [b.name for b in blocks] == ["my amine", "my acid"]
    assert blocks[0].smiles == canonical("NCCCC")
    assert blocks[1].block_class == "carboxylic_acid"


def test_load_building_blocks_column_order_is_free(tmp_path):
    """Columns are matched by header name, not by position."""
    path = tmp_path / "blocks.csv"
    path.write_text("BLOCK_CLASS,SMILES,Name\namine,CNC,dimethylamine\n",
                    encoding="utf-8")
    blocks = load_building_blocks(str(path))
    assert blocks == [BuildingBlock("dimethylamine", canonical("CNC"), "amine")]


def test_load_building_blocks_from_smi(tmp_path):
    """A .smi file loads, with comments and blank lines skipped."""
    path = tmp_path / "blocks.smi"
    path.write_text("# my stock\nNCCCC butylamine\n\nNCC1CC1\n", encoding="utf-8")
    blocks = load_building_blocks(str(path), block_class="amine")
    assert [b.name for b in blocks] == ["butylamine", canonical("NCC1CC1")]
    assert {b.block_class for b in blocks} == {"amine"}


def test_load_building_blocks_infers_unambiguous_classes(tmp_path):
    """A row with no class and one matching class is classified."""
    path = tmp_path / "blocks.smi"
    path.write_text("OC(=O)CCC\n", encoding="utf-8")
    assert load_building_blocks(str(path))[0].block_class == "carboxylic_acid"


def test_loaded_blocks_actually_drive_the_operator(tmp_path):
    """The documented user path is wired to the operators, not decorative."""
    path = tmp_path / "blocks.csv"
    path.write_text("name,smiles,block_class\nheptylamine,NCCCCCCC,amine\n",
                    encoding="utf-8")
    blocks = load_building_blocks(str(path))
    products = reaction_decorate("CC(=O)Oc1ccccc1C(=O)O",
                                 np.random.default_rng(0), blocks=blocks,
                                 rule_names=["amide_from_acid"])
    assert products == [canonical("CC(=O)Oc1ccccc1C(=O)NCCCCCCC")]


@pytest.mark.parametrize("content,needle", [
    ("name,smi\nx,CCO\n", "no 'smiles' column"),
    ("", "is empty"),
    ("name,smiles,block_class\nbad,not_a_smiles,amine\n", "line 2"),
    ("name,smiles,block_class\nwrong,CCO,amine\n", "does not match the SMARTS"),
    ("name,smiles,block_class\nx,CCO,nonsense\n", "unknown block_class"),
    ("name,smiles\nonly_one_field\n", "line 2"),
    ("name,smiles,block_class\n# comment only\n", "field"),
])
def test_malformed_block_file_errors_actionably(tmp_path, content, needle):
    """A bad file raises ValueError naming the line and the problem."""
    path = tmp_path / "blocks.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        load_building_blocks(str(path))
    assert needle in str(excinfo.value)


def test_ambiguous_block_class_must_be_declared(tmp_path):
    """2-azidoethanol is both an azide and an alcohol; the user must choose."""
    path = tmp_path / "blocks.smi"
    path.write_text("OCCN=[N+]=[N-]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="several"):
        load_building_blocks(str(path))
    blocks = load_building_blocks(str(path), block_class="azide")
    assert blocks[0].block_class == "azide"


def test_missing_block_file_raises_file_not_found(tmp_path):
    """A missing path is a FileNotFoundError, not a silent empty set."""
    with pytest.raises(FileNotFoundError):
        load_building_blocks(str(tmp_path / "absent.csv"))


def test_unknown_block_class_argument_rejected(tmp_path):
    """``block_class=`` is checked before the file is read."""
    path = tmp_path / "blocks.smi"
    path.write_text("CCO\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown block_class"):
        load_building_blocks(str(path), block_class="not_a_class")


# ---------------------------------------------------------------------------
# Product contract
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(PANEL))
def test_products_are_valid_single_fragment_canonical_and_new(name):
    """Every product is a clean, canonical, single molecule unequal to its parent."""
    parent = PANEL[name]
    products = reaction_decorate(parent, np.random.default_rng(11),
                                 max_products=8, n_tries=60)
    assert products, f"no product for {name}"
    assert len(set(products)) == len(products), "products are not deduplicated"
    for product in products:
        mol = Chem.MolFromSmiles(product)
        assert mol is not None
        assert "." not in product and "*" not in product
        assert product == Chem.MolToSmiles(mol)
        assert product != canonical(parent)


def test_decoration_grows_the_molecule():
    """A decoration adds a block, so the product is strictly larger."""
    parent = "CC(=O)Oc1ccccc1C(=O)O"
    products = reaction_decorate(parent, np.random.default_rng(4), max_products=6,
                                 n_tries=40)
    n_parent = Chem.MolFromSmiles(parent).GetNumHeavyAtoms()
    assert products
    for product in products:
        assert Chem.MolFromSmiles(product).GetNumHeavyAtoms() > n_parent


@pytest.mark.parametrize("smiles", ["", "C", "CC", "c1ccccc1", "not_a_smiles",
                                    "C1CC1", "[Xe]"])
def test_degenerate_input_returns_empty_without_raising(smiles):
    """No functional group, no molecule, no exception: an empty list."""
    rng = np.random.default_rng(0)
    assert reaction_decorate(smiles, rng) == []
    assert route_mutate(smiles, rng) == []
    assert compatible_rules(smiles) == [] or smiles in ("C1CC1",)
    assert recover_routes(smiles) == []


def test_size_guards_are_honoured():
    """Both guards reject products outside their bounds."""
    parent = "CC(=O)Oc1ccccc1C(=O)O"
    rng = np.random.default_rng(2)
    assert reaction_decorate(parent, rng, max_heavy_atoms=13) == []
    assert reaction_decorate(parent, rng, min_heavy_atoms=60) == []
    products = reaction_decorate(parent, rng, max_products=5, n_tries=40,
                                 max_heavy_atoms=20)
    assert products
    for product in products:
        assert Chem.MolFromSmiles(product).GetNumHeavyAtoms() <= 20


def test_max_products_is_respected():
    """The operator never returns more than it was asked for."""
    products = reaction_decorate("CC(=O)Oc1ccccc1C(=O)O",
                                 np.random.default_rng(5), max_products=3,
                                 n_tries=40)
    assert len(products) == 3


def test_unknown_rule_or_block_name_raises():
    """A configuration error raises; a chemistry failure does not."""
    rng = np.random.default_rng(0)
    with pytest.raises(KeyError):
        reaction_decorate(PANEL["aspirin"], rng, rule_names=["no_such_rule"])
    with pytest.raises(KeyError):
        reaction_decorate(PANEL["aspirin"], rng, block_names=["no_such_block"])
    with pytest.raises(KeyError):
        apply_reaction(PANEL["aspirin"], "no_such_rule", "CN")
    with pytest.raises(KeyError):
        route_mutate(PANEL["aspirin"], rng, mode="sideways")


def test_tables_are_not_mutated_by_a_call():
    """An operator call leaves the shipped tables exactly as they were."""
    rules_before = list(REACTION_RULES)
    blocks_before = tuple(DEFAULT_BUILDING_BLOCKS)
    reaction_decorate(PANEL["aspirin"], np.random.default_rng(1), max_products=4)
    assert list(REACTION_RULES) == rules_before
    assert tuple(DEFAULT_BUILDING_BLOCKS) == blocks_before


def test_user_rule_table_can_replace_the_shipped_one():
    """A user's own rule drives the operator, as the docstring promises."""
    my_rule = ReactionRule(
        name="my_acid_to_methyl_ester",
        smarts="[C;$(C([#6])=O):1](=[O:2])[OX2H1].[OX2H1;$(O[CX4]):3]"
               ">>[C:1](=[O:2])[O:3]",
        substrate_smarts="[CX3;$(C([#6])=O)](=O)[OX2H1]",
        block_class="alcohol",
        description="A user-supplied esterification, long enough to pass the "
                    "documentation check in this module's own table test.",
        reference="this test",
    )
    products = reaction_decorate("CC(C)Cc1ccc(cc1)C(C)C(=O)O",
                                 np.random.default_rng(0), rules=[my_rule],
                                 block_names=["methanol"])
    assert products == [canonical("CC(C)Cc1ccc(C(C)C(=O)OC)cc1")]


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_same_seed_gives_the_same_products():
    """A seeded run is reproducible, for both operators."""
    for operator in (reaction_decorate, route_mutate):
        clear_route_cache()
        first = [operator(smiles, np.random.default_rng(1234), max_products=3)
                 for smiles in PANEL.values()]
        clear_route_cache()
        second = [operator(smiles, np.random.default_rng(1234), max_products=3)
                  for smiles in PANEL.values()]
        assert first == second


def test_different_seeds_give_different_products():
    """The operator explores: a different seed changes the draw somewhere."""
    first = [reaction_decorate(s, np.random.default_rng(1), max_products=2)
             for s in PANEL.values()]
    second = [reaction_decorate(s, np.random.default_rng(99), max_products=2)
              for s in PANEL.values()]
    assert first != second


def test_global_random_state_is_not_used():
    """
    Nothing is drawn from the global generators.

    Seeding ``numpy.random`` and running twice with the same local generator
    must give the same answer, which it cannot if a global draw sneaks in.
    """
    np.random.seed(0)
    first = reaction_decorate(PANEL["aspirin"], np.random.default_rng(7),
                              max_products=3)
    np.random.seed(12345)
    second = reaction_decorate(PANEL["aspirin"], np.random.default_rng(7),
                               max_products=3)
    assert first == second


def test_rdkit_log_state_is_restored_exactly():
    """
    The RDKit logger comes back exactly as it was.

    This is the regression guard against ``EnableLog('rdApp.*')``, which would
    wrongly switch ``rdApp.debug`` and ``rdApp.info`` on.
    """
    before = rdBase.LogStatus()
    reaction_decorate(PANEL["aspirin"], np.random.default_rng(0), max_products=4)
    route_mutate("not_a_smiles", np.random.default_rng(0))
    recover_routes(PANEL["paracetamol"])
    assert rdBase.LogStatus() == before


# ---------------------------------------------------------------------------
# Route provenance and route mutation
# ---------------------------------------------------------------------------

def test_decoration_records_its_route():
    """Every accepted product carries the step that made it."""
    products = reaction_decorate(PANEL["aspirin"], np.random.default_rng(3),
                                 max_products=2, rule_names=["amide_from_acid"])
    assert products
    for product in products:
        route = lookup_route(product)
        assert isinstance(route, RouteRecord)
        assert route.rule_name == "amide_from_acid"
        assert route.core_smiles == PANEL["aspirin"]
        assert route.recovered is False
        assert route.block_smiles in {b.smiles for b in blocks_for_class("amine")}
        assert set(route.as_dict()) == {"product_smiles", "rule_name",
                                        "core_smiles", "block_smiles",
                                        "block_name", "recovered"}


def test_route_cache_is_bounded(monkeypatch):
    """The provenance cache evicts rather than leaking for a whole run."""
    monkeypatch.setattr(ro, "ROUTE_CACHE_MAX_ENTRIES", 5)
    for index in range(20):
        ro.record_route(RouteRecord(product_smiles=f"C{'C' * index}",
                                    rule_name="amide_from_acid",
                                    core_smiles="CC(=O)O", block_smiles="CN"))
    assert route_cache_info()["size"] == 5


def test_route_mutate_swap_block_keeps_core_and_reaction():
    """``swap_block`` changes the reagent and nothing else."""
    parent = reaction_decorate(PANEL["aspirin"], np.random.default_rng(3),
                               rule_names=["amide_from_acid"])[0]
    original = lookup_route(parent)
    products = route_mutate(parent, np.random.default_rng(8), mode="swap_block",
                            max_products=3)
    assert products
    for product in products:
        route = lookup_route(product)
        assert route.rule_name == original.rule_name
        assert route.core_smiles == original.core_smiles
        assert route.block_smiles != original.block_smiles
        assert product != parent


def test_route_mutate_swap_reaction_changes_the_reaction():
    """``swap_reaction`` keeps the core and forms a different bond."""
    parent = reaction_decorate(PANEL["aspirin"], np.random.default_rng(3),
                               rule_names=["amide_from_acid"])[0]
    original = lookup_route(parent)
    products = route_mutate(parent, np.random.default_rng(2),
                            mode="swap_reaction", max_products=3)
    assert products
    for product in products:
        route = lookup_route(product)
        assert route.core_smiles == original.core_smiles
        assert route.rule_name != original.rule_name


def test_route_mutate_recovers_a_route_for_an_unseen_molecule():
    """A molecule this process never made can still have its route mutated."""
    clear_route_cache()
    products = route_mutate(canonical("CS(=O)(=O)Nc1ccc(O)cc1"),
                            np.random.default_rng(1), max_products=3)
    assert products
    for product in products:
        assert lookup_route(product) is not None


def test_route_mutate_refuses_without_a_route_when_recovery_is_off():
    """``allow_recovered=False`` restricts the operator to its own products."""
    clear_route_cache()
    assert route_mutate(PANEL["ibuprofen"], np.random.default_rng(1),
                        allow_recovered=False) == []
    made = reaction_decorate(PANEL["ibuprofen"], np.random.default_rng(1))[0]
    assert route_mutate(made, np.random.default_rng(1),
                        allow_recovered=False) != []


def test_route_mutate_does_not_fall_back_to_decoration():
    """
    An unmutatable route gives nothing rather than a silent decoration.

    Benzene has no route and none can be recovered, so the honest answer is the
    empty list: a run's logs must distinguish "the route was mutated" from "the
    molecule was grown".
    """
    clear_route_cache()
    assert route_mutate("c1ccccc1", np.random.default_rng(0)) == []
    assert route_mutate("CCCCCCCC", np.random.default_rng(0)) == []


# ---------------------------------------------------------------------------
# Framework integration
# ---------------------------------------------------------------------------

def test_registry_keys_resolve_to_molecule_operators():
    """The published keys resolve, and carry the contract the pipeline needs."""
    assert REACTION_OPERATOR_NAMES == ("reaction_decorate", "route_mutate")
    for key in REACTION_OPERATOR_NAMES:
        operator = OPERATOR_REGISTRY.get(key)
        assert isinstance(operator, Mutator)
        assert operator.individual_cls is Molecule
        assert operator.name == key


def test_registration_is_idempotent():
    """Re-registering the same operators is a no-op, not a clash."""
    assert register_reaction_operators() == ["reaction_decorate", "route_mutate"]
    assert register_reaction_operators() == ["reaction_decorate", "route_mutate"]


def test_operator_call_builds_children_with_route_provenance():
    """The ``Mutator`` wrapper records the route where the state cannot."""
    operator = ReactionDecorator(rule_names=["amide_from_acid"])
    parent = Molecule(PANEL["aspirin"])
    children = operator(parent, np.random.default_rng(3))
    assert children and all(isinstance(child, Molecule) for child in children)
    child = children[0]
    assert child.smiles != parent.smiles
    assert child.source_generation_params["operator"] == "reaction_decorate"
    assert child.source_generation_params["parent_id"] == parent.individual_id
    assert child.source_generation_params["route"]["rule_name"] == "amide_from_acid"
    assert child.history[-1]["type"] == "reaction_decoration"
    assert child.history[-1]["details"]["route"]["block_name"]


def test_apply_mutations_adapter_returns_state_unchanged_on_failure():
    """The round-pipeline adapter is a no-op when nothing was produced."""
    for operator in (ReactionDecorator(rng=np.random.default_rng(0)),
                     RouteMutator(rng=np.random.default_rng(0))):
        assert operator.apply_mutations("c1ccccc1") == "c1ccccc1"
    decorator = ReactionDecorator(rng=np.random.default_rng(0))
    assert decorator.apply_mutations(PANEL["aspirin"]) != PANEL["aspirin"]


def _score_by_heavy_atoms(dataframe):
    """Scores a round's dataframe by heavy-atom count, for the round test."""
    dataframe = dataframe.copy()
    dataframe["score"] = [
        Chem.MolFromSmiles(smiles).GetNumHeavyAtoms()
        if Chem.MolFromSmiles(smiles) is not None else 0
        for smiles in dataframe["smiles"]
    ]
    return dataframe


def _rank_and_rebuild(dataframe):
    """Ranks by score and rebuilds Molecule objects, for the round test."""
    ranked = dataframe.sort_values("score", ascending=False)
    return [Molecule(row["smiles"], molecule_id=row["molecule_id"])
            for _, row in ranked.iterrows()]


def test_operators_drive_a_real_round_processor():
    """
    Both operators run inside a genuine ``RoundProcessor`` round.

    No wrapper: ``Mutator.apply_mutations`` plus ``individual_cls`` is the whole
    adapter, which is what the registry contract promises.
    """
    processor = RoundProcessor(rng=np.random.default_rng(20261226))
    evaluator = Evaluator(evaluation_pipeline=[_score_by_heavy_atoms],
                          ranker_function=_rank_and_rebuild,
                          save_intermediate=False)
    processor.add_pipeline_step(
        "mutation", processor._execute_mutation_step, "decorate",
        mutator=ReactionDecorator(rng=np.random.default_rng(1)),
        probability_of_application=1.0)
    processor.add_pipeline_step(
        "mutation", processor._execute_mutation_step, "route",
        mutator=RouteMutator(rng=np.random.default_rng(2)),
        probability_of_application=1.0)
    processor.add_pipeline_step("evaluation", processor._execute_evaluation_step,
                                "evaluate", evaluator_instance=evaluator)
    processor.add_pipeline_step("truncation", processor._execute_truncation_step,
                                "truncate", max_size=12)

    pool = PoolManager(individual_cls=Molecule)
    for smiles in PANEL.values():
        pool.add_individual(Molecule(smiles))
    start = {molecule.smiles for molecule in pool.get_all_individuals()}

    for generation in range(3):
        pool, logs = processor.run_round(pool, round_name=f"gen{generation}")
        assert not logs.empty
    final = {molecule.smiles for molecule in pool.get_all_individuals()}
    assert final - start, "three rounds produced no new molecule"
    assert all(Chem.MolFromSmiles(smiles) is not None for smiles in final)


# ---------------------------------------------------------------------------
# TASK 2 - the synthesizability claim, measured
# ---------------------------------------------------------------------------

def _lineage(function, seed, generations=3, repeats=3, **params):
    """
    Evolves each panel member for a few generations and returns the endpoints.

    One edit is never the interesting comparison: a graph edit degrades a
    molecule slowly, so the difference between editing the graph and
    re-enumerating a reaction shows up over a lineage.
    """
    rng = np.random.default_rng(seed)
    finals = []
    for parent in PANEL.values():
        for _ in range(repeats):
            current = parent
            for _ in range(generations):
                children = function(current, rng, max_heavy_atoms=50, **params)
                if children:
                    current = children[0]
            if current != canonical(parent):
                finals.append(current)
    return finals


@pytest.mark.skipif(sa_score("CCO") is None,
                    reason="SA score unavailable in this RDKit build")
def test_reaction_products_score_better_than_graph_ga_products():
    """
    **The module's reason to exist, measured rather than asserted.**

    Both families are run over the same drug-like panel with a fixed seed for
    three generations, and the SA-score distributions and unmakeable-motif
    rates are compared. The thresholds carry slack: they pin the *direction and
    rough size* of the effect, not RDKit's exact output.

    Measured on RDKit 2026.09.3 (see the module report for the full numbers):
    graph-GA lineages land near SA 3.0-3.5 with roughly 20% of products
    carrying a strained fused small ring, reaction lineages near SA 1.9 with
    none -- while being *larger*, which matters because the SA score penalizes
    size.
    """
    graph = _lineage(graph_ops.graph_mutate, 424242)
    reaction = _lineage(reaction_decorate, 424242)
    assert len(graph) >= 10 and len(reaction) >= 10

    graph_sa = [s for s in map(sa_score, graph) if s is not None]
    reaction_sa = [s for s in map(sa_score, reaction) if s is not None]
    graph_median = statistics.median(graph_sa)
    reaction_median = statistics.median(reaction_sa)

    # Direction and a conservative effect size: at least half an SA unit.
    assert reaction_median < graph_median - 0.5, (
        f"reaction median SA {reaction_median:.2f} vs graph {graph_median:.2f}")
    # And the reaction products are not simply smaller molecules.
    graph_size = statistics.median(
        [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in graph])
    reaction_size = statistics.median(
        [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in reaction])
    assert reaction_size >= graph_size

    # Unmakeable motifs: never more than Graph-GA, and essentially absent for
    # the strained rings, which is the motif the shipped templates cannot form.
    for motif in UNMAKEABLE_MOTIFS:
        graph_rate = sum(motif_hits(s, motif) for s in graph) / len(graph)
        reaction_rate = (sum(motif_hits(s, motif) for s in reaction)
                         / len(reaction))
        assert reaction_rate <= graph_rate + 0.01, motif
    strained = sum(motif_hits(s, "strained_fused_small_ring")
                   for s in reaction) / len(reaction)
    assert strained <= 0.02


@pytest.mark.skipif(sa_score("CCO") is None,
                    reason="SA score unavailable in this RDKit build")
def test_route_mutation_products_are_also_clean():
    """Route mutation inherits the guarantee, since it re-enumerates a step."""
    products = []
    rng = np.random.default_rng(31337)
    for parent in PANEL.values():
        made = reaction_decorate(parent, rng)
        if made:
            products.extend(route_mutate(made[0], rng))
    assert len(products) >= 5
    scores = [s for s in map(sa_score, products) if s is not None]
    assert statistics.median(scores) < 3.0
    assert not any(motif_hits(s, "strained_fused_small_ring") for s in products)


def test_enumeration_cost_is_reported_not_hidden():
    """
    The cost side of the claim: a single product is not dramatically slower.

    Enumerating a *library* is slower than one graph edit, because every
    (rule, block) pair is a reaction run; drawing one product is not, because
    the enumeration stops at the first accepted product. This test pins only
    the order of magnitude, with wide slack, so it does not fail on a loaded
    machine.
    """
    parents = list(PANEL.values())
    rng = np.random.default_rng(0)
    start = time.perf_counter()
    for index in range(60):
        reaction_decorate(parents[index % len(parents)], rng)
    per_call = (time.perf_counter() - start) / 60
    assert per_call < 0.25, f"{1000 * per_call:.1f} ms per decoration"


def test_the_module_docstring_counts_match_the_tables():
    """
    Pins the counts the module docstring quotes, so the prose cannot drift.

    It had drifted, in both directions at once: the docstring said
    :data:`REACTION_RULES` held "eleven" forward templates, then listed twelve
    of them by name, while the table actually held fourteen -- the two missing
    from the prose being ``buchwald_from_amine`` and ``sonogashira_coupling``.
    It also said "about sixty" building blocks where
    :data:`DEFAULT_BUILDING_BLOCKS` held 67. Both numbers now appear in the
    docstring as exact figures, and this test is what keeps them exact.
    """
    import pepflex.molecule.reaction_ops as module

    assert len(module.REACTION_RULES) == 14
    assert len(module.DEFAULT_BUILDING_BLOCKS) == 67

    retro_capable = [rule.name for rule in module.REACTION_RULES
                     if getattr(rule, "retro_smarts", None)]
    assert len(retro_capable) == 13

    docstring = module.__doc__
    assert "**fourteen** forward templates" in docstring
    assert "**67** common" in docstring
    assert "eleven forward templates" not in docstring
    assert "about sixty" not in docstring

    # The two templates the prose used to omit are named in it now.
    for name in ("buchwald_from_amine", "sonogashira_coupling"):
        assert any(rule.name == name for rule in module.REACTION_RULES), name
    assert "Sonogashira" in docstring
    collapsed = " ".join(docstring.split())
    assert "from the aryl halide and from the amine" in collapsed


def test_every_rule_name_in_the_table_is_unique():
    """A duplicate name would silently shadow a template."""
    import pepflex.molecule.reaction_ops as module

    names = [rule.name for rule in module.REACTION_RULES]
    assert len(names) == len(set(names))
