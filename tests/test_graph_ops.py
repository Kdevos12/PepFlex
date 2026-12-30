# -*- coding: utf-8 -*-

"""
Tests for the Graph-GA operators of :mod:`pepflex.molecule.graph_ops`.

The suite checks the properties the published method guarantees, rather than
particular products: every operator returns valid, single-fragment, canonical
SMILES; a seeded run is exactly reproducible; ring crossover and ring bond
change really do change ring systems; bond-order change never destroys an
aromatic ring; degenerate input returns an empty list instead of raising; and
the operators are productive enough to drive a genetic algorithm.
"""

import itertools
import logging

import numpy as np
import pytest

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from pepflex.core import OPERATOR_REGISTRY, Evaluator, PoolManager, RoundProcessor
from pepflex.molecule.molecule import Molecule
from pepflex.molecule import graph_ops
from pepflex.molecule.graph_ops import (BUILDING_BLOCKS, CUT_REACTIONS,
                                        GraphCrossover, GraphMutator,
                                        JOIN_REACTIONS, MUTATION_OPERATORS,
                                        MUTATION_REACTIONS, append_fragment,
                                        atom_deletion, atom_insertion,
                                        atom_substitution, bond_order_change,
                                        crossover_nonring, crossover_ring,
                                        delete_fragment, graph_crossover,
                                        graph_mutate, ring_bond_change)

#: A panel of real, drug-like inputs: a small ester, the simplest arene, a fused
#: aromatic heterocycle, two common analgesics, a biaryl and a fused bicyclic.
PANEL = {
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "benzene": "c1ccccc1",
    "caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "biaryl": "c1ccc(-c2ccccc2)cc1",
    "bicyclic": "C1CC2CCCC2C1",
}

#: The seven individual mutation operators, as (name, function) pairs.
MUTATIONS = [
    ("atom_insertion", atom_insertion),
    ("atom_deletion", atom_deletion),
    ("atom_substitution", atom_substitution),
    ("bond_order_change", bond_order_change),
    ("ring_bond_change", ring_bond_change),
    ("append_fragment", append_fragment),
    ("delete_fragment", delete_fragment),
    ("graph_mutate", graph_mutate),
]

#: The four crossover entry points, as (name, function) pairs.
CROSSOVERS = [
    ("crossover_nonring", crossover_nonring),
    ("crossover_ring", crossover_ring),
    ("graph_crossover", graph_crossover),
]

#: Small molecules such as benzene are below the production lower bound, so the
#: unit tests relax it and keep the upper bound in force.
RELAXED = {"min_heavy_atoms": 5, "max_products": 3}


def num_rings(smiles: str) -> int:
    """
    Returns the ring count of a SMILES string.

    Args:
        smiles (str): The SMILES to measure.

    Returns:
        int: The number of rings (SSSR).
    """
    return rdMolDescriptors.CalcNumRings(Chem.MolFromSmiles(smiles))


def num_aromatic_rings(smiles: str) -> int:
    """
    Returns the aromatic ring count of a SMILES string.

    Args:
        smiles (str): The SMILES to measure.

    Returns:
        int: The number of aromatic rings.
    """
    return rdMolDescriptors.CalcNumAromaticRings(Chem.MolFromSmiles(smiles))


def assert_valid_product(smiles: str) -> None:
    """
    Asserts that an operator product is a valid, single, canonical molecule.

    Args:
        smiles (str): The product SMILES to check.

    Returns:
        None
    """
    assert isinstance(smiles, str) and smiles, "product must be a non-empty string"
    assert "." not in smiles, f"product must be a single fragment: {smiles}"
    assert "*" not in smiles, f"product must carry no attachment point: {smiles}"
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, f"product must be parseable: {smiles}"
    Chem.SanitizeMol(mol)
    assert Chem.MolToSmiles(mol) == smiles, f"product must be canonical: {smiles}"


# ---------------------------------------------------------------------------
# Validity of every product, over the drug-like panel
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("operator_name,operator", MUTATIONS)
@pytest.mark.parametrize("molecule_name", sorted(PANEL))
def test_mutation_products_are_valid(operator_name, operator, molecule_name):
    """Every mutation product is a valid, single-fragment, canonical SMILES."""
    rng = np.random.default_rng(2026)
    for _ in range(10):
        for product in operator(PANEL[molecule_name], rng, **RELAXED):
            assert_valid_product(product)


@pytest.mark.parametrize("operator_name,operator", CROSSOVERS)
def test_crossover_products_are_valid(operator_name, operator):
    """Every crossover product is a valid, single-fragment, canonical SMILES."""
    rng = np.random.default_rng(2026)
    for parent_a, parent_b in itertools.permutations(PANEL.values(), 2):
        for product in operator(parent_a, parent_b, rng, **RELAXED):
            assert_valid_product(product)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("operator_name,operator", MUTATIONS)
def test_mutation_is_reproducible_from_a_seed(operator_name, operator):
    """The same seed gives the same products, which is what makes a run repeatable."""
    first = operator(PANEL["aspirin"], np.random.default_rng(99), **RELAXED)
    second = operator(PANEL["aspirin"], np.random.default_rng(99), **RELAXED)
    assert first == second


@pytest.mark.parametrize("operator_name,operator", CROSSOVERS)
def test_crossover_is_reproducible_from_a_seed(operator_name, operator):
    """The same seed gives the same children."""
    args = (PANEL["aspirin"], PANEL["caffeine"])
    first = operator(*args, np.random.default_rng(99), **RELAXED)
    second = operator(*args, np.random.default_rng(99), **RELAXED)
    assert first == second


def test_different_seeds_generally_give_different_products():
    """Different seeds explore different products, so the search is not degenerate."""
    outputs = {tuple(graph_mutate(PANEL["ibuprofen"], np.random.default_rng(seed),
                                  **RELAXED))
               for seed in range(25)}
    assert len(outputs) > 1


def test_operators_do_not_touch_global_random_state():
    """Operators draw only from the generator they are given."""
    np.random.seed(1234)
    before = np.random.get_state()[1][0]
    graph_mutate(PANEL["aspirin"], np.random.default_rng(3), **RELAXED)
    graph_crossover(PANEL["aspirin"], PANEL["caffeine"], np.random.default_rng(3),
                    **RELAXED)
    assert np.random.get_state()[1][0] == before


# ---------------------------------------------------------------------------
# Crossover semantics
# ---------------------------------------------------------------------------

def test_crossover_children_differ_from_their_parents():
    """Children are not systematically identical to either parent."""
    rng = np.random.default_rng(4242)
    children = []
    for parent_a, parent_b in itertools.permutations(PANEL.values(), 2):
        for child in graph_crossover(parent_a, parent_b, rng, **RELAXED):
            children.append((child, parent_a, parent_b))
    assert children, "crossover produced nothing at all over the panel"
    novel = [child for child, a, b in children if child != a and child != b]
    assert len(novel) == len(children), "no child may be a copy of a parent"


def test_crossover_child_mixes_both_parents():
    """At least some children are larger than one parent, showing real recombination."""
    rng = np.random.default_rng(17)
    mixed = False
    for parent_a, parent_b in itertools.permutations(PANEL.values(), 2):
        size_a = Chem.MolFromSmiles(parent_a).GetNumHeavyAtoms()
        for child in graph_crossover(parent_a, parent_b, rng, **RELAXED):
            if Chem.MolFromSmiles(child).GetNumHeavyAtoms() > size_a:
                mixed = True
    assert mixed


def test_crossover_ring_can_change_the_ring_count_of_both_parents():
    """
    Ring crossover genuinely recombines ring systems.

    This is the claim most likely to be silently wrong: a ring crossover that
    quietly degenerated into a non-ring one would still return valid molecules.
    """
    rng = np.random.default_rng(31337)
    changed = []
    for parent_a, parent_b in itertools.permutations(PANEL.values(), 2):
        rings_a, rings_b = num_rings(parent_a), num_rings(parent_b)
        for _ in range(4):
            for child in crossover_ring(parent_a, parent_b, rng, **RELAXED):
                if num_rings(child) not in (rings_a, rings_b):
                    changed.append(child)
    assert changed, ("crossover_ring never produced a molecule whose ring count "
                     "differs from both parents")


def test_crossover_nonring_needs_an_acyclic_bond():
    """A parent with no acyclic bond yields nothing, which is an ordinary outcome."""
    rng = np.random.default_rng(5)
    assert crossover_nonring(PANEL["benzene"], PANEL["benzene"], rng, **RELAXED) == []


def test_crossover_ring_needs_a_ring():
    """An acyclic parent cannot be cut on a ring."""
    rng = np.random.default_rng(5)
    assert crossover_ring("CCCCCCCC", "CCCCCCCCC", rng, **RELAXED) == []


def test_graph_crossover_falls_back_between_modes():
    """
    ``graph_crossover`` succeeds on a cyclic/acyclic pair whichever mode it draws.

    Only the non-ring mode can work here, so a correct implementation must fall
    back to it for every seed that would have drawn the ring mode first.
    """
    successes = sum(bool(graph_crossover(PANEL["aspirin"], "CCCCCCCCO",
                                         np.random.default_rng(seed), **RELAXED))
                    for seed in range(20))
    assert successes == 20


def test_molecule_default_crossover_delegates_here():
    """``Molecule.default_crossover`` is wired to ``graph_crossover``."""
    children = Molecule.default_crossover(PANEL["aspirin"], PANEL["caffeine"],
                                          np.random.default_rng(8))
    assert isinstance(children, list)
    for child in children:
        assert_valid_product(child)


# ---------------------------------------------------------------------------
# Mutation semantics
# ---------------------------------------------------------------------------

def test_ring_bond_change_opens_and_closes_rings():
    """
    The ring operator can both open and close a ring.

    The second claim most likely to be silently wrong: an implementation that
    only ever closed rings, or only ever opened them, would still look healthy.
    """
    rng = np.random.default_rng(2718)
    opened, closed = [], []
    for smiles in PANEL.values():
        rings = num_rings(smiles)
        for _ in range(20):
            for product in ring_bond_change(smiles, rng, **RELAXED):
                if num_rings(product) < rings:
                    opened.append(product)
                elif num_rings(product) > rings:
                    closed.append(product)
    assert opened, "ring_bond_change never opened a ring"
    assert closed, "ring_bond_change never closed a ring"


def test_ring_bond_change_opening_only_is_possible():
    """Forcing the opening branch on a saturated ring reduces the ring count."""
    rng = np.random.default_rng(11)
    found = False
    for _ in range(20):
        for product in ring_bond_change(PANEL["bicyclic"], rng,
                                        open_probability=1.0, **RELAXED):
            if num_rings(product) < num_rings(PANEL["bicyclic"]):
                found = True
    assert found


def test_bond_order_change_never_breaks_an_aromatic_ring():
    """An aromatic ring is never lost to a bond-order change."""
    rng = np.random.default_rng(1001)
    seen = 0
    for smiles in PANEL.values():
        aromatic_before = num_aromatic_rings(smiles)
        for _ in range(20):
            for product in bond_order_change(smiles, rng, **RELAXED):
                seen += 1
                assert num_aromatic_rings(product) >= aromatic_before, (
                    f"{smiles} -> {product} lost an aromatic ring")
    assert seen > 0, "bond_order_change produced nothing to check"


def test_atom_substitution_changes_the_formula():
    """A substitution swaps an element rather than returning the parent."""
    rng = np.random.default_rng(64)
    products = atom_substitution(PANEL["paracetamol"], rng, **RELAXED)
    assert products
    for product in products:
        assert product != Chem.CanonSmiles(PANEL["paracetamol"])
        assert (rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(product))
                != rdMolDescriptors.CalcMolFormula(
                    Chem.MolFromSmiles(PANEL["paracetamol"])))


def test_atom_insertion_and_deletion_change_the_atom_count():
    """Insertion grows the graph and deletion shrinks it."""
    rng = np.random.default_rng(77)
    size = Chem.MolFromSmiles(PANEL["ibuprofen"]).GetNumHeavyAtoms()
    for product in atom_insertion(PANEL["ibuprofen"], rng, **RELAXED):
        assert Chem.MolFromSmiles(product).GetNumHeavyAtoms() > size
    for product in atom_deletion(PANEL["ibuprofen"], rng, **RELAXED):
        assert Chem.MolFromSmiles(product).GetNumHeavyAtoms() < size


def test_append_and_delete_fragment_are_inverse_in_spirit():
    """Grafting grows the molecule, pruning shrinks it."""
    rng = np.random.default_rng(314)
    size = Chem.MolFromSmiles(PANEL["aspirin"]).GetNumHeavyAtoms()
    for product in append_fragment(PANEL["aspirin"], rng, **RELAXED):
        assert Chem.MolFromSmiles(product).GetNumHeavyAtoms() > size
    for product in delete_fragment(PANEL["aspirin"], rng, **RELAXED):
        assert Chem.MolFromSmiles(product).GetNumHeavyAtoms() < size


def test_append_fragment_accepts_a_custom_building_block_list():
    """The building-block list is user-overridable."""
    rng = np.random.default_rng(21)
    products = append_fragment(PANEL["benzene"], rng,
                               building_blocks=["Br"], **RELAXED)
    assert products
    for product in products:
        assert "Br" in product


def test_graph_mutate_can_be_restricted_and_weighted():
    """``graph_mutate`` honours an operator subset and a weight vector."""
    rng = np.random.default_rng(12)
    products = graph_mutate(PANEL["aspirin"], rng, operators=["append_fragment"],
                            weights=[1.0], **RELAXED)
    assert products
    size = Chem.MolFromSmiles(PANEL["aspirin"]).GetNumHeavyAtoms()
    for product in products:
        assert Chem.MolFromSmiles(product).GetNumHeavyAtoms() > size


def test_graph_mutate_rejects_an_unknown_operator_name():
    """A bad configuration is a programming error and does raise."""
    with pytest.raises(KeyError):
        graph_mutate(PANEL["aspirin"], np.random.default_rng(1),
                     operators=["no_such_operator"])


# ---------------------------------------------------------------------------
# Degenerate input and failure handling
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_input", ["", "[Xx]", "not_a_smiles", "c1ccccc", None])
@pytest.mark.parametrize("operator_name,operator", MUTATIONS)
def test_mutation_on_degenerate_input_returns_empty(operator_name, operator,
                                                    bad_input):
    """Degenerate input yields an empty list rather than an exception."""
    assert operator(bad_input, np.random.default_rng(1), **RELAXED) == []


@pytest.mark.parametrize("bad_input", ["", "[Xx]", "not_a_smiles", None])
@pytest.mark.parametrize("operator_name,operator", CROSSOVERS)
def test_crossover_on_degenerate_input_returns_empty(operator_name, operator,
                                                     bad_input):
    """A degenerate parent yields an empty list rather than an exception."""
    assert operator(bad_input, PANEL["aspirin"], np.random.default_rng(1),
                    **RELAXED) == []
    assert operator(PANEL["aspirin"], bad_input, np.random.default_rng(1),
                    **RELAXED) == []


def test_methane_yields_nothing_under_the_default_size_guards():
    """
    A single atom is a valid molecule, so the guards are what reject it.

    Methane parses, and grafting a building block onto it would succeed; it is
    the default lower bound of 8 heavy atoms that keeps such a product out of
    the pool. The operator must apply that bound rather than raise.
    """
    rng = np.random.default_rng(2)
    for name, operator in MUTATIONS:
        assert operator("C", rng) == [], f"{name} accepted a methane-sized product"
        assert operator("[H][H]", rng) == []


def test_failure_is_not_logged_as_a_warning(caplog):
    """A failed attempt is debug-level noise, not a warning."""
    with caplog.at_level(logging.INFO, logger="pepflex.molecule.graph_ops"):
        for seed in range(20):
            graph_mutate(PANEL["benzene"], np.random.default_rng(seed), **RELAXED)
    assert [record for record in caplog.records
            if record.levelno >= logging.WARNING] == []


def test_rdkit_logging_is_restored_after_an_operator_call():
    """
    RDKit's own logger is silenced only inside an operator, never globally.

    The exact per-stream state must come back unchanged: silencing is scoped to
    the attempt, and restoring must not switch on a stream the caller had off.
    """
    from rdkit import rdBase

    before = rdBase.LogStatus()
    graph_mutate(PANEL["aspirin"], np.random.default_rng(1), **RELAXED)
    graph_crossover(PANEL["aspirin"], PANEL["caffeine"],
                    np.random.default_rng(1), **RELAXED)
    assert rdBase.LogStatus() == before


def test_rdkit_logging_is_silenced_inside_an_attempt():
    """Inside the quiet block every rdApp stream is off."""
    from rdkit import rdBase

    with graph_ops._rdkit_quiet():
        inside = rdBase.LogStatus()
    assert "enabled" not in inside


# ---------------------------------------------------------------------------
# Size guards
# ---------------------------------------------------------------------------

def test_size_guards_are_honoured():
    """Products outside the heavy-atom bounds are dropped."""
    rng = np.random.default_rng(55)
    for _ in range(30):
        for product in graph_mutate(PANEL["ibuprofen"], rng, min_heavy_atoms=10,
                                    max_heavy_atoms=16, max_products=3):
            n_heavy = Chem.MolFromSmiles(product).GetNumHeavyAtoms()
            assert 10 <= n_heavy <= 16


def test_an_impossible_size_window_yields_nothing():
    """A window no product can satisfy gives an empty list, not an error."""
    rng = np.random.default_rng(56)
    assert graph_mutate(PANEL["aspirin"], rng, min_heavy_atoms=200,
                        max_heavy_atoms=250) == []


def test_crossover_size_guard_caps_the_children():
    """The crossover honours the upper bound too, so the pool cannot bloat."""
    rng = np.random.default_rng(57)
    for _ in range(20):
        for child in graph_crossover(PANEL["caffeine"], PANEL["ibuprofen"], rng,
                                     min_heavy_atoms=5, max_heavy_atoms=20,
                                     max_products=3):
            assert Chem.MolFromSmiles(child).GetNumHeavyAtoms() <= 20


def test_max_products_caps_the_returned_list():
    """``max_products`` bounds the number of children returned."""
    rng = np.random.default_rng(58)
    products = append_fragment(PANEL["aspirin"], rng, min_heavy_atoms=5,
                               max_products=2)
    assert len(products) <= 2


# ---------------------------------------------------------------------------
# Productivity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("operator_name,operator", MUTATIONS)
def test_mutation_is_productive(operator_name, operator):
    """
    Over 200 seeded attempts the operator actually produces something.

    The assertion is productivity, not a particular rate: a failure rate of
    30-60% is normal for graph chemistry, but an operator that never succeeds is
    broken.
    """
    rng = np.random.default_rng(1234)
    molecules = list(PANEL.values())
    successes = sum(bool(operator(molecules[attempt % len(molecules)], rng,
                                  **RELAXED))
                    for attempt in range(200))
    assert successes > 0, f"{operator_name} never produced a product"


@pytest.mark.parametrize("operator_name,operator", CROSSOVERS)
def test_crossover_is_productive(operator_name, operator):
    """Over 200 seeded attempts the crossover actually produces children."""
    rng = np.random.default_rng(4321)
    pairs = list(itertools.permutations(PANEL.values(), 2))
    successes = sum(bool(operator(*pairs[attempt % len(pairs)], rng, **RELAXED))
                    for attempt in range(200))
    assert successes > 0, f"{operator_name} never produced a child"


def test_graph_mutate_is_mostly_productive_on_drug_like_input():
    """
    The headline operator succeeds on a clear majority of attempts.

    This pins the usefulness of the module: a Graph-GA whose mutation almost
    always failed would still pass every validity test above.
    """
    rng = np.random.default_rng(999)
    successes = sum(bool(graph_mutate(PANEL["aspirin"], rng, **RELAXED))
                    for _ in range(200))
    assert successes > 100


# ---------------------------------------------------------------------------
# Rule tables and registry
# ---------------------------------------------------------------------------

def test_rule_tables_are_inspectable_and_compile():
    """Every shipped SMARTS rule compiles, so a user can inspect and extend them."""
    from rdkit.Chem import AllChem

    all_rules = (list(CUT_REACTIONS.values()) + list(JOIN_REACTIONS.values())
                 + [rule for rules in MUTATION_REACTIONS.values() for rule in rules])
    assert all_rules
    for rule in all_rules:
        assert AllChem.ReactionFromSmarts(rule) is not None
    for block in BUILDING_BLOCKS:
        assert Chem.MolFromSmiles(block) is not None


def test_registry_exposes_the_expected_keys():
    """Operators can be named from a configuration file by stable string keys."""
    expected = set(MUTATION_OPERATORS) | {"graph_mutate", "graph_crossover",
                                          "crossover_nonring", "crossover_ring"}
    assert expected.issubset(set(OPERATOR_REGISTRY.names()))


def test_registry_resolves_graph_mutate_to_a_working_operator():
    """``OPERATOR_REGISTRY.resolve`` gives back a usable operator object."""
    operator = OPERATOR_REGISTRY.resolve("graph_mutate")
    assert isinstance(operator, GraphMutator)
    children = operator(Molecule(PANEL["aspirin"]), np.random.default_rng(6),
                        **RELAXED)
    for child in children:
        assert isinstance(child, Molecule)
        assert child.is_valid
        assert child.smiles != Chem.CanonSmiles(PANEL["aspirin"])
        assert child.source_generation_params["operator"] == "graph_mutate"


def test_registered_crossover_returns_molecule_objects():
    """The crossover wrapper lifts states to ``Molecule`` objects with lineage."""
    operator = OPERATOR_REGISTRY.resolve("graph_crossover")
    assert isinstance(operator, GraphCrossover)
    parent_a, parent_b = Molecule(PANEL["aspirin"]), Molecule(PANEL["caffeine"])
    children = operator(parent_a, parent_b, np.random.default_rng(7), **RELAXED)
    for child in children:
        assert isinstance(child, Molecule) and child.is_valid
        assert child.source_generation_params["parent1_id"] == parent_a.individual_id
        assert child.history


def test_graph_mutator_adapts_to_the_round_processor():
    """``apply_mutations`` returns a state, as the round pipeline expects."""
    mutator = GraphMutator(graph_mutate, name="graph_mutate",
                           rng=np.random.default_rng(3), min_heavy_atoms=5)
    state = mutator.apply_mutations(Chem.CanonSmiles(PANEL["aspirin"]))
    assert isinstance(state, str)
    assert_valid_product(state)


def test_graph_mutator_inherits_the_shared_adapter():
    """
    The adapter is the one on ``Mutator``, not a GraphMutator-specific copy.

    It used to live here only, which is why the other families could not be
    used as round-pipeline mutation steps at all.
    """
    from pepflex.core.operators import Mutator

    assert "apply_mutations" not in vars(GraphMutator)
    assert GraphMutator.apply_mutations is Mutator.apply_mutations
    assert GraphMutator.individual_cls is Molecule


def test_graph_mutator_adapter_is_a_noop_when_nothing_is_produced():
    """A graph mutation that yields no product returns the input state itself."""
    mutator = GraphMutator(lambda state, rng, **params: [], name="never",
                           rng=np.random.default_rng(3))
    state = Chem.CanonSmiles(PANEL["aspirin"])
    assert mutator.apply_mutations(state) is state


def test_graph_mutator_adapter_honours_default_params():
    """Construction-time parameters still reach the wrapped function."""
    seen = {}

    def recording(state, rng, **params):
        """
        Records the parameters it was called with and returns one product.

        Args:
            state (str): The parent SMILES.
            rng (numpy.random.Generator): Unused.
            **params: Recorded.

        Returns:
            list: One product, the input unchanged.
        """
        seen.update(params)
        return [state]

    mutator = GraphMutator(recording, name="recording",
                           rng=np.random.default_rng(3), min_heavy_atoms=5)
    mutator.apply_mutations(Chem.CanonSmiles(PANEL["aspirin"]))
    assert seen == {"min_heavy_atoms": 5}


def test_register_graph_operators_into_a_private_registry():
    """Registration works on any registry, not only the process-wide one."""
    from pepflex.core.operators import OperatorRegistry

    registry = OperatorRegistry("test")
    keys = graph_ops.register_graph_operators(registry)
    assert "graph_crossover" in keys
    assert set(keys) == set(registry.names())


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------

def _score_by_heavy_atoms(df):
    """
    Evaluator step: scores each molecule by its heavy-atom count.

    Args:
        df (pandas.DataFrame): The frame produced by the evaluator's E0 step.

    Returns:
        pandas.DataFrame: The same frame with a deterministic 'score' column.
    """
    df["score"] = df["num_heavy_atoms"].astype(float)
    return df


def _rank_and_rebuild(df):
    """
    Evaluator ranker: sorts by score and rebuilds the Molecule objects.

    Args:
        df (pandas.DataFrame): The scored frame.

    Returns:
        tuple: The ranked molecules and their scores.
    """
    ranked = df.sort_values("score", ascending=False)
    molecules = [Molecule.from_dict(row) for row in ranked.to_dict("records")]
    return molecules, [float(score) for score in ranked["score"]]


def test_short_round_processor_run_over_a_pool_of_molecules():
    """
    A few generations of a real GA loop keep the pool valid and actually move it.

    This exercises the whole contract at once: the round processor deep-copies
    molecules, mutates their states, recombines them through
    ``Molecule.default_crossover``, evaluates, replenishes and truncates, without
    knowing any chemistry.
    """
    rng = np.random.default_rng(20261226)
    processor = RoundProcessor(rng=rng)
    mutator = GraphMutator(graph_mutate, name="graph_mutate",
                           rng=np.random.default_rng(1), min_heavy_atoms=5,
                           max_heavy_atoms=40)

    evaluator = Evaluator(evaluation_pipeline=[_score_by_heavy_atoms],
                          ranker_function=_rank_and_rebuild,
                          save_intermediate=False)

    processor.add_pipeline_step("mutation", processor._execute_mutation_step,
                                "mutate", mutator=mutator,
                                probability_of_application=0.9)
    processor.add_pipeline_step("crossover", processor._execute_crossover_step,
                                "cross", num_crossovers=4,
                                crossover_probability_per_pair=0.9)
    processor.add_pipeline_step("evaluation", processor._execute_evaluation_step,
                                "evaluate", evaluator_instance=evaluator)
    processor.add_pipeline_step("truncation", processor._execute_truncation_step,
                                "truncate", max_size=10)

    pool = PoolManager(individual_cls=Molecule)
    for smiles in PANEL.values():
        pool.add_individual(Molecule(smiles))
    start_states = {molecule.smiles for molecule in pool.get_all_individuals()}

    for generation in range(3):
        pool, logs = processor.run_round(pool, round_name=f"gen{generation}")
        assert not logs.empty
        assert 0 < pool.get_pool_size() <= 10
        for molecule in pool.get_all_individuals():
            assert isinstance(molecule, Molecule)
            assert molecule.is_valid, f"invalid molecule in pool: {molecule.smiles}"
            assert "." not in molecule.smiles
            assert molecule.smiles == Chem.CanonSmiles(molecule.smiles)

    final_states = {molecule.smiles for molecule in pool.get_all_individuals()}
    assert final_states != start_states, "the operators did not change the pool"
    assert final_states - start_states, "no new structure was discovered"
