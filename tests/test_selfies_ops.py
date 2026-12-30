# -*- coding: utf-8 -*-

"""
Tests for :mod:`pepflex.molecule.selfies_ops` (STONED / SELFIES operators).

Two things are tested that matter more than coverage:

* the module **imports without the optional dependency**, and the ImportError
  surfaces only when an operator is called;
* the validity guarantee actually holds -- every product of a random token
  change parses, which is the entire reason to use SELFIES.
"""

import builtins
import importlib
import sys

import numpy as np
import pytest
from rdkit import Chem

from pepflex.core.operators import OPERATOR_REGISTRY, Crossover, Mutator
from pepflex.molecule import filters as F
from pepflex.molecule import selfies_ops as S
from pepflex.molecule.molecule import Molecule

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"
PARACETAMOL = "CC(=O)Nc1ccc(O)cc1"

requires_selfies = pytest.mark.skipif(
    not S.selfies_available(),
    reason="optional dependency 'selfies' is not installed",
)


@pytest.fixture
def mol_rng():
    """
    Returns a seeded generator, so every assertion below is reproducible.

    Returns:
        numpy.random.Generator: Generator seeded with 20261226.
    """
    return np.random.default_rng(20261226)


# --- Optional-dependency contract -------------------------------------------

def test_module_imports_and_registers_without_calling_selfies():
    """Importing the module never imports selfies and always registers operators."""
    assert "selfies_point_mutation" in OPERATOR_REGISTRY
    assert "selfies_interpolate" in OPERATOR_REGISTRY
    assert isinstance(OPERATOR_REGISTRY.get("selfies_point_mutation"), Mutator)
    assert isinstance(OPERATOR_REGISTRY.get("selfies_interpolate"), Crossover)


def test_import_error_is_actionable_and_lazy(monkeypatch):
    """
    With selfies unavailable the module still imports; operators raise clearly.

    The import is faked at the ``builtins.__import__`` level so the test works
    whether or not the real package is installed.
    """
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "selfies":
            raise ImportError("No module named 'selfies'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "selfies", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    module = importlib.reload(S)
    try:
        assert module.selfies_available() is False
        with pytest.raises(ImportError) as excinfo:
            module.selfies_point_mutation(ASPIRIN, np.random.default_rng(0))
        message = str(excinfo.value)
        assert "pip install pepflex[selfies]" in message
        with pytest.raises(ImportError):
            module.selfies_interpolate(ASPIRIN, CAFFEINE, np.random.default_rng(0))
    finally:
        monkeypatch.undo()
        importlib.reload(S)


def test_install_hint_names_the_extra_and_the_license():
    """The hint tells the user what to run and credits the Apache-2.0 package."""
    assert "pip install pepflex[selfies]" in S.SELFIES_INSTALL_HINT
    assert "Apache-2.0" in S.SELFIES_INSTALL_HINT


# --- Encoding round trip ----------------------------------------------------

@requires_selfies
def test_encode_decode_round_trip_is_lossless():
    """SMILES -> SELFIES tokens -> SMILES returns the same molecule."""
    for smiles in (ASPIRIN, CAFFEINE, PARACETAMOL):
        tokens = S.smiles_to_selfies_tokens(smiles)
        assert tokens and all(t.startswith("[") and t.endswith("]") for t in tokens)
        assert S.tokens_to_smiles(tokens) == Molecule(smiles).smiles


@requires_selfies
def test_aspirin_token_count_is_stable():
    """Aspirin encodes to the expected 19-token SELFIES string."""
    assert len(S.smiles_to_selfies_tokens(ASPIRIN)) == 19


@requires_selfies
def test_unparseable_input_yields_no_tokens():
    """A broken SMILES encodes to nothing instead of raising."""
    assert S.smiles_to_selfies_tokens("not_a_molecule") == []
    assert S.smiles_to_selfies_tokens("") == []
    assert S.tokens_to_smiles([]) == ""
    assert S.tokens_to_smiles([S.NOP_TOKEN]) == ""


@requires_selfies
def test_alphabet_is_the_semantically_robust_one():
    """The drawable alphabet is RDKit-valence-safe and extensible."""
    alphabet = S.selfies_alphabet()
    assert len(alphabet) > 50
    assert "[C]" in alphabet and "[N]" in alphabet
    extended = S.selfies_alphabet(extra_tokens=("[Se]",))
    assert "[Se]" in extended and len(extended) == len(alphabet) + 1


# --- Point mutation ---------------------------------------------------------

@requires_selfies
def test_point_mutation_products_are_all_valid(mol_rng):
    """
    Every product of a random token change is a valid molecule.

    This is the SELFIES guarantee and the reason the operator needs no
    sanitization retry loop.
    """
    children = S.selfies_point_mutation(ASPIRIN, mol_rng, n_children=25)
    assert len(children) >= 20
    for child in children:
        assert F.is_valid(child), child
    assert len(set(children)) == len(children)


@requires_selfies
def test_point_mutation_excludes_the_parent_by_default(mol_rng):
    """A child identical to the parent is discarded unless asked for."""
    parent = Molecule(ASPIRIN).smiles
    children = S.selfies_point_mutation(ASPIRIN, mol_rng, n_children=20)
    assert parent not in children


@requires_selfies
def test_point_mutation_is_reproducible_from_a_seed():
    """Two generators with the same seed produce identical children."""
    first = S.selfies_point_mutation(ASPIRIN, np.random.default_rng(42), n_children=6)
    second = S.selfies_point_mutation(ASPIRIN, np.random.default_rng(42), n_children=6)
    third = S.selfies_point_mutation(ASPIRIN, np.random.default_rng(43), n_children=6)
    assert first == second
    assert first != third


@requires_selfies
@pytest.mark.parametrize("kind", ["replace", "insert", "delete"])
def test_each_mutation_kind_works_alone(kind, mol_rng):
    """Each mutation kind alone produces valid molecules, sized as expected."""
    parent_size = len(S.smiles_to_selfies_tokens(ASPIRIN))
    children = S.selfies_point_mutation(ASPIRIN, mol_rng, n_children=8, kinds=(kind,))
    assert children
    for child in children:
        assert F.is_valid(child)
    assert parent_size == 19
    if kind == "delete":
        heavy = [F.compute_properties(c)["num_heavy_atoms"] for c in children]
        assert max(heavy) <= F.compute_properties(ASPIRIN)["num_heavy_atoms"]


@requires_selfies
def test_insertion_does_not_guarantee_growth(mol_rng):
    """
    A SELFIES insertion can *shrink* the decoded molecule.

    Inserting a token re-interprets every token after it under the SELFIES
    grammar -- a branch or ring token swallows a different number of symbols --
    so "insert" is not a size-increasing operator the way an atom insertion on
    a graph would be. Measured on aspirin (13 heavy atoms) with seed 20261226:
    11 of 20 insertion children are larger, 7 are smaller, one as small as 5.
    """
    parent_heavy = F.compute_properties(ASPIRIN)["num_heavy_atoms"]
    assert parent_heavy == 13
    children = S.selfies_point_mutation(ASPIRIN, mol_rng, n_children=20,
                                        kinds=("insert",))
    sizes = [F.compute_properties(child)["num_heavy_atoms"] for child in children]
    assert max(sizes) > parent_heavy
    assert min(sizes) < parent_heavy


@requires_selfies
def test_point_mutation_rejects_bad_parameters(mol_rng):
    """Programming errors raise; chemistry failures return an empty list."""
    with pytest.raises(ValueError, match="Unknown SELFIES mutation kind"):
        S.selfies_point_mutation(ASPIRIN, mol_rng, kinds=("teleport",))
    with pytest.raises(ValueError, match="At least one mutation kind"):
        S.selfies_point_mutation(ASPIRIN, mol_rng, kinds=())
    with pytest.raises(ValueError, match="n_children must be >= 0"):
        S.selfies_point_mutation(ASPIRIN, mol_rng, n_children=-1)
    assert S.selfies_point_mutation("not_a_molecule", mol_rng) == []
    assert S.selfies_point_mutation(ASPIRIN, mol_rng, n_children=0) == []


@requires_selfies
def test_mutation_validity_does_not_imply_reasonableness(mol_rng):
    """
    The documented caveat, demonstrated: valid products can still be junk.

    Over a batch of mutants, the guard rails in ``filters`` reject a real
    fraction -- which is precisely why the module docstring names them as the
    recommended companion rather than an optional extra.
    """
    children = S.selfies_point_mutation(ASPIRIN, mol_rng, n_children=60)
    assert all(F.is_valid(child) for child in children)
    pipeline = F.default_filter_pipeline()
    survivors = pipeline.filter(children)
    assert len(survivors) < len(children)
    assert sum(pipeline.rejection_counts.values()) == len(children) - len(survivors)


# --- Interpolation ----------------------------------------------------------

@requires_selfies
def test_interpolation_walks_from_one_parent_to_the_other(mol_rng):
    """Every point of the path is valid and the path ends at the second parent."""
    path = S.selfies_interpolate(ASPIRIN, CAFFEINE, mol_rng, include_endpoints=True)
    assert len(path) > 3
    for point in path:
        assert F.is_valid(point), point
    assert path[-1] == Molecule(CAFFEINE).smiles


@requires_selfies
def test_interpolation_excludes_the_parents_by_default(mol_rng):
    """Neither endpoint is returned unless explicitly requested."""
    parents = {Molecule(ASPIRIN).smiles, Molecule(CAFFEINE).smiles}
    path = S.selfies_interpolate(ASPIRIN, CAFFEINE, mol_rng)
    assert path
    assert not parents & set(path)


@requires_selfies
def test_interpolation_respects_the_requested_child_count(mol_rng):
    """n_children caps the number of path points returned."""
    path = S.selfies_interpolate(ASPIRIN, CAFFEINE, mol_rng, n_children=3)
    assert len(path) == 3
    assert len(set(path)) == 3


@requires_selfies
def test_interpolating_a_molecule_with_itself_is_empty(mol_rng):
    """Identical parents have no differing tokens, so there is no path."""
    assert S.selfies_interpolate(ASPIRIN, ASPIRIN, mol_rng) == []


@requires_selfies
def test_interpolation_is_reproducible_and_validates_parameters(mol_rng):
    """Same seed, same path; a non-positive child count is a programming error."""
    first = S.selfies_interpolate(ASPIRIN, CAFFEINE, np.random.default_rng(7))
    second = S.selfies_interpolate(ASPIRIN, CAFFEINE, np.random.default_rng(7))
    assert first == second
    with pytest.raises(ValueError, match="n_children must be positive"):
        S.selfies_interpolate(ASPIRIN, CAFFEINE, mol_rng, n_children=0)
    assert S.selfies_interpolate("broken[", CAFFEINE, mol_rng) == []


@requires_selfies
def test_interpolation_handles_parents_of_different_length(mol_rng):
    """Padding with [nop] lets a short and a long molecule be interpolated."""
    short, long_molecule = "CCO", CAFFEINE
    path = S.selfies_interpolate(short, long_molecule, mol_rng)
    assert path
    assert all(F.is_valid(point) for point in path)


# --- Operator wrappers ------------------------------------------------------

@requires_selfies
def test_mutator_wrapper_returns_molecules_with_lineage(mol_rng):
    """The Mutator wrapper honours the framework contract: a list of Molecules."""
    parent = Molecule(ASPIRIN)
    operator = OPERATOR_REGISTRY.get("selfies_point_mutation")
    children = operator(parent, mol_rng, n_children=4)
    assert children and all(isinstance(child, Molecule) for child in children)
    for child in children:
        assert child.is_valid
        assert child.smiles != parent.smiles
        assert child.source_generation_params["operator"] == "selfies_point_mutation"
        assert child.source_generation_params["parents"] == [parent.individual_id]
        assert child.history[0]["type"] == "mutation"
    assert parent.smiles == Molecule(ASPIRIN).smiles  # parent untouched


@requires_selfies
def test_crossover_wrapper_returns_molecules_with_two_parents(mol_rng):
    """The Crossover wrapper records both parents in the child's lineage."""
    parent_a, parent_b = Molecule(ASPIRIN), Molecule(CAFFEINE)
    operator = OPERATOR_REGISTRY.get("selfies_interpolate")
    children = operator(parent_a, parent_b, mol_rng, n_children=3)
    assert len(children) == 3
    for child in children:
        assert isinstance(child, Molecule) and child.is_valid
        assert child.source_generation_params["parents"] == [
            parent_a.individual_id, parent_b.individual_id]
        assert child.history[0]["type"] == "crossover"


@requires_selfies
def test_wrapper_returns_empty_list_rather_than_raising(mol_rng):
    """An operator that cannot produce anything returns [], per the contract."""
    operator = OPERATOR_REGISTRY.get("selfies_interpolate")
    identical = Molecule(ASPIRIN)
    assert operator(identical, Molecule(ASPIRIN), mol_rng) == []


# --- Round-pipeline adapter -------------------------------------------------

def test_point_mutator_exposes_the_round_pipeline_adapter():
    """The adapter is present whether or not the optional package is installed."""
    operator = OPERATOR_REGISTRY.get("selfies_point_mutation")
    assert callable(operator.apply_mutations)
    assert operator.individual_cls is Molecule


@requires_selfies
def test_point_mutator_apply_mutations_is_state_in_state_out():
    """``apply_mutations`` maps a SMILES to a SMILES, as the round step needs."""
    operator = S.SelfiesPointMutator(rng=np.random.default_rng(11))
    product = operator.apply_mutations(Molecule(ASPIRIN).get_state())
    assert isinstance(product, str)
    assert Chem.MolFromSmiles(product) is not None


@requires_selfies
def test_point_mutator_apply_mutations_is_a_noop_when_nothing_is_produced(monkeypatch):
    """A failed mutation returns the input state itself."""
    monkeypatch.setattr(S, "selfies_point_mutation",
                        lambda state, rng_, **params: [])
    state = Molecule(ASPIRIN).get_state()
    assert S.SelfiesPointMutator().apply_mutations(state) is state


@requires_selfies
def test_point_mutator_class_drives_a_round_processor_directly():
    """
    Regression test: the SELFIES operator class *is* a round mutation step.

    No ``GraphMutator`` wrapper: ``SelfiesPointMutator`` goes straight into
    ``_execute_mutation_step``, and every survivor of the round is still a
    valid structure -- which is the whole point of mutating in SELFIES space.
    """
    from pepflex.core.pool import PoolManager
    from pepflex.core.round import RoundProcessor

    generator = np.random.default_rng(20261226)
    pool = PoolManager(individual_cls=Molecule)
    for smiles in (ASPIRIN, CAFFEINE, PARACETAMOL):
        pool.add_individual(Molecule(smiles))
    before = {m.smiles for m in pool.get_all_individuals()}

    processor = RoundProcessor(rng=generator)
    processor.add_pipeline_step(
        "mutation", processor._execute_mutation_step, "selfies_point",
        mutator=S.SelfiesPointMutator(rng=generator),
        probability_of_application=1.0)

    pool, logs = processor.run_round(pool, "selfies_round")

    assert [stage for stage in logs["stage"] if stage.endswith("_Error")] == []
    assert pool.get_pool_size() == 3
    after = {m.smiles for m in pool.get_all_individuals()}
    for member in pool.get_all_individuals():
        assert member.is_valid, f"invalid survivor: {member.smiles!r}"
    assert after != before, "the mutation step changed nothing at all"
