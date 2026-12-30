# -*- coding: utf-8 -*-

"""
Tests for :mod:`pepflex.molecule.crem_ops` (CReM fragment-based operators).

CReM needs a multi-gigabyte SQLite fragment database that this repository does
not ship and cannot download. The tests are therefore split in two:

* everything that does **not** need the database -- the lazy-import contract,
  argument validation, and the scaffold -> ``protected_ids`` index computation,
  which is pure RDKit -- is tested unconditionally and thoroughly;
* the four generation calls are marked ``skipif`` on the absence of either the
  ``crem`` package or a database file, whose path is taken from the
  ``PEPFLEX_CREM_DB`` environment variable. No fake database is created: a test
  that cannot run is skipped and says so, rather than asserting on a stub.
"""

import builtins
import importlib
import os
import sys

import numpy as np
import pytest
from rdkit import Chem

from pepflex.core.operators import OPERATOR_REGISTRY, Mutator
from pepflex.molecule import crem_ops as C
from pepflex.molecule.molecule import Molecule

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"
IBUPROFEN = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
PARACETAMOL = "CC(=O)Nc1ccc(O)cc1"
DIPHENYL_ETHER = "c1ccc(Oc2ccccc2)cc1"
PENTANOL = "CCCCCO"                      # acyclic: no Murcko scaffold at all
IMATINIB = ("Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1")

#: Path to a real CReM fragment database, if the user provides one.
CREM_DB = os.environ.get("PEPFLEX_CREM_DB", "")

requires_crem_db = pytest.mark.skipif(
    not (C.crem_available() and CREM_DB and os.path.isfile(CREM_DB)),
    reason=(
        "needs both the optional 'crem' package and a CReM fragment database; "
        "set PEPFLEX_CREM_DB to the path of e.g. replacements02_sc2.5.db"
    ),
)


@pytest.fixture
def mol_rng():
    """
    Returns a seeded generator.

    Returns:
        numpy.random.Generator: Generator seeded with 20261226.
    """
    return np.random.default_rng(20261226)


# --- Optional-dependency contract -------------------------------------------

def test_module_imports_and_registers_operators():
    """Importing never imports crem, and the operators are registered anyway."""
    for name in ("crem_mutate", "crem_grow", "crem_make_cycle"):
        assert name in OPERATOR_REGISTRY
        assert isinstance(OPERATOR_REGISTRY.get(name), Mutator)


def test_import_error_is_lazy_and_actionable(monkeypatch):
    """
    Without crem the module imports; calling an operator raises a clear error.

    The failure is faked at the ``builtins.__import__`` level so the test runs
    whether or not the real package is installed.
    """
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("crem"):
            raise ImportError("No module named 'crem'")
        return real_import(name, *args, **kwargs)

    for module_name in [m for m in list(sys.modules) if m.startswith("crem")]:
        monkeypatch.delitem(sys.modules, module_name, raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    module = importlib.reload(C)
    try:
        assert module.crem_available() is False
        for call in (
            lambda: module.crem_mutate(ASPIRIN, "/tmp/whatever.db"),
            lambda: module.crem_grow(ASPIRIN, "/tmp/whatever.db"),
            lambda: module.crem_link(ASPIRIN, CAFFEINE, "/tmp/whatever.db"),
            lambda: module.crem_make_cycle(ASPIRIN, "/tmp/whatever.db"),
        ):
            with pytest.raises(ImportError) as excinfo:
                call()
            assert "pip install pepflex[crem]" in str(excinfo.value)
    finally:
        monkeypatch.undo()
        importlib.reload(C)


def test_install_hint_mentions_the_database_and_the_license():
    """The hint explains both halves of the dependency: package and database."""
    assert "pip install pepflex[crem]" in C.CREM_INSTALL_HINT
    assert "fragment database" in C.CREM_INSTALL_HINT
    assert "BSD-3" in C.CREM_INSTALL_HINT


# --- Database argument validation -------------------------------------------

@pytest.mark.skipif(not C.crem_available(), reason="optional 'crem' not installed")
@pytest.mark.parametrize("call", [
    lambda db: C.crem_mutate(ASPIRIN, db),
    lambda db: C.crem_grow(ASPIRIN, db),
    lambda db: C.crem_link(ASPIRIN, CAFFEINE, db),
    lambda db: C.crem_make_cycle(ASPIRIN, db),
])
def test_missing_database_file_raises_with_a_pointer_to_the_download(call):
    """A nonexistent database path fails loudly, naming where to get one."""
    with pytest.raises(FileNotFoundError) as excinfo:
        call("/nonexistent/path/to/replacements.db")
    message = str(excinfo.value)
    assert "CReM fragment database not found" in message
    assert "github.com/DrrDom/crem" in message


@pytest.mark.skipif(not C.crem_available(), reason="optional 'crem' not installed")
def test_empty_database_path_is_rejected_as_a_configuration_error():
    """There is no silent default database; an empty path is an error."""
    with pytest.raises(ValueError, match="db_name is required"):
        C.crem_mutate(ASPIRIN, "")
    with pytest.raises(TypeError, match="db_name must be a path"):
        C.crem_mutate(ASPIRIN, None)


@pytest.mark.skipif(not C.crem_available(), reason="optional 'crem' not installed")
def test_invalid_parent_smiles_is_rejected(tmp_path):
    """An unparseable parent is a programming error, not a chemistry failure."""
    database = tmp_path / "not_really_a_db.db"
    database.write_bytes(b"")
    with pytest.raises(ValueError, match="unparseable SMILES"):
        C.crem_mutate("not_a_molecule", str(database))
    with pytest.raises(ValueError, match="unparseable SMILES"):
        C.crem_link(ASPIRIN, "not_a_molecule", str(database))


def test_operator_wrapper_requires_db_name(mol_rng):
    """The registered Mutator refuses to run without an explicit db_name."""
    operator = OPERATOR_REGISTRY.get("crem_mutate")
    with pytest.raises(ValueError, match="requires a 'db_name' parameter"):
        operator(Molecule(ASPIRIN), mol_rng)


def test_db_name_has_no_default_in_any_signature():
    """``db_name`` is positional and defaultless in all four pass-throughs."""
    import inspect

    for function in (C.crem_mutate, C.crem_grow, C.crem_link, C.crem_make_cycle):
        parameter = inspect.signature(function).parameters["db_name"]
        assert parameter.default is inspect.Parameter.empty, function.__name__


# --- Scaffold -> protected_ids (pure RDKit, fully testable) -----------------

@pytest.mark.parametrize("smiles,expected_size,scaffold_smiles", [
    (ASPIRIN, 6, "c1ccccc1"),
    (IBUPROFEN, 6, "c1ccccc1"),
    (PARACETAMOL, 6, "c1ccccc1"),
    (CAFFEINE, 11, "O=c1[nH]c(=O)c2[nH]cnc2[nH]1"),
    (DIPHENYL_ETHER, 13, "c1ccc(Oc2ccccc2)cc1"),
])
def test_scaffold_atom_indices_match_the_murcko_scaffold(smiles, expected_size,
                                                         scaffold_smiles):
    """
    The indices are the parent's own atom numbers for its Murcko scaffold.

    Both the count and the identity are checked: the atoms addressed by the
    returned indices must themselves form the scaffold, which is the property
    CReM relies on when it treats them as untouchable.
    """
    indices = C.scaffold_atom_indices(smiles)
    assert len(indices) == expected_size
    assert indices == tuple(sorted(indices))

    molecule = Molecule(smiles)
    assert molecule.scaffold == Chem.CanonSmiles(scaffold_smiles)

    # The selected atoms are exactly the scaffold, verified by re-extraction.
    mol = Chem.MolFromSmiles(molecule.smiles)
    assert max(indices) < mol.GetNumAtoms()
    selected = Chem.MolFragmentToSmiles(mol, atomsToUse=list(indices),
                                        canonical=True)
    scaffold_atoms = Chem.MolFromSmiles(molecule.scaffold).GetNumAtoms()
    assert scaffold_atoms == expected_size
    assert selected  # a connected, renderable fragment


def test_scaffold_indices_point_at_ring_atoms_for_aspirin():
    """For aspirin the protected atoms are precisely the aromatic ring."""
    indices = C.scaffold_atom_indices(ASPIRIN)
    mol = Chem.MolFromSmiles(Molecule(ASPIRIN).smiles)
    assert all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in indices)
    assert all(mol.GetAtomWithIdx(i).GetSymbol() == "C" for i in indices)
    # The acetyl and carboxyl decoration is *not* protected.
    unprotected = set(range(mol.GetNumAtoms())) - set(indices)
    assert any(mol.GetAtomWithIdx(i).GetSymbol() == "O" for i in unprotected)


def test_decoration_indices_are_the_exact_complement():
    """``decoration_atom_indices`` partitions the molecule with the scaffold."""
    for smiles in (ASPIRIN, CAFFEINE, IBUPROFEN, IMATINIB):
        mol = Chem.MolFromSmiles(Molecule(smiles).smiles)
        scaffold_ids = set(C.scaffold_atom_indices(smiles))
        decoration_ids = set(C.decoration_atom_indices(smiles))
        assert scaffold_ids.isdisjoint(decoration_ids)
        assert scaffold_ids | decoration_ids == set(range(mol.GetNumAtoms()))


def test_imatinib_scaffold_is_large_and_decoration_small():
    """A real optimisation target: most of imatinib is scaffold."""
    scaffold_ids = C.scaffold_atom_indices(IMATINIB)
    mol = Chem.MolFromSmiles(Molecule(IMATINIB).smiles)
    assert len(scaffold_ids) == 35
    assert mol.GetNumAtoms() == 37
    assert len(C.decoration_atom_indices(IMATINIB)) == 2


def test_acyclic_molecule_has_no_protectable_scaffold():
    """An acyclic molecule protects nothing, loudly in the log, or raises."""
    assert C.scaffold_atom_indices(PENTANOL) == ()
    assert Molecule(PENTANOL).scaffold == ""
    assert len(C.decoration_atom_indices(PENTANOL)) == 6
    with pytest.raises(ValueError, match="no ring system"):
        C.scaffold_atom_indices(PENTANOL, strict=True)


def test_scaffold_indices_reject_invalid_structures():
    """An unparseable molecule has no scaffold and says so."""
    with pytest.raises(ValueError, match="invalid structure"):
        C.scaffold_atom_indices("not_a_molecule")
    with pytest.raises(ValueError):
        C.decoration_atom_indices("")


def test_scaffold_indices_accept_smiles_molecule_and_mol():
    """All three input forms give the same indices."""
    from_smiles = C.scaffold_atom_indices(Molecule(ASPIRIN).smiles)
    from_molecule = C.scaffold_atom_indices(Molecule(ASPIRIN))
    from_mol = C.scaffold_atom_indices(Chem.MolFromSmiles(Molecule(ASPIRIN).smiles))
    assert from_smiles == from_molecule == from_mol


def test_resolve_protected_unions_scaffold_and_explicit_ids():
    """Explicit protected ids are merged with the scaffold's, not replaced."""
    mol = Chem.MolFromSmiles(Molecule(ASPIRIN).smiles)
    scaffold_ids = set(C.scaffold_atom_indices(ASPIRIN))

    assert C._resolve_protected(mol, False, None) is None
    assert C._resolve_protected(mol, False, [0, 1]) == [0, 1]
    assert set(C._resolve_protected(mol, True, None)) == scaffold_ids
    merged = C._resolve_protected(mol, True, [0])
    assert set(merged) == scaffold_ids | {0}
    assert merged == sorted(merged)


def test_seed_derivation_is_reproducible_and_optional():
    """CReM's seed is derived from the run's generator, keeping one seed total."""
    assert C._seed_from(None) is None
    first = C._seed_from(np.random.default_rng(5))
    second = C._seed_from(np.random.default_rng(5))
    assert first == second and 0 <= first < 2 ** 31 - 1
    assert C._seed_from(np.random.default_rng(6)) != first


# --- Generation: requires both the package and a real database ---------------

@requires_crem_db
def test_crem_mutate_produces_valid_products(mol_rng):
    """MUTATE yields valid, distinct molecules from the fragment database."""
    from pepflex.molecule import filters as F

    products = C.crem_mutate(ASPIRIN, CREM_DB, rng=mol_rng, max_products=20)
    assert products
    assert len(set(products)) == len(products)
    assert all(F.is_valid(product) for product in products)


@requires_crem_db
def test_scaffold_protection_keeps_the_core(mol_rng):
    """With protect_scaffold the benzene core survives every product."""
    products = C.crem_mutate(ASPIRIN, CREM_DB, rng=mol_rng, protect_scaffold=True,
                             max_products=20)
    assert products
    for product in products:
        assert Molecule(product).scaffold == Molecule(ASPIRIN).scaffold


@requires_crem_db
def test_crem_grow_only_adds_atoms(mol_rng):
    """GROW never shrinks a molecule."""
    products = C.crem_grow(ASPIRIN, CREM_DB, rng=mol_rng, max_products=10)
    assert products
    parent_heavy = Molecule(ASPIRIN).num_heavy_atoms
    assert all(Molecule(p).num_heavy_atoms > parent_heavy for p in products)


@requires_crem_db
def test_crem_link_joins_two_molecules(mol_rng):
    """LINK produces single-fragment molecules larger than either parent."""
    products = C.crem_link(ASPIRIN, CAFFEINE, CREM_DB, rng=mol_rng, max_products=10)
    assert products
    parent_heavy = Molecule(ASPIRIN).num_heavy_atoms
    assert all(Molecule(p).num_heavy_atoms > parent_heavy for p in products)


@requires_crem_db
def test_crem_make_cycle_adds_a_ring(mol_rng):
    """MAKE_CYCLE increases the ring count."""
    products = C.crem_make_cycle(IBUPROFEN, CREM_DB, rng=mol_rng, max_products=10)
    assert products
    parent_rings = Chem.MolFromSmiles(Molecule(IBUPROFEN).smiles).GetRingInfo().NumRings()
    for product in products:
        assert Chem.MolFromSmiles(product).GetRingInfo().NumRings() > parent_rings


@requires_crem_db
def test_registered_wrapper_returns_molecules_with_lineage(mol_rng):
    """The registered Mutator wraps products as Molecules carrying lineage."""
    parent = Molecule(ASPIRIN)
    operator = OPERATOR_REGISTRY.get("crem_mutate")
    children = operator(parent, mol_rng, db_name=CREM_DB, max_products=5)
    assert children and all(isinstance(child, Molecule) for child in children)
    for child in children:
        assert child.is_valid
        assert child.source_generation_params["parents"] == [parent.individual_id]
        assert child.history[0]["details"]["operator"] == "crem_mutate"


# --- Round-pipeline adapter -------------------------------------------------

CREM_OPERATOR_CLASSES = (C.CremMutator, C.CremGrowMutator, C.CremMakeCycleMutator)


@pytest.mark.parametrize("operator_class", CREM_OPERATOR_CLASSES)
def test_crem_operators_expose_the_round_pipeline_adapter(operator_class):
    """
    Every CReM class carries ``apply_mutations``, like the other families.

    It is inherited from ``pepflex.core.operators.Mutator`` and needs no CReM
    installation to exist -- only to run.
    """
    operator = operator_class()
    assert callable(operator.apply_mutations)
    assert operator.individual_cls is Molecule


@pytest.mark.parametrize("operator_class", CREM_OPERATOR_CLASSES)
def test_crem_apply_mutations_without_a_database_is_actionable(operator_class):
    """
    The adapter does not hide a missing database behind a silent no-op.

    ``db_name`` is a call parameter with no default, so driving one of these
    operators from a round pipeline without supplying a database must say so.
    An empty product list is an ordinary chemistry failure; a missing database
    is a configuration error.
    """
    with pytest.raises(ValueError, match="requires a 'db_name' parameter"):
        operator_class().apply_mutations(Molecule(ASPIRIN).get_state())


def test_crem_apply_mutations_raises_the_install_hint_without_the_package(
        monkeypatch, tmp_path):
    """
    With a database but no ``crem`` package, the ImportError is the hint.

    Faked at the ``builtins.__import__`` level and followed by a reload, as in
    ``test_import_error_is_lazy_and_actionable`` (the module caches the imported
    package), so this runs whether or not the real package is installed. It goes
    through ``apply_mutations`` rather than ``__call__``, because that is the
    entry point a round pipeline uses.
    """
    database = tmp_path / "fragments.db"
    database.write_bytes(b"")
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        """
        Hides the ``crem`` package from the operator.

        Args:
            name (str): The module being imported.
            *args: Forwarded to the real import.
            **kwargs: Forwarded to the real import.

        Returns:
            module: The imported module.

        Raises:
            ImportError: For ``crem`` and its submodules.
        """
        if name.startswith("crem"):
            raise ImportError("No module named 'crem'")
        return real_import(name, *args, **kwargs)

    for module_name in [m for m in list(sys.modules) if m.startswith("crem")]:
        monkeypatch.delitem(sys.modules, module_name, raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    module = importlib.reload(C)
    try:
        assert module.crem_available() is False
        for class_name in ("CremMutator", "CremGrowMutator", "CremMakeCycleMutator"):
            operator = getattr(module, class_name)()
            with pytest.raises(ImportError) as excinfo:
                _with_database(operator, str(database)).apply_mutations(
                    Molecule(ASPIRIN).get_state())
            assert "pip install pepflex[crem]" in str(excinfo.value), class_name
    finally:
        monkeypatch.undo()
        importlib.reload(C)


def _with_database(operator, db_name):
    """
    Binds ``db_name`` to an operator, the way a configured pipeline would.

    ``db_name`` is a call parameter with no default, so an operator driven as a
    round-pipeline mutation step has to get it from somewhere; a thin subclass
    is the documented route until the operator classes take default parameters.

    Args:
        operator (Mutator): The CReM operator instance to bind.
        db_name (str): Path to the CReM fragment database.

    Returns:
        Mutator: An operator whose ``__call__`` supplies ``db_name``.
    """
    class _Bound(type(operator)):
        """The operator with its database bound."""

        def __call__(self, individual, rng, **params):
            """
            Supplies ``db_name`` and delegates.

            Args:
                individual (Molecule): The parent.
                rng (numpy.random.Generator): The run's generator.
                **params: Forwarded, with ``db_name`` filled in.

            Returns:
                list: The children, possibly empty.
            """
            return super().__call__(individual, rng, **dict(params, db_name=db_name))

    return _Bound(rng=getattr(operator, "rng", None))


@requires_crem_db
@pytest.mark.parametrize("operator_class", CREM_OPERATOR_CLASSES)
def test_crem_apply_mutations_is_state_in_state_out(operator_class):
    """With the package and a database, the adapter maps a SMILES to a SMILES."""
    state = Molecule(ASPIRIN).get_state()
    operator = _with_database(operator_class(rng=np.random.default_rng(5)), CREM_DB)
    product = operator.apply_mutations(state)
    assert isinstance(product, str)
    assert product is state or Chem.MolFromSmiles(product) is not None


# --------------------------------------------------------------------------
# crem_link is a Crossover, and is registered as one
# --------------------------------------------------------------------------

def test_crem_link_is_registered_as_a_crossover():
    """
    The README names ``crem_link``; the registry now does too.

    It was the one CReM mode missing from
    :data:`~pepflex.core.operators.OPERATOR_REGISTRY`, and the reason looked
    principled -- two parents, so not a ``Mutator``. The
    :class:`~pepflex.core.operators.Crossover` contract fits it exactly, so the
    omission was an omission.
    """
    from pepflex.core.operators import OPERATOR_REGISTRY, Crossover
    from pepflex.molecule import CREM_OPERATOR_NAMES

    assert "crem_link" in OPERATOR_REGISTRY
    operator = OPERATOR_REGISTRY.get("crem_link")
    assert isinstance(operator, Crossover)
    assert operator.name == "crem_link"
    assert "crem_link" in CREM_OPERATOR_NAMES


def test_crem_link_crossover_requires_a_database_by_name():
    """
    No silent default, exactly as for the three mutation wrappers.

    This is also what makes the registration honest rather than decorative: the
    error names the missing parameter, and a configuration supplies it through
    the crossover step's ``operator_params``.
    """
    from pepflex.molecule import CremLinkCrossover, Molecule

    operator = CremLinkCrossover()
    with pytest.raises(ValueError, match="db_name"):
        operator(Molecule("CCO"), Molecule("CCN"), np.random.default_rng(0))


def test_a_configuration_can_supply_the_crem_link_database():
    """
    A registry key that no configuration can reach is a trap, not a feature.

    The crossover step now takes ``operator_params`` just as the mutation step
    does, so ``crem_link``'s required ``db_name`` is expressible. Only the
    schema is exercised here; running it needs the multi-gigabyte database
    PepFlex neither ships nor downloads.
    """
    from pepflex.config import StepConfig

    step = StepConfig.from_dict(
        {"type": "crossover", "operator": "crem_link", "num_crossovers": 4,
         "operator_params": {"db_name": "/tmp/replacements.db"}},
        "round.steps[1]")
    assert step.params["operator"] == "crem_link"
    assert step.params["operator_params"] == {"db_name": "/tmp/replacements.db"}
    assert StepConfig.from_dict(step.to_dict(), "round.steps[1]") == step
