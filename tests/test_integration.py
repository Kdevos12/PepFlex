# -*- coding: utf-8 -*-

"""
Integration tests: the whole package, exercised together.

Every other test module in this suite tests one layer in isolation. This one
is the opposite: the molecule modules were written independently and had never
been imported into the same process before, so the questions here are the
cross-module ones.

* Is the advertised public API actually exported, and is each name the object
  it claims to be?
* Does ``pepflex.molecule`` import with neither ``selfies`` nor ``crem``
  installed, and do those operators fail only when *called*, with a message
  naming the extra to install?
* Do the four operator families register into one shared
  ``OPERATOR_REGISTRY`` without colliding?
* Does a real evolutionary run work -- pool, round processor, graph operators,
  filter steps, scorer, replenishment, truncation, several rounds -- and is it
  reproducible from a single seed?
* Does a ``decorate_scaffold``-only run preserve every survivor's Murcko
  scaffold, which is that operator's contract stated across module boundaries?
* Can the peptide and molecule layers coexist in one process?
"""

import subprocess
import sys
import textwrap
from inspect import signature
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rdkit.Chem import QED

import pepflex
from pepflex import (AMINO_ACID_DF, OPERATOR_REGISTRY, Crossover, Evaluator, Individual,
                     Molecule, Mutator, OperatorRegistry, Peptide, PeptideGenerator,
                     PeptideMutator, PeptidePoolManager, PoolManager, RoundProcessor,
                     add_dummy_score_feature, assemble_peptide, canonical_smiles,
                     graph_crossover, graph_mutate, peptide_crossover)
from pepflex.molecule import filters, graph_ops, scaffold_ops

#: The repository root, put on a subprocess's path so it imports this checkout.
REPO_ROOT = str(Path(__file__).resolve().parent.parent)

#: Drug-like seed structures, all inside the default filter envelope, used as
#: the founding population of the end-to-end runs.
SEED_SMILES = [
    "c1ccc(cc1)C(=O)NCC",
    "c1ccc(cc1)S(=O)(=O)N",
    "COc1ccc(cc1)C(=O)NC",
    "c1ccncc1C(=O)NCC",
    "CC(C)Cc1ccc(cc1)C(=O)O",
    "c1ccc2c(c1)cccn2",
    "CCOc1ccc(cc1)C(=O)N",
    "Clc1ccc(cc1)C(=O)NC",
]


def run_in_subprocess(*parts: str) -> str:
    """
    Runs one or more snippets in a fresh interpreter against this checkout.

    Used for the tests that have to change import machinery, which cannot be
    undone reliably inside the test process.

    Each part is dedented *separately* and only then joined: dedenting the
    concatenation instead would take the common indent of both, silently
    re-indenting the second snippet into the first one's last block, where it
    parses fine and never runs.

    Args:
        *parts (str): The Python source fragments to run, in order.

    Returns:
        str: The captured standard output, stripped.
    """
    body = "\n".join(textwrap.dedent(part) for part in parts)
    source = f"import sys\nsys.path.insert(0, {REPO_ROOT!r})\n" + body
    result = subprocess.run([sys.executable, "-c", source], capture_output=True, text=True)
    assert result.returncode == 0, (
        f"subprocess failed ({result.returncode}):\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )
    return result.stdout.strip()


# ---------------------------------------------------------------------------
# A deterministic oracle and ranker, shared by the end-to-end runs
# ---------------------------------------------------------------------------

def molecular_weight_scorer(df: pd.DataFrame) -> pd.DataFrame:
    """
    Evaluator step: scores each row by closeness of its mass to 250 Da.

    A deliberately boring, deterministic oracle: it is a pure function of the
    SMILES, so the only randomness in the run comes from the operators, which
    is what makes the reproducibility assertion meaningful.

    Args:
        df (pd.DataFrame): The frame coming out of the filter steps.

    Returns:
        pd.DataFrame: The frame with a 'score' column, higher being better.
    """
    if df is None or df.empty:
        return df
    df = df.copy()
    df["score"] = df["smiles"].apply(
        lambda s: -abs(filters.compute_properties(s).get("molecular_weight", 0.0) - 250.0)
    )
    return df


def rank_molecules(df: pd.DataFrame):
    """
    Ranker: sorts by score and rebuilds ``Molecule`` objects.

    Ties are broken on the SMILES string so the ordering is total, and
    therefore identical between two seeded runs.

    Args:
        df (pd.DataFrame): The final frame of the pipeline.

    Returns:
        Tuple[List[Molecule], Optional[List[float]]]: Ranked molecules and
            their scores, or an empty result for an empty frame.
    """
    if df is None or df.empty:
        return [], None
    ordered = df.sort_values(by=["score", "smiles"], ascending=[False, True])
    molecules = [Molecule.from_dict(row.to_dict()) for _, row in ordered.iterrows()]
    return molecules, ordered["score"].tolist()


def build_molecule_pool(smiles_list=None) -> PoolManager:
    """
    Builds a pool of ``Molecule`` objects.

    Args:
        smiles_list (Optional[Sequence[str]]): Structures to seed with.
            Defaults to :data:`SEED_SMILES`.

    Returns:
        PoolManager: A pool bound to ``Molecule``.
    """
    pool = PoolManager(individual_cls=Molecule)
    for smiles in (smiles_list if smiles_list is not None else SEED_SMILES):
        pool.add_individual(Molecule(smiles))
    return pool


def round_error_stages(logs: pd.DataFrame):
    """
    Extracts the error stages from a round's log frame.

    ``RoundProcessor.run_round`` catches an exception raised by a step, logs it
    as an ``..._Error`` stage and carries on, so a run can look green while
    every step silently failed. Every end-to-end test here asserts this list is
    empty, which is what makes the run a real test rather than a smoke test.

    Args:
        logs (pd.DataFrame): The log frame returned by ``run_round``.

    Returns:
        List[str]: The stage names that recorded an error.
    """
    return [stage for stage in logs["stage"].tolist() if "Error" in stage]


# ---------------------------------------------------------------------------
# The advertised public API
# ---------------------------------------------------------------------------

class TestPublicAPI:
    """Every documented top-level name exists and is what it claims to be."""

    def test_core_names_are_the_core_objects(self):
        """The core layer re-exports resolve to the classes in pepflex.core."""
        from pepflex.core import evaluator, individual, operators, pool, round as round_mod

        assert Individual is individual.Individual
        assert PoolManager is pool.PoolManager
        assert Evaluator is evaluator.Evaluator
        assert RoundProcessor is round_mod.RoundProcessor
        assert Mutator is operators.Mutator
        assert Crossover is operators.Crossover
        assert OperatorRegistry is operators.OperatorRegistry
        assert OPERATOR_REGISTRY is operators.OPERATOR_REGISTRY
        assert isinstance(OPERATOR_REGISTRY, OperatorRegistry)

    def test_core_abstract_classes_are_abstract(self):
        """Individual, Mutator and Crossover are contracts, not instantiable."""
        for cls in (Individual, Mutator, Crossover):
            with pytest.raises(TypeError):
                cls()

    def test_peptide_names_are_the_peptide_objects(self):
        """The peptide layer re-exports resolve to pepflex.peptide."""
        import pepflex.peptide as peptide_pkg

        assert Peptide is peptide_pkg.Peptide
        assert PeptideMutator is peptide_pkg.PeptideMutator
        assert PeptideGenerator is peptide_pkg.PeptideGenerator
        assert PeptidePoolManager is peptide_pkg.PeptidePoolManager
        assert AMINO_ACID_DF is peptide_pkg.AMINO_ACID_DF
        assert assemble_peptide is peptide_pkg.assemble_peptide
        assert peptide_crossover is peptide_pkg.peptide_crossover
        assert issubclass(Peptide, Individual)
        assert issubclass(PeptidePoolManager, PoolManager)
        assert PeptidePoolManager.DEFAULT_INDIVIDUAL_CLS is Peptide
        assert isinstance(AMINO_ACID_DF, pd.DataFrame) and not AMINO_ACID_DF.empty

    def test_molecule_names_are_the_molecule_objects(self):
        """The molecule layer re-exports resolve to pepflex.molecule."""
        import pepflex.molecule as molecule_pkg

        assert Molecule is molecule_pkg.Molecule
        assert canonical_smiles is molecule_pkg.canonical_smiles
        assert graph_mutate is graph_ops.graph_mutate
        assert graph_crossover is graph_ops.graph_crossover
        assert issubclass(Molecule, Individual)
        assert callable(graph_mutate) and callable(graph_crossover)

    def test_molecule_subpackage_is_reachable(self):
        """pepflex.molecule is a real subpackage, not a namespace package."""
        import pepflex.molecule as molecule_pkg

        assert pepflex.molecule is molecule_pkg
        # A namespace package has __file__ None; a real one points at its
        # __init__.py. This is the regression guard for the missing __init__.
        assert molecule_pkg.__file__ is not None
        assert molecule_pkg.__file__.endswith("__init__.py")
        assert molecule_pkg.__doc__

    def test_molecule_package_exports_the_whole_surface(self):
        """Every name in pepflex.molecule.__all__ is actually present."""
        import pepflex.molecule as molecule_pkg

        missing = [name for name in molecule_pkg.__all__
                   if not hasattr(molecule_pkg, name)]
        assert missing == []

    @pytest.mark.parametrize("name", [
        "Molecule", "canonical_smiles",
        "graph_mutate", "graph_crossover", "crossover_nonring", "crossover_ring",
        "atom_insertion", "atom_deletion", "atom_substitution", "bond_order_change",
        "ring_bond_change", "append_fragment", "delete_fragment",
        "GraphMutator", "GraphCrossover",
        "heterocycle_swap", "ring_open", "ring_close", "peptidomimetic_swap",
        "ring_system_swap_2d", "decorate_scaffold",
        "HeterocycleSwap", "RingOpen", "RingClose", "PeptidomimeticSwap",
        "RingSystemSwap2D", "DecorateScaffold",
        "FilterPipeline", "PropertyProfile", "default_filter_pipeline",
        "default_filter_steps", "validity_step", "heavy_atom_step", "property_step",
        "sa_score_step", "structural_alert_step", "uniqueness_step",
        "is_valid", "is_single_fragment", "in_heavy_atom_range",
        "passes_property_profile", "passes_sa_score", "passes_structural_alerts",
        "selfies_point_mutation", "selfies_interpolate",
        "SelfiesPointMutator", "SelfiesInterpolationCrossover",
        "crem_mutate", "crem_grow", "crem_link", "crem_make_cycle",
        "CremMutator", "CremGrowMutator", "CremMakeCycleMutator",
    ])
    def test_required_molecule_export_is_present(self, name):
        """Each name the integration brief requires is exported and usable."""
        import pepflex.molecule as molecule_pkg

        obj = getattr(molecule_pkg, name)
        assert obj is not None
        assert name in molecule_pkg.__all__
        assert callable(obj), f"{name} should be callable (function or class)"

    def test_operator_classes_implement_the_core_contracts(self):
        """Operator wrappers subclass the core Mutator/Crossover ABCs."""
        import pepflex.molecule as molecule_pkg

        mutators = ("GraphMutator", "HeterocycleSwap", "RingOpen", "RingClose",
                    "PeptidomimeticSwap", "RingSystemSwap2D", "DecorateScaffold",
                    "SelfiesPointMutator", "CremMutator", "CremGrowMutator",
                    "CremMakeCycleMutator")
        crossovers = ("GraphCrossover", "SelfiesInterpolationCrossover")
        for name in mutators:
            assert issubclass(getattr(molecule_pkg, name), Mutator), name
        for name in crossovers:
            assert issubclass(getattr(molecule_pkg, name), Crossover), name

    def test_top_level_all_is_accurate(self):
        """Every name in pepflex.__all__ resolves, and the layers are present."""
        missing = [name for name in pepflex.__all__ if not hasattr(pepflex, name)]
        assert missing == []
        for name in ("Individual", "PoolManager", "Evaluator", "RoundProcessor",
                     "Mutator", "Crossover", "OperatorRegistry", "OPERATOR_REGISTRY",
                     "Peptide", "PeptideMutator", "PeptideGenerator",
                     "PeptidePoolManager", "AMINO_ACID_DF", "assemble_peptide",
                     "peptide_crossover", "Molecule", "canonical_smiles",
                     "graph_mutate", "graph_crossover"):
            assert name in pepflex.__all__, f"{name} missing from pepflex.__all__"

    def test_legacy_shim_still_re_exports_and_warns(self):
        """pepflex_lib keeps working and keeps emitting its DeprecationWarning."""
        output = run_in_subprocess(
            """
            import warnings
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                import pepflex_lib
            categories = [w.category.__name__ for w in caught]
            import pepflex
            print("deprecation:", "DeprecationWarning" in categories)
            print("same_peptide:", pepflex_lib.Peptide is pepflex.Peptide)
            print("same_registry:", pepflex_lib.OPERATOR_REGISTRY is pepflex.OPERATOR_REGISTRY)
            print("has_legacy_helpers:", all(hasattr(pepflex_lib, n) for n in
                  ("PeptideMutator", "peptide_crossover", "assemble_peptide",
                   "add_dummy_score_feature", "PoolRoundProcessor", "_canonicalize_smiles")))
            """
        )
        assert "deprecation: True" in output
        assert "same_peptide: True" in output
        assert "same_registry: True" in output
        assert "has_legacy_helpers: True" in output


# ---------------------------------------------------------------------------
# Optional dependencies: selfies and crem
# ---------------------------------------------------------------------------

#: Source of the import hook that makes ``selfies`` and ``crem`` unavailable.
BLOCK_OPTIONAL_IMPORTS = """
    import builtins
    BLOCKED = {"selfies", "crem"}
    _real_import = builtins.__import__

    def _guarded(name, *args, **kwargs):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"blocked for this test: {name}")
        return _real_import(name, *args, **kwargs)

    builtins.__import__ = _guarded
    for _module in list(sys.modules):
        if _module.split(".")[0] in BLOCKED:
            del sys.modules[_module]
"""


class TestOptionalDependencies:
    """
    The molecule layer must import without ``selfies`` or ``crem``.

    These run in a subprocess with an import hook that makes both packages
    unavailable, because both really are installed in this environment and the
    whole point is to check the *absence* path that a clean install takes.
    """

    def test_molecule_package_imports_without_either_extra(self):
        """import pepflex.molecule succeeds with both extras unavailable."""
        output = run_in_subprocess(
            BLOCK_OPTIONAL_IMPORTS, """
            import pepflex
            import pepflex.molecule as m
            print("package:", bool(m.Molecule and m.graph_mutate))
            print("selfies_available:", m.selfies_available())
            print("crem_available:", m.crem_available())
            print("operators_importable:", all(callable(o) for o in (
                m.selfies_point_mutation, m.selfies_interpolate,
                m.crem_mutate, m.crem_grow, m.crem_link, m.crem_make_cycle)))
            print("classes_importable:", all(isinstance(c, type) for c in (
                m.SelfiesPointMutator, m.SelfiesInterpolationCrossover,
                m.CremMutator, m.CremGrowMutator, m.CremMakeCycleMutator,
                m.CremLinkCrossover)))
            print("registry:", len(pepflex.OPERATOR_REGISTRY))
            """
        )
        assert "package: True" in output
        assert "selfies_available: False" in output
        assert "crem_available: False" in output
        assert "operators_importable: True" in output
        assert "classes_importable: True" in output
        assert "registry: 29" in output

    def test_graph_and_scaffold_still_work_without_either_extra(self):
        """The dependency-free families are unaffected by the extras' absence."""
        output = run_in_subprocess(
            BLOCK_OPTIONAL_IMPORTS, """
            import numpy as np
            from pepflex.molecule import decorate_scaffold, graph_mutate
            rng = np.random.default_rng(11)
            produced = 0
            for _ in range(40):
                produced += len(graph_mutate("c1ccc(cc1)C(=O)NCC", rng))
                produced += len(decorate_scaffold("c1ccc(cc1)C(=O)NCC", rng))
            print("produced:", produced > 0)
            """
        )
        assert "produced: True" in output

    def test_selfies_operators_raise_only_when_called(self):
        """A SELFIES operator is importable but raises on call, naming the extra."""
        output = run_in_subprocess(
            BLOCK_OPTIONAL_IMPORTS, """
            import numpy as np
            from pepflex.molecule import (Molecule, SelfiesPointMutator,
                                          selfies_interpolate, selfies_point_mutation)
            rng = np.random.default_rng(3)
            for label, call in (
                ("function", lambda: selfies_point_mutation("c1ccccc1C(=O)N", rng)),
                ("interpolate", lambda: selfies_interpolate("c1ccccc1", "c1ccncc1", rng)),
                ("operator", lambda: SelfiesPointMutator()(Molecule("c1ccccc1C(=O)N"), rng)),
            ):
                try:
                    call()
                    print(label, "NO-RAISE")
                except ImportError as exc:
                    print(label, "extra:", "pip install pepflex[selfies]" in str(exc),
                          "named:", "selfies" in str(exc))
            """
        )
        for label in ("function", "interpolate", "operator"):
            assert f"{label} extra: True named: True" in output
            assert f"{label} NO-RAISE" not in output

    def test_crem_operators_raise_only_when_called(self):
        """A CReM operator is importable but raises on call, naming the extra."""
        output = run_in_subprocess(
            BLOCK_OPTIONAL_IMPORTS, """
            import numpy as np
            from pepflex.molecule import (Molecule, CremMutator, crem_grow, crem_link,
                                          crem_make_cycle, crem_mutate)
            rng = np.random.default_rng(3)
            parent = "c1ccccc1C(=O)N"
            db = "/nonexistent/fragments.db"
            for label, call in (
                ("mutate", lambda: crem_mutate(parent, db, rng=rng)),
                ("grow", lambda: crem_grow(parent, db, rng=rng)),
                ("link", lambda: crem_link(parent, parent, db, rng=rng)),
                ("make_cycle", lambda: crem_make_cycle(parent, db, rng=rng)),
                ("operator", lambda: CremMutator()(Molecule(parent), rng, db_name=db)),
            ):
                try:
                    call()
                    print(label, "NO-RAISE")
                except ImportError as exc:
                    print(label, "extra:", "pip install pepflex[crem]" in str(exc),
                          "named:", "crem" in str(exc))
            """
        )
        for label in ("mutate", "grow", "link", "make_cycle", "operator"):
            assert f"{label} extra: True named: True" in output
            assert f"{label} NO-RAISE" not in output

    def test_install_hints_name_their_extra(self):
        """The hint constants point at the pyproject extras, not at bare pip."""
        from pepflex.molecule import CREM_INSTALL_HINT, SELFIES_INSTALL_HINT

        assert "pip install pepflex[selfies]" in SELFIES_INSTALL_HINT
        assert "pip install pepflex[crem]" in CREM_INSTALL_HINT

    def test_crem_requires_an_explicit_database(self):
        """CReM operators refuse to invent a fragment database path."""
        rng = np.random.default_rng(0)
        with pytest.raises(ValueError, match="db_name"):
            pepflex.molecule.CremMutator()(Molecule("c1ccccc1C(=O)N"), rng)


# ---------------------------------------------------------------------------
# One registry, four independently written families
# ---------------------------------------------------------------------------

#: Expected keys per family. Written out rather than derived from the modules,
#: so that a family that silently stops registering fails this test.
EXPECTED_REGISTRY_KEYS = {
    "graph": {
        "graph_mutate", "graph_crossover", "crossover_nonring", "crossover_ring",
        "atom_insertion", "atom_deletion", "atom_substitution", "bond_order_change",
        "ring_bond_change", "append_fragment", "delete_fragment",
    },
    "scaffold": {
        "heterocycle_swap", "ring_open", "ring_close", "peptidomimetic_swap",
        "ring_system_swap_2d", "decorate_scaffold",
    },
    "selfies": {"selfies_point_mutation", "selfies_interpolate"},
    # crem_link joined the other three: it is a Crossover rather than a
    # Mutator -- two parents joined through a linker fragment -- and that is
    # why it had been left out, but the Crossover contract fits it exactly.
    "crem": {"crem_mutate", "crem_grow", "crem_make_cycle", "crem_link"},
    # The 3D layer. topology_hop is the genuine fourth-degree operator; it is a
    # family of its own because it lives in shape_ops and needs the conformer
    # layer, unlike the purely 2D ring_system_swap_2d surrogate in scaffold_ops.
    "shape": {"topology_hop"},
    # The synthesis-aware family: a named forward reaction plus a building block,
    # so the step is makeable by construction rather than filtered afterwards.
    "reaction": {"reaction_decorate", "route_mutate"},
}

# The peptide layer registers into the same process-wide registry. It is kept
# separate from the four molecule families above because
# ``MOLECULE_OPERATOR_NAMES`` is the molecule package's own declaration and must
# not grow a peptide key, while ``OPERATOR_REGISTRY`` holds both layers.
EXPECTED_PEPTIDE_REGISTRY_KEYS = {
    "peptide": {
        "peptide_cyclize", "peptide_open_macrocycle",
        "peptide_introduce_cysteine_pair",
    },
}

ALL_EXPECTED_REGISTRY_KEYS = {**EXPECTED_REGISTRY_KEYS,
                              **EXPECTED_PEPTIDE_REGISTRY_KEYS}


class TestOperatorRegistry:
    """
    The four families register into one process-wide registry.

    They were written separately and each registers at import time, so the risk
    being tested is a key collision: two families claiming one name, with one
    of them silently shadowed.
    """

    def test_every_expected_key_is_registered(self):
        """All four families' keys are present in OPERATOR_REGISTRY."""
        import pepflex.molecule  # noqa: F401 - the import is what registers

        import pepflex.peptide  # noqa: F401 - registers the peptide operators

        registered = set(OPERATOR_REGISTRY.names())
        for family, keys in ALL_EXPECTED_REGISTRY_KEYS.items():
            assert keys <= registered, f"{family} is missing {sorted(keys - registered)}"

    def test_the_families_do_not_collide(self):
        """No two families claim the same registry key."""
        seen = {}
        collisions = []
        for family, keys in ALL_EXPECTED_REGISTRY_KEYS.items():
            for key in keys:
                if key in seen:
                    collisions.append((key, seen[key], family))
                seen[key] = family
        assert collisions == [], f"colliding registry keys: {collisions}"

    def test_registry_holds_exactly_the_molecule_operators(self):
        """The registry content matches what the package declares it publishes."""
        import pepflex.molecule as molecule_pkg

        import pepflex.peptide  # noqa: F401 - registers the peptide operators

        molecule_keys = set().union(*EXPECTED_REGISTRY_KEYS.values())
        all_keys = set().union(*ALL_EXPECTED_REGISTRY_KEYS.values())
        assert set(molecule_pkg.MOLECULE_OPERATOR_NAMES) == molecule_keys
        # 26 and 29, not 25 and 28: crem_link is now registered (item 6).
        assert len(molecule_keys) == 26
        assert set(OPERATOR_REGISTRY.names()) == all_keys
        assert len(OPERATOR_REGISTRY) == len(all_keys) == 29

    @pytest.mark.parametrize(
        "key", sorted(set().union(*EXPECTED_REGISTRY_KEYS.values()))
    )
    def test_every_key_resolves_to_a_callable_operator(self, key):
        """Each registered key resolves to a callable with a matching name."""
        import pepflex.molecule  # noqa: F401

        operator = OPERATOR_REGISTRY.resolve(key)
        assert callable(operator)
        assert OPERATOR_REGISTRY.get(key) is operator
        assert getattr(operator, "name", key) == key

    def test_repeated_import_does_not_duplicate_or_raise(self):
        """
        Re-importing the operator modules is not a double-registration error.

        Run in a subprocess: ``importlib.reload`` rebinds every function in the
        reloaded modules, so doing it in the test process would break the
        identity assertions the rest of this suite makes against
        ``pepflex.molecule``'s re-exports.
        """
        output = run_in_subprocess(
            """
            import importlib
            import pepflex.molecule
            from pepflex.core.operators import OPERATOR_REGISTRY
            before = set(OPERATOR_REGISTRY.names())
            for name in ("pepflex.molecule.graph_ops", "pepflex.molecule.scaffold_ops",
                         "pepflex.molecule.selfies_ops", "pepflex.molecule.crem_ops",
                         "pepflex.molecule.shape_ops", "pepflex.molecule.reaction_ops"):
                importlib.reload(sys.modules[name])
            after = set(OPERATOR_REGISTRY.names())
            print("unchanged:", before == after)
            print("count:", len(after))
            """
        )
        assert "unchanged: True" in output
        # 29, not 26: importing pepflex.molecule pulls in the package root, which
        # also imports the peptide layer and its three macrocycle operators. The
        # load-bearing assertion here is "unchanged" - reloading a family must
        # neither duplicate nor drop a key.
        assert "count: 29" in output

    def test_import_order_does_not_change_the_registry(self):
        """Importing the families in reverse order yields the same registry."""
        output = run_in_subprocess(
            """
            import pepflex.molecule.crem_ops
            import pepflex.molecule.selfies_ops
            import pepflex.molecule.scaffold_ops
            import pepflex.molecule.graph_ops
            from pepflex.core.operators import OPERATOR_REGISTRY
            print("keys:", ",".join(OPERATOR_REGISTRY.names()))
            """
        )
        keys = output.split("keys:", 1)[1].strip().split(",")
        assert sorted(keys) == sorted(OPERATOR_REGISTRY.names())

    def test_heavy_atom_bounds_agree_across_modules(self):
        """graph_ops, scaffold_ops and filters declare the same size window."""
        import pepflex.molecule as molecule_pkg

        for module in (graph_ops, scaffold_ops, filters):
            assert module.DEFAULT_MIN_HEAVY_ATOMS == molecule_pkg.DEFAULT_MIN_HEAVY_ATOMS
            assert module.DEFAULT_MAX_HEAVY_ATOMS == molecule_pkg.DEFAULT_MAX_HEAVY_ATOMS

    def test_colliding_helper_resolves_to_the_scaffold_version(self):
        """
        ``scaffold_atom_indices`` exists in two modules with two signatures.

        The package re-exports the ``scaffold_ops`` one (``mol -> Set[int]``);
        the CReM variant, which returns the tuple CReM wants for
        ``protected_ids``, stays reachable on its own module.
        """
        import pepflex.molecule as molecule_pkg
        from pepflex.molecule import crem_ops

        assert molecule_pkg.scaffold_atom_indices is scaffold_ops.scaffold_atom_indices
        assert crem_ops.scaffold_atom_indices is not scaffold_ops.scaffold_atom_indices

        molecule = Molecule("c1ccc(cc1)C(=O)NCC")
        assert isinstance(scaffold_ops.scaffold_atom_indices(molecule.mol), set)
        assert isinstance(crem_ops.scaffold_atom_indices(molecule), tuple)


# ---------------------------------------------------------------------------
# Task 4a: the parquet default must fail actionably
# ---------------------------------------------------------------------------

class TestParquetDefault:
    """
    ``save_pool`` still defaults to parquet, but says what to do about it.

    The default is kept on purpose: changing it would silently change the
    on-disk format for every existing user. What changes is the error.
    """

    def test_missing_engine_message_is_actionable(self, monkeypatch, tmp_path):
        """The wrapped ImportError names the extra and the no-extra formats."""
        pool = build_molecule_pool(SEED_SMILES[:2])

        def no_engine(*args, **kwargs):
            raise ImportError(
                "Unable to find a usable engine; tried using: 'pyarrow', 'fastparquet'.")

        monkeypatch.setattr(pd.DataFrame, "to_parquet", no_engine, raising=True)
        with pytest.raises(ImportError) as excinfo:
            pool.save_pool(str(tmp_path / "pool.parquet"))

        message = str(excinfo.value)
        assert "pip install pepflex[parquet]" in message
        assert "pyarrow" in message
        assert "file_format='csv'" in message
        assert "file_format='json'" in message
        assert "Unable to find a usable engine" in message

    def test_csv_and_json_need_no_engine(self, monkeypatch, tmp_path):
        """With no parquet engine at all, csv and json still round-trip."""
        pool = build_molecule_pool(SEED_SMILES[:3])

        def no_engine(*args, **kwargs):
            raise ImportError("Unable to find a usable engine")

        monkeypatch.setattr(pd.DataFrame, "to_parquet", no_engine, raising=True)
        for fmt, suffix in (("csv", ".csv"), ("json", ".json")):
            path = tmp_path / f"pool{suffix}"
            pool.save_pool(str(path), file_format=fmt)
            reloaded = PoolManager(individual_cls=Molecule)
            reloaded.load_pool(str(path), file_format=fmt)
            assert reloaded.get_pool_size() == pool.get_pool_size()
            assert ({m.smiles for m in reloaded.get_all_individuals()}
                    == {m.smiles for m in pool.get_all_individuals()})

    def test_clean_install_gets_the_actionable_error(self, tmp_path):
        """
        With no parquet engine importable at all, the real default path raises
        the actionable error rather than pandas' bare one.
        """
        output = run_in_subprocess(
            """
            import builtins
            BLOCKED = {"pyarrow", "fastparquet"}
            _real_import = builtins.__import__

            def _guarded(name, *args, **kwargs):
                if name.split(".")[0] in BLOCKED:
                    raise ImportError(f"blocked for this test: {name}")
                return _real_import(name, *args, **kwargs)

            builtins.__import__ = _guarded
            for _module in list(sys.modules):
                if _module.split(".")[0] in BLOCKED:
                    del sys.modules[_module]

            import tempfile, os
            from pepflex import Molecule, PoolManager
            pool = PoolManager(individual_cls=Molecule)
            pool.add_individual(Molecule("c1ccc(cc1)C(=O)NCC"))
            target = os.path.join(tempfile.mkdtemp(), "pool.parquet")
            try:
                pool.save_pool(target)
                print("NO-RAISE")
            except ImportError as exc:
                print("extra:", "pip install pepflex[parquet]" in str(exc))
                print("alternatives:", "file_format='csv'" in str(exc))
            """
        )
        assert "NO-RAISE" not in output
        assert "extra: True" in output
        assert "alternatives: True" in output

    def test_parquet_round_trips_when_an_engine_is_present(self, tmp_path):
        """The default still works, unchanged, where an engine is installed."""
        pytest.importorskip("pyarrow")
        pool = build_molecule_pool(SEED_SMILES[:3])
        path = tmp_path / "pool.parquet"
        pool.save_pool(str(path))
        reloaded = PoolManager(individual_cls=Molecule)
        reloaded.load_pool(str(path))
        assert ({m.smiles for m in reloaded.get_all_individuals()}
                == {m.smiles for m in pool.get_all_individuals()})

    def test_unsupported_format_still_raises_value_error(self, tmp_path):
        """The new ImportError path did not swallow the old ValueError path."""
        pool = build_molecule_pool(SEED_SMILES[:1])
        with pytest.raises(ValueError, match="Unsupported file format"):
            pool.save_pool(str(tmp_path / "pool.xyz"), file_format="xyz")


# ---------------------------------------------------------------------------
# Task 4b: add_dummy_score_feature and seed reproducibility
# ---------------------------------------------------------------------------

class TestDummyScoreReproducibility:
    """``add_dummy_score_feature`` can now be seeded without breaking callers."""

    @staticmethod
    def _frame():
        """Returns a small frame to score."""
        return pd.DataFrame({"individual_id": ["a", "b", "c", "d"]})

    def test_seeded_calls_agree(self):
        """Two calls with equally seeded generators produce identical scores."""
        first = add_dummy_score_feature(self._frame(), rng=np.random.default_rng(20261226))
        second = add_dummy_score_feature(self._frame(), rng=np.random.default_rng(20261226))
        assert first["dummy_score"].tolist() == second["dummy_score"].tolist()

    def test_different_seeds_differ(self):
        """The seeded path is still random, not constant."""
        first = add_dummy_score_feature(self._frame(), rng=np.random.default_rng(1))
        second = add_dummy_score_feature(self._frame(), rng=np.random.default_rng(2))
        assert first["dummy_score"].tolist() != second["dummy_score"].tolist()

    def test_default_path_still_works(self):
        """Omitting rng keeps the historical global-numpy behaviour."""
        scored = add_dummy_score_feature(self._frame())
        assert "dummy_score" in scored.columns
        assert len(scored["dummy_score"]) == 4
        assert scored["dummy_score"].between(0.0, 1.0).all()

    def test_existing_column_is_not_overwritten(self):
        """A frame that already carries a score keeps it, seeded or not."""
        frame = self._frame()
        frame["dummy_score"] = [0.5, 0.5, 0.5, 0.5]
        scored = add_dummy_score_feature(frame, rng=np.random.default_rng(7))
        assert scored["dummy_score"].tolist() == [0.5, 0.5, 0.5, 0.5]

    def test_seeded_evaluation_is_reproducible_end_to_end(self):
        """A seeded dummy score makes a whole peptide evaluation reproducible."""
        from pepflex import add_length_feature, rank_by_dummy_score_and_reconstruct

        def evaluate(seed):
            rng = np.random.default_rng(seed)
            evaluator = Evaluator(
                evaluation_pipeline=[
                    add_length_feature,
                    lambda df: add_dummy_score_feature(df, rng=rng),
                ],
                ranker_function=rank_by_dummy_score_and_reconstruct,
            )
            generator = PeptideGenerator(rng=np.random.default_rng(seed))
            sequences = generator.generate_random_peptides(6, min_length=4, max_length=6)
            peptides = [Peptide(smiles_sequence=list(s)) for s in sequences]
            ranked, scores = evaluator.evaluate(peptides)
            return [p.one_letter_sequence for p in ranked], scores

        first_order, first_scores = evaluate(99)
        second_order, second_scores = evaluate(99)
        assert first_order == second_order
        assert first_scores == second_scores


# ---------------------------------------------------------------------------
# End-to-end run 1: Graph-GA
# ---------------------------------------------------------------------------

def build_graph_round_processor(seed: int, max_size: int = 12,
                                target_size: int = 8) -> RoundProcessor:
    """
    Builds a round processor configured for a Graph-GA run.

    The step order is mutation, crossover, evaluation, truncation,
    replenishment. Truncation sits immediately after evaluation on purpose:
    ``_execute_truncation_step`` only keeps the *best* individuals while the
    score list still lines up with the population, and replenishment would make
    the population longer than the scores, degrading truncation to a random
    cull.

    Args:
        seed (int): The single seed the whole run derives from.
        max_size (int): Pool ceiling applied at truncation.
        target_size (int): Pool floor applied at replenishment.

    Returns:
        RoundProcessor: The configured processor.
    """
    rng = np.random.default_rng(seed)
    processor = RoundProcessor(rng=rng)

    def generate(count):
        """Generates replacement molecules from the seed structures."""
        return [Molecule(SEED_SMILES[int(rng.integers(len(SEED_SMILES)))])
                for _ in range(count)]

    processor.set_generation_function(generate)

    mutator = graph_ops.GraphMutator(graph_ops.graph_mutate, name="graph_mutate", rng=rng)

    processor.add_pipeline_step(
        "mutation", processor._execute_mutation_step, "graph_mutation",
        mutator=mutator, probability_of_application=0.9)
    processor.add_pipeline_step(
        "crossover", processor._execute_crossover_step, "graph_crossover",
        num_crossovers=6, crossover_probability_per_pair=0.9,
        crossover_function=graph_crossover)
    processor.add_pipeline_step(
        "evaluation", processor._execute_evaluation_step, "filters_and_score",
        evaluator_instance=Evaluator(
            # unique=False: uniqueness_step keeps its seen-InChIKey set for the
            # life of the step object, so an Evaluator reused across rounds
            # would reject its own survivors. See
            # TestFilterStepStatefulness.test_uniqueness_step_is_stateful.
            evaluation_pipeline=(filters.default_filter_steps(unique=False)
                                 + [molecular_weight_scorer]),
            ranker_function=rank_molecules))
    processor.add_pipeline_step(
        "truncation", processor._execute_truncation_step, "truncate",
        max_size=max_size)
    processor.add_pipeline_step(
        "replenishment", processor._execute_replenishment_step, "replenish",
        target_size=target_size)
    return processor


def run_graph_evolution(seed: int, rounds: int = 4):
    """
    Runs a complete Graph-GA evolution from a single seed.

    Args:
        seed (int): The only source of randomness in the run.
        rounds (int): How many rounds to run.

    Returns:
        Tuple[PoolManager, List[str]]: The final pool and the error stages
            recorded across every round, which should be empty.
    """
    pool = build_molecule_pool()
    processor = build_graph_round_processor(seed)
    errors = []
    for index in range(rounds):
        pool, logs = processor.run_round(pool, f"graph_round_{index}")
        errors.extend(round_error_stages(logs))
        assert pool.get_pool_size() > 0, f"pool collapsed in round {index}"
    return pool, errors


class TestEndToEndGraphRun:
    """A real multi-round evolutionary run over a pool of molecules."""

    @staticmethod
    @pytest.fixture(scope="class")
    def run():
        """Runs the evolution once and shares the result across this class."""
        return run_graph_evolution(seed=20261226, rounds=4)

    def test_no_step_errored(self, run):
        """Not one pipeline step was caught and logged as an error."""
        _, errors = run
        assert errors == []

    def test_pool_is_non_empty_and_bounded(self, run):
        """The pool survived every round and respects the configured ceiling."""
        pool, _ = run
        assert 0 < pool.get_pool_size() <= 12

    def test_every_survivor_is_a_valid_single_fragment_molecule(self, run):
        """Each member parses, is one fragment, and is a real Molecule."""
        pool, _ = run
        for member in pool.get_all_individuals():
            assert isinstance(member, Molecule)
            assert member.is_valid, f"invalid survivor: {member.smiles!r}"
            assert filters.is_valid(member)
            assert filters.is_single_fragment(member), f"salt/mixture: {member.smiles!r}"
            assert "." not in member.smiles
            assert member.inchikey

    def test_every_survivor_is_inside_the_configured_bounds(self, run):
        """Each member sits inside the heavy-atom window and property profile."""
        pool, _ = run
        for member in pool.get_all_individuals():
            assert filters.in_heavy_atom_range(
                member, filters.DEFAULT_MIN_HEAVY_ATOMS, filters.DEFAULT_MAX_HEAVY_ATOMS), (
                f"{member.smiles!r} has {member.num_heavy_atoms} heavy atoms")
            assert filters.passes_property_profile(member, filters.DEFAULT_PROFILE), (
                f"{member.smiles!r} violates "
                f"{filters.DEFAULT_PROFILE.violations(filters.compute_properties(member))}")

    def test_the_population_actually_changed(self, run):
        """Evolution happened: the survivors are not just the seed set back."""
        pool, _ = run
        final = {member.smiles for member in pool.get_all_individuals()}
        seeds = {canonical_smiles(s) for s in SEED_SMILES}
        assert final - seeds, "no new structure was produced in the whole run"

    def test_lineage_is_recorded(self, run):
        """Survivors carry the history the operators wrote into them."""
        pool, _ = run
        assert any(member.history for member in pool.get_all_individuals())

    def test_run_is_reproducible_from_one_seed(self):
        """Two runs from the same seed end on exactly the same population."""
        first, first_errors = run_graph_evolution(seed=4242, rounds=3)
        second, second_errors = run_graph_evolution(seed=4242, rounds=3)
        assert first_errors == second_errors == []
        assert (sorted(m.smiles for m in first.get_all_individuals())
                == sorted(m.smiles for m in second.get_all_individuals()))

    def test_different_seeds_explore_differently(self):
        """The run is seeded, not deterministic: another seed goes elsewhere."""
        first, _ = run_graph_evolution(seed=1, rounds=3)
        second, _ = run_graph_evolution(seed=2, rounds=3)
        assert (sorted(m.smiles for m in first.get_all_individuals())
                != sorted(m.smiles for m in second.get_all_individuals()))

    def test_pool_round_trips_through_a_dataframe(self, run):
        """The evolved pool serializes and rebuilds as Molecule objects."""
        pool, _ = run
        frame = pool.to_dataframe()
        assert {"smiles", "scaffold", "inchikey", "num_heavy_atoms"} <= set(frame.columns)
        rebuilt = PoolManager(individual_cls=Molecule)
        rebuilt.from_dataframe(frame)
        assert rebuilt.get_pool_size() == pool.get_pool_size()
        assert all(isinstance(m, Molecule) for m in rebuilt.get_all_individuals())
        assert ({m.smiles for m in rebuilt.get_all_individuals()}
                == {m.smiles for m in pool.get_all_individuals()})


class TestFilterStepStatefulness:
    """
    ``uniqueness_step`` remembers every InChIKey it has ever been shown.

    This is intended -- it is how a GA avoids re-scoring duplicates -- but it
    makes the step stateful across calls, so an ``Evaluator`` built once and
    reused for every round progressively rejects its own survivors. Pinned here
    so the behaviour is a documented decision rather than a surprise.
    """

    def test_uniqueness_step_is_stateful_across_calls(self):
        """The same frame passed twice comes back empty the second time."""
        step = filters.uniqueness_step()
        frame = pd.DataFrame({"smiles": [canonical_smiles(s) for s in SEED_SMILES[:3]]})
        assert len(step(frame.copy())) == 3
        assert len(step(frame.copy())) == 0

    def test_a_fresh_step_has_no_memory(self):
        """Rebuilding the steps per round is the way round the statefulness."""
        frame = pd.DataFrame({"smiles": [canonical_smiles(s) for s in SEED_SMILES[:3]]})
        assert len(filters.uniqueness_step()(frame.copy())) == 3
        assert len(filters.uniqueness_step()(frame.copy())) == 3


# ---------------------------------------------------------------------------
# End-to-end run 2: scaffold decoration preserves the scaffold
# ---------------------------------------------------------------------------

#: Seeds for the scaffold run: each has a well-defined Murcko scaffold.
SCAFFOLD_SEEDS = [
    "c1ccc(cc1)C(=O)NCC",
    "COc1ccc(cc1)C(=O)NC",
    "c1ccncc1C(=O)NCC",
    "Clc1ccc(cc1)C(=O)NC",
]


class TestEndToEndScaffoldRun:
    """
    A ``decorate_scaffold``-only run must not move any scaffold.

    That is the operator's contract, and this is the cross-module version of
    it: not "the function returns scaffold-preserving SMILES", but "after
    several rounds through the round processor, the evaluator, truncation and
    the pool manager, every survivor still sits on a starting scaffold".
    """

    @staticmethod
    @pytest.fixture(scope="class")
    def run():
        """Runs a decoration-only evolution and returns pool, scaffolds, errors."""
        rng = np.random.default_rng(20261226)
        pool = build_molecule_pool(SCAFFOLD_SEEDS)
        starting_scaffolds = {m.scaffold for m in pool.get_all_individuals()}

        processor = RoundProcessor(rng=rng)
        mutator = scaffold_ops.DecorateScaffold(rng=rng)
        processor.add_pipeline_step(
            "mutation", processor._execute_mutation_step, "decorate",
            mutator=mutator, probability_of_application=1.0)
        processor.add_pipeline_step(
            "evaluation", processor._execute_evaluation_step, "filters_and_score",
            evaluator_instance=Evaluator(
                evaluation_pipeline=(filters.default_filter_steps(unique=False)
                                     + [molecular_weight_scorer]),
                ranker_function=rank_molecules))
        processor.add_pipeline_step(
            "truncation", processor._execute_truncation_step, "truncate", max_size=8)

        errors = []
        for index in range(3):
            pool, logs = processor.run_round(pool, f"scaffold_round_{index}")
            errors.extend(round_error_stages(logs))
            assert pool.get_pool_size() > 0, f"pool collapsed in round {index}"
        return pool, starting_scaffolds, errors

    def test_no_step_errored(self, run):
        """Not one pipeline step was caught and logged as an error."""
        _, _, errors = run
        assert errors == []

    def test_every_survivor_keeps_a_starting_scaffold(self, run):
        """The Murcko scaffold of every survivor is one of the starting cores."""
        pool, starting_scaffolds, _ = run
        assert starting_scaffolds
        for member in pool.get_all_individuals():
            assert member.scaffold in starting_scaffolds, (
                f"{member.smiles!r} hopped to scaffold {member.scaffold!r}, "
                f"not in {sorted(starting_scaffolds)}")

    def test_decoration_actually_decorated(self, run):
        """The run changed the substituents even though the cores held."""
        pool, _, _ = run
        final = {member.smiles for member in pool.get_all_individuals()}
        seeds = {canonical_smiles(s) for s in SCAFFOLD_SEEDS}
        assert final - seeds, "decoration produced nothing new in three rounds"

    def test_survivors_are_valid_and_in_bounds(self, run):
        """Decoration respected the filter envelope too."""
        pool, _, _ = run
        for member in pool.get_all_individuals():
            assert member.is_valid
            assert filters.is_single_fragment(member)
            assert filters.in_heavy_atom_range(
                member, filters.DEFAULT_MIN_HEAVY_ATOMS, filters.DEFAULT_MAX_HEAVY_ATOMS)

    def test_state_level_operator_agrees_with_the_run(self):
        """The bare function keeps the same contract the run relies on."""
        rng = np.random.default_rng(7)
        for seed in SCAFFOLD_SEEDS:
            parent = Molecule(seed)
            for child_smiles in scaffold_ops.decorate_scaffold(parent.get_state(), rng):
                child = Molecule(child_smiles)
                assert child.scaffold == parent.scaffold, (
                    f"{parent.smiles!r} -> {child.smiles!r} changed scaffold "
                    f"{parent.scaffold!r} -> {child.scaffold!r}")


# ---------------------------------------------------------------------------
# The two chemistry layers in one process
# ---------------------------------------------------------------------------

class TestLayerCoexistence:
    """Peptides and small molecules evolve side by side without interfering."""

    def test_two_pools_stay_separate(self):
        """Separate pools of each kind hold only their own individuals."""
        peptide_pool = PeptidePoolManager()
        generator = PeptideGenerator(rng=np.random.default_rng(5))
        for sequence in generator.generate_random_peptides(4, min_length=3, max_length=5):
            peptide_pool.add_individual(Peptide(smiles_sequence=list(sequence)))

        molecule_pool = build_molecule_pool()

        assert peptide_pool.get_pool_size() == 4
        assert molecule_pool.get_pool_size() == len(SEED_SMILES)
        assert all(isinstance(p, Peptide) for p in peptide_pool.get_all_individuals())
        assert all(isinstance(m, Molecule) for m in molecule_pool.get_all_individuals())
        assert peptide_pool.individuals.keys().isdisjoint(molecule_pool.individuals.keys())
        assert peptide_pool.individual_cls is Peptide
        assert molecule_pool.individual_cls is Molecule

    def test_both_layers_run_a_round_in_one_process(self):
        """A peptide round and a molecule round in sequence both succeed."""
        molecule_pool, errors = run_graph_evolution(seed=321, rounds=2)
        assert errors == []
        assert molecule_pool.get_pool_size() > 0

        peptide_rng = np.random.default_rng(321)
        peptide_pool = PeptidePoolManager()
        generator = PeptideGenerator(rng=peptide_rng)
        for sequence in generator.generate_random_peptides(8, min_length=5, max_length=8):
            peptide_pool.add_individual(Peptide(smiles_sequence=list(sequence)))

        from pepflex import add_length_feature, rank_by_dummy_score_and_reconstruct

        processor = RoundProcessor(rng=peptide_rng)
        mutator = PeptideMutator(rng=peptide_rng)
        mutator.add_mutation_rule("inter_mutation", 1.0)
        processor.add_pipeline_step(
            "mutation", processor._execute_mutation_step, "peptide_mutation",
            mutator=mutator, probability_of_application=0.8)
        processor.add_pipeline_step(
            "evaluation", processor._execute_evaluation_step, "peptide_eval",
            evaluator_instance=Evaluator(
                evaluation_pipeline=[
                    add_length_feature,
                    lambda df: add_dummy_score_feature(df, rng=peptide_rng),
                ],
                ranker_function=rank_by_dummy_score_and_reconstruct))
        processor.add_pipeline_step(
            "truncation", processor._execute_truncation_step, "truncate", max_size=6)

        peptide_pool, logs = processor.run_round(peptide_pool, "peptide_round")
        assert round_error_stages(logs) == []
        assert 0 < peptide_pool.get_pool_size() <= 6
        assert all(isinstance(p, Peptide) for p in peptide_pool.get_all_individuals())

        # The molecule pool is untouched by the peptide round.
        assert all(isinstance(m, Molecule) for m in molecule_pool.get_all_individuals())

    def test_the_registry_is_not_disturbed_by_peptide_use(self):
        """Using the peptide layer does not add to or shadow the registry."""
        before = set(OPERATOR_REGISTRY.names())
        mutator = PeptideMutator(rng=np.random.default_rng(1))
        mutator.add_mutation_rule("inter_mutation", 1.0)
        peptide = Peptide(smiles_sequence=[AMINO_ACID_DF.loc[code, "SMILES"]
                                           for code in ("Ala", "Gly", "Ser")])
        mutator.apply_mutations(peptide.get_state())
        assert set(OPERATOR_REGISTRY.names()) == before

    def test_both_individual_types_share_the_pool_serialization(self):
        """One serialization path, two chemistries, no cross-contamination."""
        peptide = Peptide(smiles_sequence=[AMINO_ACID_DF.loc[code, "SMILES"]
                                           for code in ("Ala", "Gly")])
        molecule = Molecule(SEED_SMILES[0])

        peptide_frame = PoolManager(individual_cls=Peptide)
        peptide_frame.add_individual(peptide)
        molecule_frame = PoolManager(individual_cls=Molecule)
        molecule_frame.add_individual(molecule)

        peptide_columns = set(peptide_frame.to_dataframe().columns)
        molecule_columns = set(molecule_frame.to_dataframe().columns)
        assert "smiles_sequence" in peptide_columns
        assert "smiles" in molecule_columns
        assert "smiles_sequence" not in molecule_columns
        assert "scaffold" not in peptide_columns

    def test_peptidomimetic_swap_bridges_the_two_layers(self):
        """
        The third-degree operator turns an amide into a small-molecule
        bioisostere, which is the peptide-to-molecule bridge the design note
        claims as the project's unique argument. Asserted loosely: the swap may
        legitimately fail on a given substrate, but when it fires the product
        must be a valid molecule that is no longer the parent.
        """
        rng = np.random.default_rng(20261226)
        parent = Molecule("c1ccc(cc1)C(=O)NCc1ccccc1")
        products = []
        for _ in range(30):
            products.extend(scaffold_ops.peptidomimetic_swap(parent.get_state(), rng))
        for product in products:
            child = Molecule(product)
            assert child.is_valid
            assert child.smiles != parent.smiles


# ---------------------------------------------------------------------------
# One pipeline adapter, four independently written families
# ---------------------------------------------------------------------------

#: Every registered key whose operator is a Mutator, i.e. every operator the
#: round processor's mutation step can be asked to drive.
REGISTERED_MUTATOR_KEYS = sorted(
    key for key in set().union(*EXPECTED_REGISTRY_KEYS.values())
    if isinstance(OPERATOR_REGISTRY.get(key), Mutator)
)


class TestMutationStepAdapter:
    """
    Every ``Mutator``, in every family, is a round-pipeline mutation step.

    ``RoundProcessor._execute_mutation_step`` drives a step by calling
    ``mutator.apply_mutations(state) -> state``. That adapter used to exist only
    on ``graph_ops.GraphMutator``, so a scaffold, SELFIES or CReM operator class
    could not be dropped into a pipeline and had to be smuggled in wrapped in a
    ``GraphMutator``. It now lives once on ``pepflex.core.operators.Mutator``,
    and these tests pin that it is present, uniform and state-in/state-out
    across all four families.
    """

    def test_the_sweep_covers_every_family(self):
        """The parametrization below is not accidentally empty for a family."""
        for family, keys in EXPECTED_REGISTRY_KEYS.items():
            if family == "selfies":
                expected = {"selfies_point_mutation"}
            elif family == "graph":
                expected = keys - {"graph_crossover", "crossover_nonring",
                                   "crossover_ring"}
            elif family == "crem":
                # crem_link is a Crossover, not a Mutator: it takes two parents.
                expected = keys - {"crem_link"}
            else:
                expected = keys
            assert expected <= set(REGISTERED_MUTATOR_KEYS), family

    @pytest.mark.parametrize("key", REGISTERED_MUTATOR_KEYS)
    def test_every_mutator_exposes_the_adapter(self, key):
        """The method exists, takes a bare state, and knows its Individual class."""
        operator = OPERATOR_REGISTRY.get(key)
        assert callable(operator.apply_mutations)
        assert list(signature(operator.apply_mutations).parameters) == ["state"]
        assert operator.individual_cls is Molecule

    @pytest.mark.parametrize("key", REGISTERED_MUTATOR_KEYS)
    def test_every_mutator_is_a_noop_when_it_yields_nothing(self, key, monkeypatch):
        """
        A mutation that produced no child returns the input state itself.

        That is what ``_execute_mutation_step`` relies on: it compares the state
        before and after and only builds a new individual when it changed, so a
        failed mutation must be a no-op rather than an exception or None.
        """
        operator = OPERATOR_REGISTRY.get(key)
        monkeypatch.setattr(type(operator), "__call__",
                            lambda self, individual, rng, **params: [])
        state = Molecule(SEED_SMILES[0]).get_state()
        assert operator.apply_mutations(state) is state

    @pytest.mark.parametrize("key", REGISTERED_MUTATOR_KEYS)
    def test_every_mutator_returns_a_state_not_an_individual(self, key, monkeypatch):
        """The adapter unwraps the first child back down to a bare state."""
        operator = OPERATOR_REGISTRY.get(key)
        target = Molecule("c1ccc(cc1)C(=O)NCCO")
        monkeypatch.setattr(
            type(operator), "__call__",
            lambda self, individual, rng, **params: [target])
        product = operator.apply_mutations(Molecule(SEED_SMILES[0]).get_state())
        assert product == target.get_state()
        assert not isinstance(product, Individual)

    def test_a_scaffold_class_and_a_graph_wrapper_are_interchangeable(self):
        """
        The documented pattern works for either kind of operator object.

        The point of the fix: the same pipeline configuration accepts a
        ``_ScaffoldMutator`` subclass and a ``GraphMutator`` instance, with no
        wrapper needed for the former.
        """
        operators = [
            scaffold_ops.DecorateScaffold(rng=np.random.default_rng(1)),
            graph_ops.GraphMutator(graph_ops.graph_mutate, name="graph_mutate",
                                   rng=np.random.default_rng(1)),
        ]
        for operator in operators:
            processor = RoundProcessor(rng=np.random.default_rng(2))
            processor.add_pipeline_step(
                "mutation", processor._execute_mutation_step, "mutate",
                mutator=operator, probability_of_application=1.0)
            pool, logs = processor.run_round(build_molecule_pool(SEED_SMILES[:4]),
                                             f"round_{operator.name}")
            assert round_error_stages(logs) == []
            assert pool.get_pool_size() == 4
            for member in pool.get_all_individuals():
                assert member.is_valid, f"{operator.name} produced {member.smiles!r}"

    def test_a_duplicate_registry_key_raises_instead_of_resolving_silently(self):
        """
        All four families guard registration the same way.

        ``graph_ops`` used to register with ``overwrite=True`` while the other
        three skipped an existing key, so a future clash would have let graph
        win silently and the others lose silently. Now a genuine clash raises in
        every family, and ``overwrite=True`` stays available for the deliberate
        case.
        """
        registry = OperatorRegistry("clash")
        graph_ops.register_graph_operators(registry)
        with pytest.raises(KeyError) as excinfo:
            registry.register_idempotent("graph_mutate",
                                         scaffold_ops.DecorateScaffold())
        assert "overwrite=True" in str(excinfo.value)
        assert isinstance(registry.get("graph_mutate"), graph_ops.GraphMutator)

    def test_registering_the_same_family_twice_is_not_an_error(self):
        """A reload must stay a no-op, which is why the guard is not plain register."""
        registry = OperatorRegistry("reload")
        first = graph_ops.register_graph_operators(registry)
        second = graph_ops.register_graph_operators(registry)
        assert first == second
        assert len(registry) == len(first)

    def test_overwrite_is_still_available_for_the_deliberate_case(self):
        """``overwrite=True`` replaces entries, for notebooks and tests."""
        registry = OperatorRegistry("overwrite")
        graph_ops.register_graph_operators(registry)
        replacement = scaffold_ops.DecorateScaffold()
        registry.register("graph_mutate", replacement, overwrite=True)
        assert registry.get("graph_mutate") is replacement


# ---------------------------------------------------------------------------
# End-to-end run 4: the elitism regression
# ---------------------------------------------------------------------------

#: Real drug-like starting molecules for the elitism regression: paracetamol,
#: ibuprofen, aspirin, caffeine, biphenyl and methyl acetylsalicylate.
ELITISM_SEED_SMILES = [
    "CC(=O)Nc1ccc(O)cc1",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "O=C(O)c1ccccc1OC(C)=O",
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "c1ccc(-c2ccccc2)cc1",
    "CC(=O)Oc1ccccc1C(=O)OC",
]

#: The seeds the regression is demonstrated over. Several, because "the plain
#: step can lose its best" is a statement about a *tendency* and must not rest
#: on one lucky draw, whereas the elitist guarantee is asserted on every one.
ELITISM_SEEDS = (2026, 7, 11, 42, 123, 999)


def _qed_of(smiles: str) -> float:
    """
    Scores one structure with RDKit's QED, a deterministic oracle.

    Args:
        smiles (str): The structure to score.

    Returns:
        float: Its QED, or 0.0 if it does not parse.
    """
    molecule = Molecule(smiles)
    return QED.qed(molecule.mol) if molecule.mol is not None else 0.0


def _add_qed(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Evaluator step: adds the deterministic QED column.

    Args:
        frame (pd.DataFrame): The population frame.

    Returns:
        pd.DataFrame: The frame with a 'qed' column.
    """
    frame = frame.copy()
    frame["qed"] = [_qed_of(s) for s in frame["smiles"]]
    return frame


def _rank_by_qed(frame: pd.DataFrame, n_to_keep: int = 12):
    """
    Ranker: orders the population by QED, best first.

    Args:
        frame (pd.DataFrame): The scored population frame.
        n_to_keep (int): How many individuals the ranker returns.

    Returns:
        Tuple[List[Molecule], Optional[List[float]]]: The ranked individuals and
            their scores, aligned.
    """
    if frame.empty:
        return [], None
    top = frame.sort_values("qed", ascending=False).head(n_to_keep)
    return ([Molecule.from_dict(row.to_dict()) for _, row in top.iterrows()],
            top["qed"].tolist())


def _best_qed(pool: PoolManager) -> float:
    """
    Returns the best QED in a pool.

    Args:
        pool (PoolManager): The population.

    Returns:
        float: The highest QED present, or 0.0 for an empty pool.
    """
    return max((QED.qed(m.mol) for m in pool.get_all_individuals() if m.mol), default=0.0)


def run_elitism_trajectory(seed: int, elitist: bool, elite_size: int,
                           rounds: int = 5) -> list:
    """
    Runs a molecular optimisation and records the best score of every round.

    Everything but the mutation step and ``elite_size`` is held identical
    between the two configurations: same seed, same oracle, same operators, same
    pool bounds. No property filter sits in the pipeline, so the only thing that
    can make the best score fall is the mutation step throwing its parent away.

    Args:
        seed (int): The single seed the whole run derives from.
        elitist (bool): True to use ``_execute_elitist_mutation_step``, False to
            use the parent-replacing ``_execute_mutation_step``.
        elite_size (int): Forwarded to the truncation step.
        rounds (int): How many rounds to run.

    Returns:
        list: The best QED of the starting pool followed by that of each round.
    """
    rng = np.random.default_rng(seed)
    pool = PoolManager(individual_cls=Molecule)
    for smiles in ELITISM_SEED_SMILES:
        pool.add_individual(Molecule(smiles))

    processor = RoundProcessor(rng=rng)
    processor.set_generation_function(
        lambda count: [Molecule(ELITISM_SEED_SMILES[int(rng.integers(len(ELITISM_SEED_SMILES)))])
                       for _ in range(count)])

    mutation_step = (processor._execute_elitist_mutation_step if elitist
                     else processor._execute_mutation_step)
    processor.add_pipeline_step(
        "mutation", mutation_step, "mutate",
        mutator=graph_ops.GraphMutator(graph_mutate, rng=rng),
        probability_of_application=0.9)
    processor.add_pipeline_step(
        "crossover", processor._execute_crossover_step, "cross",
        num_crossovers=6, crossover_probability_per_pair=0.8,
        crossover_function=graph_crossover)
    processor.add_pipeline_step(
        "evaluation", processor._execute_evaluation_step, "score",
        evaluator_instance=Evaluator(evaluation_pipeline=[_add_qed],
                                     ranker_function=_rank_by_qed))
    processor.add_pipeline_step(
        "replenishment", processor._execute_replenishment_step, "replenish",
        target_size=12)
    processor.add_pipeline_step(
        "truncation", processor._execute_truncation_step, "truncate",
        max_size=12, elite_size=elite_size)

    trajectory = [_best_qed(pool)]
    for index in range(rounds):
        pool, logs = processor.run_round(pool, f"elitism_round_{index}")
        assert round_error_stages(logs) == [], f"a step errored in round {index}"
        trajectory.append(_best_qed(pool))
    return trajectory


def _is_monotone(trajectory: list) -> bool:
    """
    Reports whether a trajectory never decreases.

    Args:
        trajectory (list): The per-round best scores.

    Returns:
        bool: True if each value is at least the previous one.
    """
    return all(later >= earlier - 1e-12
               for earlier, later in zip(trajectory, trajectory[1:]))


class TestElitismRegression:
    """
    The regression that motivates the elitist step.

    ``_execute_mutation_step`` replaces each parent with its mutant, so the best
    structure found so far is discarded the moment it is mutated and the best
    score can fall from one generation to the next. This class runs the same
    configuration both ways, over several seeds, with a deterministic oracle.
    """

    @staticmethod
    @pytest.fixture(scope="class")
    def trajectories():
        """
        Runs both configurations over every seed once, shared across the class.

        Returns:
            dict: ``{seed: {"elitist": [...], "plain": [...]}}``.
        """
        return {seed: {"elitist": run_elitism_trajectory(seed, elitist=True, elite_size=4),
                       "plain": run_elitism_trajectory(seed, elitist=False, elite_size=0)}
                for seed in ELITISM_SEEDS}

    @pytest.mark.parametrize("seed", ELITISM_SEEDS)
    def test_the_elitist_run_never_loses_its_best(self, trajectories, seed):
        """
        The guarantee: with the elitist step the best score cannot decrease.

        This is asserted on every seed, not demonstrated on some of them. A
        mutation only ever adds a child next to its parent, and selection then
        keeps the best, so the previous best is always still a candidate.
        """
        trajectory = trajectories[seed]["elitist"]
        assert _is_monotone(trajectory), (
            f"seed {seed}: the elitist run lost its best: "
            + " -> ".join(f"{value:.3f}" for value in trajectory))

    def test_the_plain_mutation_step_can_lose_its_best(self, trajectories):
        """
        The teeth: the same configuration with the old step does lose its best.

        Stated as a demonstration over several seeds rather than a per-seed
        assertion, because losing the best is a tendency of the parent-replacing
        step, not a certainty of any single run. At the time of writing all six
        seeds lose ground at least once; the threshold is set lower so that the
        test pins the phenomenon without becoming a trip wire for RDKit version
        differences.
        """
        losing = [seed for seed in ELITISM_SEEDS
                  if not _is_monotone(trajectories[seed]["plain"])]
        assert len(losing) >= 4, (
            "the plain mutation step was expected to lose its best on most "
            f"seeds, but only {sorted(losing)} did: "
            + "; ".join(f"{seed}: "
                        + " -> ".join(f"{v:.3f}" for v in trajectories[seed]["plain"])
                        for seed in ELITISM_SEEDS))

    def test_the_elitist_run_actually_improves(self, trajectories):
        """Monotone is not enough: the run must also get somewhere."""
        for seed in ELITISM_SEEDS:
            trajectory = trajectories[seed]["elitist"]
            assert trajectory[-1] > trajectory[0], f"seed {seed} made no progress"

    def test_the_elitist_step_grows_the_pool_before_truncation(self):
        """
        The step roughly doubles the pool, which is why truncation must follow.

        Asserted on the round log rather than on the final pool, because the
        final pool is capped by the truncation step this configuration relies on.
        """
        processor = RoundProcessor(rng=np.random.default_rng(2026))
        processor.add_pipeline_step(
            "mutation", processor._execute_elitist_mutation_step, "mutate",
            mutator=graph_ops.GraphMutator(graph_mutate,
                                           rng=np.random.default_rng(2026)),
            probability_of_application=1.0)
        pool = PoolManager(individual_cls=Molecule)
        for smiles in ELITISM_SEED_SMILES:
            pool.add_individual(Molecule(smiles))

        output, logs = processor.run_round(pool, "growth")
        row = logs[logs["stage"] == "Step_1_mutate"].iloc[0]
        assert row["pool_size_after"] > row["pool_size_before"]
        assert row["pool_size_after"] <= 2 * row["pool_size_before"]
        assert output.get_pool_size() == row["pool_size_after"]
