# -*- coding: utf-8 -*-

"""
Tests for the optional 3D layer: ETKDG embedding, pruning, force fields, cache.

Every molecule here is chosen for speed. Conformer generation is the slowest
thing in this package, so the panel tops out at ibuprofen-sized structures and
the conformer counts stay in single digits: the behaviour under test is the
pipeline's logic, not RDKit's numerics, and both are exercised just as well by
a small molecule.
"""

import numpy as np
import pytest

from pepflex.molecule import conformers as cf
from pepflex.molecule.molecule import Molecule

#: A flexible, drug-like parent: four rotatable bonds, embeds in ~10 ms.
IBUPROFEN = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"

#: Rigid and small: every conformer is the same geometry, so this is the
#: natural subject for the pruning test.
BENZENE = "c1ccccc1"

#: Paracetamol: MMFF has full parameters for it.
PARACETAMOL = "CC(=O)Nc1ccc(O)cc1"

#: Phenylboronic acid: MMFF has **no** boron parameters, UFF does. This is the
#: real case the MMFF/UFF selection exists for, not a contrived one.
PHENYLBORONIC_ACID = "OB(O)c1ccccc1"

#: Cyclopropyne and an anti-Bredt bicycle: both parse, neither embeds. A GA
#: produces structures like these routinely.
IMPOSSIBLE = ("C1#CC1", "C1=C2C=CC1C=C2")


@pytest.fixture(autouse=True)
def clean_cache():
    """
    Empties the process-level conformer cache around every test in this module.

    Yields:
        None: control to the test.
    """
    cf.clear_conformer_cache()
    cf.set_conformer_cache_size(cf.DEFAULT_CACHE_MAXSIZE)
    yield
    cf.clear_conformer_cache()
    cf.set_conformer_cache_size(cf.DEFAULT_CACHE_MAXSIZE)


# --------------------------------------------------------------------------
# Embedding
# --------------------------------------------------------------------------

def test_etkdg_produces_the_requested_number_of_conformers():
    """With pruning off, a flexible molecule yields exactly what was asked for."""
    ensemble = cf.generate_conformers(IBUPROFEN, num_confs=5,
                                      prune_rms_thresh=-1.0)
    assert len(ensemble) == 5
    assert ensemble.mol.GetNumConformers() == 5
    assert ensemble.conf_ids == (0, 1, 2, 3, 4)


def test_geometries_are_genuinely_three_dimensional():
    """A flat embedding is a silent disaster, so z must actually vary."""
    ensemble = cf.generate_conformers(IBUPROFEN, num_confs=2,
                                      prune_rms_thresh=-1.0)
    assert ensemble
    for conf_id in ensemble:
        positions = ensemble.positions(conf_id)
        assert positions.shape[1] == 3
        # All three axes must carry real extent, not just x and y.
        for axis in range(3):
            assert positions[:, axis].std() > 0.1, (axis, conf_id)


def test_hydrogens_are_added_before_embedding_by_default():
    """Embedding a hydrogen-suppressed graph gives subtly wrong geometries."""
    ensemble = cf.generate_conformers(PARACETAMOL, num_confs=1)
    assert ensemble.mol.GetNumAtoms() > ensemble.mol.GetNumHeavyAtoms()
    assert any(atom.GetAtomicNum() == 1 for atom in ensemble.mol.GetAtoms())


def test_a_molecule_object_and_its_smiles_give_the_same_ensemble():
    """The 3D layer accepts whatever the rest of the package passes around."""
    from_smiles = cf.generate_conformers(PARACETAMOL, num_confs=1)
    from_object = cf.generate_conformers(Molecule(PARACETAMOL), num_confs=1)
    assert from_smiles.inchikey == from_object.inchikey
    assert np.allclose(from_smiles.positions(0), from_object.positions(0))


# --------------------------------------------------------------------------
# Force-field selection
# --------------------------------------------------------------------------

def test_mmff_is_chosen_where_it_is_parameterised():
    """Paracetamol is fully MMFF-typed, so MMFF must be what runs."""
    ensemble = cf.generate_conformers(PARACETAMOL, num_confs=1)
    assert ensemble.force_field == "mmff"


def test_uff_is_the_documented_fallback_for_an_unparameterised_molecule():
    """Boron has no MMFF parameters; the fallback must engage silently."""
    ensemble = cf.generate_conformers(PHENYLBORONIC_ACID, num_confs=1)
    assert ensemble
    assert ensemble.force_field == "uff"


def test_force_field_for_checks_rather_than_assumes():
    """The selection consults RDKit's parameter check, both ways round."""
    from rdkit import Chem

    typed = Chem.AddHs(Chem.MolFromSmiles(PARACETAMOL))
    untyped = Chem.AddHs(Chem.MolFromSmiles(PHENYLBORONIC_ACID))
    assert cf.force_field_for(typed, "auto") == "mmff"
    assert cf.force_field_for(untyped, "auto") == "uff"
    # An explicit MMFF request on an untyped molecule degrades, it does not die.
    assert cf.force_field_for(untyped, "mmff") == "uff"
    assert cf.force_field_for(typed, "uff") == "uff"
    assert cf.force_field_for(typed, "none") == "none"


def test_an_unknown_force_field_name_is_a_loud_error():
    """A bad parameter is a programming error, unlike bad chemistry."""
    from rdkit import Chem

    mol = Chem.AddHs(Chem.MolFromSmiles(PARACETAMOL))
    with pytest.raises(ValueError, match="force_field"):
        cf.force_field_for(mol, "amber")


def test_optimisation_can_be_turned_off():
    """Raw embedded geometry is a legitimate, documented choice."""
    ensemble = cf.generate_conformers(PARACETAMOL, num_confs=1, optimize=False)
    assert ensemble
    assert ensemble.force_field == "none"


# --------------------------------------------------------------------------
# Pruning
# --------------------------------------------------------------------------

def test_rmsd_pruning_collapses_a_redundant_ensemble():
    """Ten conformers of benzene are one geometry ten times over."""
    unpruned = cf.generate_conformers(BENZENE, num_confs=10,
                                      prune_rms_thresh=-1.0)
    pruned = cf.generate_conformers(BENZENE, num_confs=10,
                                    prune_rms_thresh=0.5)
    assert len(unpruned) == 10
    assert len(pruned) < len(unpruned)
    assert len(pruned) >= 1


def test_pruning_keeps_genuinely_distinct_geometries():
    """A flexible molecule must survive pruning with more than one conformer."""
    ensemble = cf.generate_conformers(IBUPROFEN, num_confs=8,
                                      prune_rms_thresh=0.5)
    assert len(ensemble) > 1
    # And what survived really is distinct, by the same measure used to prune.
    ids = ensemble.conf_ids
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            assert ensemble.heavy_atom_rmsd(a, b) >= 0.5


def test_prune_conformers_is_callable_on_its_own():
    """The pruning step is a documented public function, not an internal."""
    ensemble = cf.generate_conformers(BENZENE, num_confs=6,
                                      prune_rms_thresh=-1.0)
    kept = cf.prune_conformers(ensemble.mol, 0.5)
    assert 1 <= len(kept) <= 6
    assert set(kept).issubset(set(ensemble.conf_ids))
    # A non-positive threshold disables it.
    assert len(cf.prune_conformers(ensemble.mol, -1.0)) == 6


# --------------------------------------------------------------------------
# Failure is ordinary
# --------------------------------------------------------------------------

@pytest.mark.parametrize("smiles", IMPOSSIBLE)
def test_embedding_failure_returns_empty_and_does_not_raise(smiles):
    """A structure ETKDG cannot embed yields an empty ensemble, never an error."""
    ensemble = cf.generate_conformers(smiles, num_confs=3)
    assert not ensemble
    assert len(ensemble) == 0
    assert ensemble.mol is None
    assert ensemble.positions(0).shape == (0, 3)


@pytest.mark.parametrize("bad", ["", None, "not-a-smiles", "C1CC"])
def test_degenerate_input_returns_empty_without_raising(bad):
    """Unparseable input is an ordinary outcome of a graph operator."""
    assert not cf.generate_conformers(bad)
    assert not cf.conformer_ensemble(bad)


def test_an_unknown_parameter_name_is_a_loud_error():
    """A typo in a keyword must not be silently ignored."""
    with pytest.raises(ValueError, match="Unknown ConformerParams field"):
        cf.generate_conformers(PARACETAMOL, numconfs=3)


# --------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------

def test_a_fixed_seed_reproduces_the_geometry_exactly():
    """ETKDG takes its own seed; the same one must give the same coordinates."""
    first = cf.generate_conformers(IBUPROFEN, num_confs=3, random_seed=1234,
                                   prune_rms_thresh=-1.0)
    second = cf.generate_conformers(IBUPROFEN, num_confs=3, random_seed=1234,
                                    prune_rms_thresh=-1.0)
    assert len(first) == len(second) == 3
    for conf_id in first:
        assert np.allclose(first.positions(conf_id),
                           second.positions(conf_id))


def test_different_seeds_give_different_geometries():
    """Otherwise the seed is not doing anything and the test above is vacuous."""
    first = cf.generate_conformers(IBUPROFEN, num_confs=1, random_seed=1)
    second = cf.generate_conformers(IBUPROFEN, num_confs=1, random_seed=999999)
    assert not np.allclose(first.positions(0), second.positions(0))


def test_the_rng_is_threaded_into_etkdgs_own_seed():
    """One seeded numpy generator must reproduce the geometry, not just the ops."""
    a = cf.generate_conformers(IBUPROFEN, rng=np.random.default_rng(7),
                               num_confs=2, prune_rms_thresh=-1.0)
    b = cf.generate_conformers(IBUPROFEN, rng=np.random.default_rng(7),
                               num_confs=2, prune_rms_thresh=-1.0)
    c = cf.generate_conformers(IBUPROFEN, rng=np.random.default_rng(8),
                               num_confs=2, prune_rms_thresh=-1.0)
    assert np.allclose(a.positions(0), b.positions(0))
    assert not np.allclose(a.positions(0), c.positions(0))


def test_seed_from_rng_is_deterministic_and_in_range():
    """The seed derivation itself is part of the reproducibility contract."""
    assert cf.seed_from_rng(np.random.default_rng(3)) == \
        cf.seed_from_rng(np.random.default_rng(3))
    assert 1 <= cf.seed_from_rng(np.random.default_rng(3)) < 2 ** 31
    # No generator still means a fixed seed, not a random one.
    assert cf.seed_from_rng(None) == cf.DEFAULT_CONFORMER_PARAMS.random_seed


# --------------------------------------------------------------------------
# The cache
# --------------------------------------------------------------------------

def test_a_repeated_request_is_served_from_the_cache_without_re_embedding():
    """The embedding counter must not move on the second call."""
    first = cf.conformer_ensemble(PARACETAMOL, num_confs=2)
    after_first = cf.conformer_cache_info()
    assert after_first.embeddings == 1
    assert after_first.misses == 1
    assert after_first.hits == 0

    second = cf.conformer_ensemble(PARACETAMOL, num_confs=2)
    after_second = cf.conformer_cache_info()
    assert after_second.embeddings == 1, "the second call re-embedded"
    assert after_second.hits == 1
    assert second is first


def test_the_cache_is_keyed_on_the_inchikey_not_the_smiles_string():
    """Two spellings of one structure are one cache entry, as deduplication wants."""
    cf.conformer_ensemble("OC(=O)c1ccccc1", num_confs=1)
    cf.conformer_ensemble("c1ccccc1C(O)=O", num_confs=1)
    info = cf.conformer_cache_info()
    assert info.size == 1
    assert info.hits == 1
    assert info.embeddings == 1


def test_different_parameters_are_different_cache_entries():
    """A five-conformer ensemble must never be served to a caller asking for two."""
    small = cf.conformer_ensemble(PARACETAMOL, num_confs=2,
                                  prune_rms_thresh=-1.0)
    large = cf.conformer_ensemble(PARACETAMOL, num_confs=5,
                                  prune_rms_thresh=-1.0)
    assert len(small) == 2 and len(large) == 5
    assert cf.conformer_cache_info().embeddings == 2


def test_a_failed_embedding_is_cached_too():
    """Rediscovering one impossible cage must not cost the attempt budget twice."""
    assert not cf.conformer_ensemble(IMPOSSIBLE[0], num_confs=2)
    assert not cf.conformer_ensemble(IMPOSSIBLE[0], num_confs=2)
    info = cf.conformer_cache_info()
    assert info.embeddings == 1
    assert info.hits == 1


def test_the_cache_bound_is_enforced_and_evicts_least_recently_used():
    """An unbounded 3D cache is a memory leak; the bound must actually bite."""
    cf.set_conformer_cache_size(2)
    for smiles in (BENZENE, PARACETAMOL, "c1ccncc1"):
        cf.conformer_ensemble(smiles, num_confs=1)
    info = cf.conformer_cache_info()
    assert info.size == 2
    assert info.maxsize == 2
    assert info.evictions == 1


def test_shrinking_the_bound_evicts_immediately():
    """set_conformer_cache_size is not advisory."""
    for smiles in (BENZENE, PARACETAMOL, "c1ccncc1", "c1ccsc1"):
        cf.conformer_ensemble(smiles, num_confs=1)
    assert cf.conformer_cache_info().size == 4
    cf.set_conformer_cache_size(1)
    assert cf.conformer_cache_info().size == 1


def test_a_zero_bound_disables_caching_without_breaking_anything():
    """Setting the bound to zero must still return usable ensembles."""
    cf.set_conformer_cache_size(0)
    ensemble = cf.conformer_ensemble(PARACETAMOL, num_confs=1)
    assert ensemble
    assert cf.conformer_cache_info().size == 0


def test_a_negative_bound_is_rejected():
    """A nonsensical bound is a programming error."""
    with pytest.raises(ValueError, match="maxsize"):
        cf.set_conformer_cache_size(-1)


def test_use_cache_false_bypasses_the_cache_without_disturbing_it():
    """An opt-out must not pollute the shared counters or entries."""
    cf.conformer_ensemble(PARACETAMOL, num_confs=1, use_cache=False)
    info = cf.conformer_cache_info()
    assert info.size == 0 and info.misses == 0 and info.embeddings == 0


def test_clear_conformer_cache_resets_entries_and_counters():
    """Tests and long-running processes both need a way to let go of the memory."""
    cf.conformer_ensemble(PARACETAMOL, num_confs=1)
    cf.clear_conformer_cache()
    info = cf.conformer_cache_info()
    assert info.size == 0 and info.hits == 0 and info.embeddings == 0


def test_copy_protects_the_shared_cached_geometry():
    """Alignment mutates coordinates in place, so copy must really copy."""
    cached = cf.conformer_ensemble(PARACETAMOL, num_confs=1)
    private = cached.copy()
    assert private.mol is not cached.mol
    conf = private.mol.GetConformer(private.conf_ids[0])
    conf.SetAtomPosition(0, (99.0, 99.0, 99.0))
    assert not np.allclose(private.positions(private.conf_ids[0]),
                           cached.positions(cached.conf_ids[0]))


def test_an_empty_ensemble_copies_to_itself():
    """There is nothing to protect, so copying must not allocate or raise."""
    assert cf.EMPTY_ENSEMBLE.copy() is cf.EMPTY_ENSEMBLE


# --------------------------------------------------------------------------
# The ensemble's own small contract
# --------------------------------------------------------------------------

def test_the_ensemble_reads_as_a_collection():
    """``len``, ``bool`` and iteration are the whole interface most callers need."""
    ensemble = cf.generate_conformers(IBUPROFEN, num_confs=3,
                                      prune_rms_thresh=-1.0)
    assert bool(ensemble) is True
    assert len(ensemble) == 3
    assert list(ensemble) == list(ensemble.conf_ids)
    assert bool(cf.EMPTY_ENSEMBLE) is False
    assert len(cf.EMPTY_ENSEMBLE) == 0


def test_nothing_three_dimensional_leaks_into_the_serialized_state():
    """The Molecule state contract must survive the arrival of a 3D layer."""
    molecule = Molecule(PARACETAMOL)
    cf.conformer_ensemble(molecule, num_confs=2)
    data = molecule.to_dict()
    flat = repr(data)
    assert "conformer" not in flat.lower()
    assert "mol" not in {key.lower() for key in data}
    assert molecule.get_state() == molecule.smiles
