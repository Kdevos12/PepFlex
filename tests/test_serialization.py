# -*- coding: utf-8 -*-

"""Round-trip tests for Peptide and PoolManager serialization."""

import json
import os

import pytest

from pepflex.core import PoolManager
from pepflex.peptide import Peptide, PeptidePoolManager


def test_peptide_to_dict_keeps_the_legacy_field_names(peptide):
    """The serialized keys must stay exactly as they were."""
    data = peptide.to_dict()
    assert set(data) == {
        "peptide_id", "smiles_sequence", "one_letter_sequence", "three_letter_sequence",
        "length", "creation_date", "history", "source_generation_params",
    }


def test_peptide_dict_round_trip(peptide):
    """to_dict/from_dict must preserve identity, sequence and metadata."""
    peptide.add_history_entry("unit_test", {"note": "round trip"})
    peptide.source_generation_params["origin"] = "fixture"

    restored = Peptide.from_dict(peptide.to_dict())

    assert restored.peptide_id == peptide.peptide_id
    assert restored.individual_id == peptide.individual_id
    assert restored.smiles_sequence == peptide.smiles_sequence
    assert restored.one_letter_sequence == peptide.one_letter_sequence
    assert restored.three_letter_sequence == peptide.three_letter_sequence
    assert restored.length == peptide.length
    assert restored.creation_date == peptide.creation_date
    assert restored.history == peptide.history
    assert restored.source_generation_params == peptide.source_generation_params
    assert restored == peptide


def test_peptide_id_is_an_alias_of_individual_id(peptide):
    """``peptide_id`` must read and write the generic identifier."""
    assert peptide.peptide_id is peptide.individual_id
    peptide.peptide_id = "explicit-id"
    assert peptide.individual_id == "explicit-id"


def test_peptide_is_an_individual(peptide):
    """Peptide must satisfy the generic individual contract."""
    from pepflex.core import Individual
    assert isinstance(peptide, Individual)
    assert peptide.get_state() == peptide.smiles_sequence
    assert peptide.get_state() is not peptide.smiles_sequence


def test_peptide_set_state_refreshes_derived_sequences(peptide, gly):
    """Writing the state must refresh length and the 1L/3L representations."""
    peptide.set_state([gly, gly])
    assert peptide.length == 2
    assert peptide.one_letter_sequence == "GG"
    assert peptide.three_letter_sequence == "Gly-Gly"


def test_pool_dataframe_round_trip(tripeptide_smiles):
    """to_dataframe/from_dataframe must rebuild every peptide faithfully."""
    pool = PeptidePoolManager()
    originals = []
    for _ in range(4):
        p = Peptide(smiles_sequence=list(tripeptide_smiles),
                    source_generation_params={"origin": "test"})
        p.add_history_entry("unit_test", {"note": "pool round trip"})
        pool.add_peptide(p)
        originals.append(p)

    df = pool.to_dataframe()
    assert len(df) == 4
    assert isinstance(df["history"].iloc[0], str)
    json.loads(df["history"].iloc[0])

    restored_pool = PeptidePoolManager()
    restored_pool.from_dataframe(df)

    assert restored_pool.get_pool_size() == 4
    for original in originals:
        restored = restored_pool.get_peptide(original.peptide_id)
        assert restored is not None
        assert restored.smiles_sequence == original.smiles_sequence
        assert restored.history == original.history
        assert restored.source_generation_params == original.source_generation_params


def test_generic_pool_manager_accepts_an_explicit_class(tripeptide_smiles):
    """The generic manager rebuilds whichever individual class it is given."""
    pool = PoolManager(individual_cls=Peptide)
    pool.add_individual(Peptide(smiles_sequence=list(tripeptide_smiles)))
    restored = PoolManager()
    restored.from_dataframe(pool.to_dataframe(), individual_cls=Peptide)
    assert restored.get_pool_size() == 1
    assert isinstance(restored.get_all_individuals()[0], Peptide)


def test_generic_pool_manager_refuses_to_guess(tripeptide_smiles):
    """Without an individual class there is nothing to rebuild with."""
    pool = PoolManager(individual_cls=Peptide)
    pool.add_individual(Peptide(smiles_sequence=list(tripeptide_smiles)))
    with pytest.raises(ValueError):
        PoolManager().from_dataframe(pool.to_dataframe())


def test_pool_rejects_non_individuals():
    """Only Individual instances belong in a pool."""
    with pytest.raises(TypeError):
        PeptidePoolManager().add_peptide("not a peptide")


def test_peptides_attribute_is_a_live_alias(peptide):
    """The legacy ``peptides`` dict must be the pool itself, not a copy."""
    pool = PeptidePoolManager()
    pool.add_peptide(peptide)
    assert pool.peptides is pool.individuals
    assert peptide.peptide_id in pool.peptides


def _parquet_available() -> bool:
    """
    Reports whether a parquet engine is installed.

    Parquet is the default format of ``save_pool`` but pyarrow is not a declared
    dependency of the project, so the parquet case is skipped when absent.

    Returns:
        bool: True if pyarrow or fastparquet can be imported.
    """
    for module in ("pyarrow", "fastparquet"):
        try:
            __import__(module)
            return True
        except ImportError:
            continue
    return False


@pytest.mark.parametrize("file_format", [
    pytest.param("parquet", marks=pytest.mark.skipif(
        not _parquet_available(), reason="no parquet engine installed")),
    "csv",
    "json",
])
def test_save_and_load_pool(tmp_path, tripeptide_smiles, file_format):
    """Saving then loading a pool must preserve its contents, in every format."""
    pool = PeptidePoolManager()
    original = Peptide(smiles_sequence=list(tripeptide_smiles),
                       source_generation_params={"origin": "disk"})
    pool.add_peptide(original)

    path = tmp_path / f"pool.{file_format}"
    pool.save_pool(str(path), file_format=file_format)
    assert path.exists()

    loaded = PeptidePoolManager()
    loaded.load_pool(str(path), file_format=file_format)

    assert loaded.get_pool_size() == 1
    restored = loaded.get_peptide(original.peptide_id)
    assert restored is not None
    assert restored.smiles_sequence == original.smiles_sequence


def test_pool_removal_and_clearing(peptide):
    """Removal and clearing must change the reported pool size."""
    pool = PeptidePoolManager()
    pool.add_peptide(peptide)
    assert pool.get_pool_size() == 1
    pool.remove_peptide(peptide.peptide_id)
    assert pool.get_pool_size() == 0
    pool.add_peptide(peptide)
    pool.clear_pool()
    assert pool.get_pool_size() == 0


def test_unrecognized_residues_are_marked_na_and_logged():
    """An unknown residue makes the derived sequences "N/A" and is recorded."""
    p = Peptide(smiles_sequence=["C1=CC=CC=C1"])
    assert p.one_letter_sequence == "N/A"
    assert p.three_letter_sequence == "N/A"
    assert any(entry["type"] == "conversion_error" for entry in p.history)


# ---------------------------------------------------------------------------
# Checkpoint serialization: the pool file is an ordinary pool file
# ---------------------------------------------------------------------------

def test_a_checkpoint_pool_file_is_an_ordinary_pool_file(tmp_path, tripeptide_smiles):
    """
    A checkpoint's pool must be loadable with plain ``load_pool``.

    The checkpoint format deliberately reuses ``PoolManager``'s serialization
    rather than inventing one, so a half-finished study can be inspected and
    its population recovered with nothing but the public pool API.
    """
    import json as _json

    import numpy as np

    from pepflex.core import RoundProcessor

    pool = PeptidePoolManager()
    for _ in range(3):
        pool.add_peptide(Peptide(smiles_sequence=list(tripeptide_smiles),
                                 source_generation_params={"origin": "checkpoint"}))

    processor = RoundProcessor(rng=np.random.default_rng(20261226))
    path = tmp_path / "study.ckpt"
    processor.save_checkpoint(str(path), pool)

    reloaded = PeptidePoolManager()
    reloaded.load_pool(str(path / "pool.json"), file_format="json")
    assert reloaded.get_pool_size() == 3
    for original in pool.get_all_peptides():
        restored = reloaded.get_peptide(original.peptide_id)
        assert restored is not None
        assert restored.smiles_sequence == original.smiles_sequence
        assert restored.source_generation_params == original.source_generation_params

    # And the manifest is plain, human-readable JSON next to it.
    manifest = _json.loads((path / "manifest.json").read_text())
    assert manifest["pool_file"] == "pool.json"
    assert manifest["pool_size"] == 3


def test_a_checkpoint_never_uses_pickle(tmp_path, tripeptide_smiles):
    """
    Nothing in a checkpoint may be a pickle.

    A pickled checkpoint is a code-execution hazard and breaks the moment the
    classes change shape, so the format is JSON plus CSV and this asserts it
    stays that way.
    """
    import numpy as np

    from pepflex.core import RoundProcessor

    pool = PeptidePoolManager()
    pool.add_peptide(Peptide(smiles_sequence=list(tripeptide_smiles)))
    processor = RoundProcessor(rng=np.random.default_rng(1))
    path = tmp_path / "study.ckpt"
    processor.save_checkpoint(str(path), pool)

    for name in os.listdir(path):
        head = (path / name).read_bytes()[:2]
        assert head != b"\x80\x04", f"{name} looks like a pickle"
        assert name.rsplit(".", 1)[-1] in ("json", "csv", "parquet")
