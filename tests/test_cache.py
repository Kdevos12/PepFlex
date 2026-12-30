# -*- coding: utf-8 -*-

"""
Tests for the oracle score cache.

The cache's single job is to return the score the oracle *would* have returned,
so most of this file is about correctness rather than about speed: the key is
the structure and not the object, the bound is respected, a changed scoring
function is refused, and the cached and uncached paths agree exactly.
"""

import json

import pytest

from pepflex import Molecule, Peptide
from pepflex.core.cache import (CACHE_FORMAT, CACHE_FORMAT_VERSION, MISS, CacheFormatError,
                                CacheStats, ScoreCache, StaleCacheError, attribute_key,
                                oracle_fingerprint, state_key)


# --------------------------------------------------------------------------
# Keys: the molecule, not the object
# --------------------------------------------------------------------------

def test_identical_structures_with_different_ids_share_a_key():
    """Two Molecules with distinct ids and the same graph must key identically."""
    cache = ScoreCache(key_function=attribute_key("inchikey"))
    first = Molecule("CCO")
    second = Molecule("OCC")  # the same structure, written differently

    assert first.individual_id != second.individual_id
    assert cache.key_for(first) == cache.key_for(second)
    assert cache.key_for(first) == first.inchikey


def test_identical_structures_hit_the_same_entry():
    """The point of the key strategy: a second instance hits the first's entry."""
    cache = ScoreCache(key_function=attribute_key("inchikey"))
    cache.put_individual(Molecule("CCO"), 42.0)

    assert cache.get_individual(Molecule("OCC")) == 42.0
    assert cache.stats.hits == 1
    assert cache.stats.misses == 0


def test_different_structures_do_not_collide():
    """Distinct structures must never share an entry."""
    cache = ScoreCache(key_function=attribute_key("inchikey"))
    cache.put_individual(Molecule("CCO"), 1.0)

    assert cache.get_individual(Molecule("c1ccccc1")) is MISS


def test_peptides_are_keyed_by_their_residue_sequence(tripeptide_smiles):
    """A Peptide has no InChIKey; its exact key is its residue sequence."""
    cache = ScoreCache(key_function=attribute_key("inchikey"))
    first = Peptide(smiles_sequence=list(tripeptide_smiles))
    second = Peptide(smiles_sequence=list(tripeptide_smiles))
    other = Peptide(smiles_sequence=list(reversed(tripeptide_smiles)))

    assert first.individual_id != second.individual_id
    assert cache.key_for(first) == cache.key_for(second)
    assert cache.key_for(first) != cache.key_for(other)

    cache.put_individual(first, 3.5)
    assert cache.get_individual(second) == 3.5
    assert cache.get_individual(other) is MISS


def test_state_key_is_exact_and_includes_the_class(tripeptide_smiles):
    """The generic key must distinguish individual types and residue order."""
    peptide = Peptide(smiles_sequence=list(tripeptide_smiles))
    molecule = Molecule("CCO")

    assert state_key(peptide).startswith("Peptide:")
    assert state_key(molecule).startswith("Molecule:")
    assert state_key(peptide) != state_key(molecule)
    assert state_key(peptide) != state_key(
        Peptide(smiles_sequence=list(reversed(tripeptide_smiles))))


def test_state_key_is_stable_across_processes(tripeptide_smiles):
    """
    The key must not depend on PYTHONHASHSEED.

    Python's builtin ``hash`` is randomized per process, which would make a
    persisted cache useless; the key is a JSON serialization instead.
    """
    import subprocess
    import sys

    script = (
        "import sys; sys.path.insert(0, '.');"
        "from pepflex import Peptide;"
        "from pepflex.core.cache import state_key;"
        f"print(state_key(Peptide(smiles_sequence={list(tripeptide_smiles)!r})))"
    )
    first = subprocess.run([sys.executable, "-c", script], capture_output=True,
                           text=True, env={"PYTHONHASHSEED": "0", "PATH": "/usr/bin:/bin"})
    second = subprocess.run([sys.executable, "-c", script], capture_output=True,
                            text=True, env={"PYTHONHASHSEED": "1", "PATH": "/usr/bin:/bin"})
    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert first.stdout == second.stdout
    assert first.stdout.strip() == state_key(Peptide(smiles_sequence=list(tripeptide_smiles)))


def test_attribute_key_falls_back_for_an_invalid_structure():
    """An unparseable molecule has no InChIKey, so the fallback must apply."""
    cache = ScoreCache(key_function=attribute_key("inchikey"))
    broken = Molecule("not-a-smiles")

    assert broken.inchikey == ""
    key = cache.key_for(broken)
    assert key.startswith("Molecule:")


def test_attribute_key_can_refuse_instead_of_falling_back():
    """With fallback=None an unkeyable individual must raise, not guess."""
    key_function = attribute_key("inchikey", fallback=None)
    with pytest.raises(ValueError, match="Cannot key"):
        key_function(Molecule("not-a-smiles"))


# --------------------------------------------------------------------------
# The bound and its eviction policy
# --------------------------------------------------------------------------

def test_eviction_at_the_bound():
    """A cache must never grow past max_size, and must count what it dropped."""
    cache = ScoreCache(max_size=3)
    for index in range(5):
        cache.put(f"key{index}", float(index))

    assert len(cache) == 3
    assert cache.stats.evictions == 2
    assert cache.stats.size == 3
    assert "key0" not in cache and "key1" not in cache
    assert "key2" in cache and "key4" in cache


def test_eviction_is_least_recently_used():
    """A hit must protect its entry from the next eviction."""
    cache = ScoreCache(max_size=3)
    cache.put("a", 1.0)
    cache.put("b", 2.0)
    cache.put("c", 3.0)

    assert cache.get("a") == 1.0  # 'a' is now the most recent, 'b' the least
    cache.put("d", 4.0)

    assert "b" not in cache
    assert "a" in cache and "c" in cache and "d" in cache


def test_overwriting_a_key_does_not_evict():
    """Re-storing a held key replaces it rather than growing the cache."""
    cache = ScoreCache(max_size=2)
    cache.put("a", 1.0)
    cache.put("a", 2.0)

    assert len(cache) == 1
    assert cache.stats.evictions == 0
    assert cache.get("a") == 2.0


def test_a_bound_below_one_is_refused():
    """max_size=0 would thrash; disabling is the explicit way to run without a cache."""
    with pytest.raises(ValueError, match="enabled=False"):
        ScoreCache(max_size=0)


def test_key_function_must_be_callable():
    """A non-callable key function fails at construction, not at first lookup."""
    with pytest.raises(TypeError, match="callable"):
        ScoreCache(key_function="inchikey")


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------

def test_statistics_are_correct():
    """Every counter must track exactly what it claims to."""
    cache = ScoreCache(max_size=2)
    assert cache.stats.hit_rate == 0.0  # no division by zero before any lookup

    cache.put("a", 1.0)
    cache.put("b", 2.0)
    assert cache.get("a") == 1.0
    assert cache.get("missing") is MISS
    assert cache.get("b") == 2.0
    cache.put("c", 3.0)  # evicts 'a', which is now the least recently used

    stats = cache.stats
    assert stats.hits == 2
    assert stats.misses == 1
    assert stats.lookups == 3
    assert stats.hit_rate == pytest.approx(2 / 3)
    assert stats.stores == 3
    assert stats.evictions == 1
    assert stats.size == 2
    assert stats.max_size == 2


def test_statistics_as_dict_round_trips_the_hit_rate():
    """The dict form is what a run log records, so it must carry the rate."""
    stats = CacheStats(hits=3, misses=1, max_size=10)
    payload = stats.as_dict()
    assert payload["hit_rate"] == pytest.approx(0.75)
    assert payload["lookups"] == 4
    assert payload["max_size"] == 10


def test_invalidation_clears_entries_and_is_counted():
    """Clearing must empty the cache and leave a trace that it happened."""
    cache = ScoreCache()
    cache.put("a", 1.0)
    cache.invalidate()

    assert len(cache) == 0
    assert cache.get("a") is MISS
    assert cache.stats.invalidations == 1


def test_reset_stats_keeps_the_entries():
    """Zeroing the counters must not throw away paid-for scores."""
    cache = ScoreCache()
    cache.put("a", 1.0)
    cache.get("a")
    cache.reset_stats()

    assert cache.stats.hits == 0
    assert cache.stats.size == 1
    assert cache.get("a") == 1.0


def test_peek_does_not_disturb_statistics_or_order():
    """Introspection must not pollute the measurement it is used to check."""
    cache = ScoreCache(max_size=2)
    cache.put("a", 1.0)
    cache.put("b", 2.0)

    assert cache.peek("a") == 1.0
    assert cache.peek("nope") is MISS
    assert cache.stats.hits == 0 and cache.stats.misses == 0

    cache.put("c", 3.0)
    assert "a" not in cache  # peek did not protect it


# --------------------------------------------------------------------------
# Disabling: the two paths are one path
# --------------------------------------------------------------------------

def test_a_disabled_cache_never_hits_and_never_stores():
    """Cache-off must be a real off switch, not a smaller cache."""
    cache = ScoreCache(enabled=False)
    cache.put("a", 1.0)

    assert len(cache) == 0
    assert cache.get("a") is MISS
    assert cache.stats.misses == 1
    assert cache.stats.hits == 0
    assert cache.stats.stores == 0


def test_none_is_a_cacheable_score():
    """
    A cached None must not be re-scored forever.

    An oracle that failed on one molecule legitimately returns None, and
    conflating that with "absent" would call it again every generation.
    """
    cache = ScoreCache()
    cache.put("a", None)

    assert cache.get("a") is None
    assert cache.get("a") is not MISS
    assert cache.stats.hits == 2


# --------------------------------------------------------------------------
# Scoring-function identity
# --------------------------------------------------------------------------

def test_fingerprint_changes_with_the_source_text():
    """Editing the body of a scoring function must change its stamp."""
    def score_v1(smiles):
        return float(len(smiles))

    def score_v2(smiles):
        return float(len(smiles)) * 2.0

    assert oracle_fingerprint(score_v1) != oracle_fingerprint(score_v2)
    assert oracle_fingerprint(score_v1) == oracle_fingerprint(score_v1)


def test_fingerprint_changes_with_an_explicit_version():
    """The version parameter covers what source text cannot see."""
    def score(smiles):
        return float(len(smiles))

    assert oracle_fingerprint(score, version="weights-a") != \
        oracle_fingerprint(score, version="weights-b")


def test_fingerprint_changes_with_extra_material():
    """Oracle keyword arguments can be mixed into the stamp."""
    def score(smiles):
        return float(len(smiles))

    assert oracle_fingerprint(score, extra={"grid": 1}) != \
        oracle_fingerprint(score, extra={"grid": 2})


def test_fingerprint_survives_a_source_less_callable():
    """A builtin has no source; the stamp must still be produced."""
    assert isinstance(oracle_fingerprint(len), str)
    assert len(oracle_fingerprint(len)) == 32


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------

def test_disk_round_trip(tmp_path):
    """Entries, order and the stamp must all survive a save and a load."""
    path = str(tmp_path / "cache.json")
    stamp = oracle_fingerprint(None, version="v1")
    cache = ScoreCache(max_size=10, oracle_id=stamp, path=path)
    cache.put("KEY-A", 1.5)
    cache.put("KEY-B", 2.5)
    cache.put("KEY-C", None)
    cache.save()

    reloaded = ScoreCache(max_size=10, oracle_id=stamp)
    assert reloaded.load(path) == 3
    assert reloaded.get("KEY-A") == 1.5
    assert reloaded.get("KEY-B") == 2.5
    assert reloaded.get("KEY-C") is None
    assert reloaded.keys() == ["KEY-A", "KEY-B", "KEY-C"]  # LRU order preserved


def test_the_file_is_documented_json(tmp_path):
    """The format must be inspectable, and must never be a pickle."""
    path = str(tmp_path / "cache.json")
    cache = ScoreCache(max_size=7, oracle_id="abc", path=path)
    cache.put("KEY-A", 1.5)
    cache.save()

    payload = json.loads((tmp_path / "cache.json").read_text())
    assert payload["format"] == CACHE_FORMAT
    assert payload["version"] == CACHE_FORMAT_VERSION
    assert payload["oracle_id"] == "abc"
    assert payload["max_size"] == 7
    assert payload["n_entries"] == 1
    assert payload["entries"] == [["KEY-A", 1.5]]


def test_a_changed_scoring_function_does_not_silently_reuse_stale_entries(tmp_path):
    """
    The central staleness guard.

    A cache file filled by one scoring function must not answer for another.
    """
    def score_v1(smiles):
        return float(len(smiles))

    def score_v2(smiles):
        return float(len(smiles)) * 2.0

    path = str(tmp_path / "cache.json")
    old = ScoreCache(oracle_id=oracle_fingerprint(score_v1), path=path)
    old.put("KEY-A", 3.0)
    old.save()

    fresh = ScoreCache(oracle_id=oracle_fingerprint(score_v2))
    with pytest.raises(StaleCacheError, match="different scoring function"):
        fresh.load(path)
    assert len(fresh) == 0
    assert fresh.get("KEY-A") is MISS


def test_stale_cache_can_be_discarded_instead_of_raising(tmp_path, caplog):
    """An unattended run may prefer to lose the cache rather than die."""
    path = str(tmp_path / "cache.json")
    old = ScoreCache(oracle_id="stamp-1", path=path)
    old.put("KEY-A", 3.0)
    old.save()

    fresh = ScoreCache(oracle_id="stamp-2")
    fresh.put("KEY-LOCAL", 1.0)
    with caplog.at_level("WARNING"):
        assert fresh.load(path, on_oracle_mismatch="discard") == 0
    assert "different scoring function" in caplog.text
    assert len(fresh) == 0


def test_stale_cache_can_be_loaded_deliberately(tmp_path):
    """'ignore' is for a caller who knows the difference is cosmetic."""
    path = str(tmp_path / "cache.json")
    old = ScoreCache(oracle_id="stamp-1", path=path)
    old.put("KEY-A", 3.0)
    old.save()

    fresh = ScoreCache(oracle_id="stamp-2")
    assert fresh.load(path, on_oracle_mismatch="ignore") == 1
    assert fresh.get("KEY-A") == 3.0


def test_an_unstamped_cache_warns_that_staleness_cannot_be_checked(tmp_path, caplog):
    """Silence would be the dangerous outcome here, so it must warn."""
    path = str(tmp_path / "cache.json")
    ScoreCache(path=path).save()

    with caplog.at_level("WARNING"):
        ScoreCache().load(path)
    assert "staleness cannot be checked" in caplog.text


def test_an_unknown_mismatch_policy_is_refused(tmp_path):
    """A typo in the policy must not silently become 'ignore'."""
    path = str(tmp_path / "cache.json")
    ScoreCache(path=path).save()
    with pytest.raises(ValueError, match="on_oracle_mismatch"):
        ScoreCache().load(path, on_oracle_mismatch="warn")


def test_a_foreign_file_is_refused(tmp_path):
    """Loading someone else's JSON must fail loudly rather than load nothing."""
    path = tmp_path / "other.json"
    path.write_text(json.dumps({"hello": "world"}))
    with pytest.raises(CacheFormatError, match="not a PepFlex score cache"):
        ScoreCache().load(str(path))


def test_a_future_version_is_refused(tmp_path):
    """A newer layout must not be half-read by older code."""
    path = tmp_path / "future.json"
    path.write_text(json.dumps({"format": CACHE_FORMAT,
                                "version": CACHE_FORMAT_VERSION + 1,
                                "entries": []}))
    with pytest.raises(CacheFormatError, match="understands up to version"):
        ScoreCache().load(str(path))


def test_unreadable_json_is_refused(tmp_path):
    """A truncated file must be reported as such."""
    path = tmp_path / "broken.json"
    path.write_text("{not json")
    with pytest.raises(CacheFormatError, match="not readable as JSON"):
        ScoreCache().load(str(path))


def test_malformed_entries_are_skipped_not_fatal(tmp_path, caplog):
    """One bad pair must not cost the whole file."""
    path = tmp_path / "cache.json"
    path.write_text(json.dumps({"format": CACHE_FORMAT, "version": CACHE_FORMAT_VERSION,
                                "oracle_id": None,
                                "entries": [["good", 1.0], ["bad"], "worse"]}))
    cache = ScoreCache()
    with caplog.at_level("WARNING"):
        assert cache.load(str(path)) == 1
    assert cache.get("good") == 1.0


def test_loading_respects_the_bound(tmp_path):
    """A file larger than the configured bound must not blow it."""
    path = str(tmp_path / "cache.json")
    big = ScoreCache(max_size=10, path=path)
    for index in range(10):
        big.put(f"key{index}", float(index))
    big.save()

    small = ScoreCache(max_size=4)
    small.load(path)
    assert len(small) == 4
    assert small.keys() == ["key6", "key7", "key8", "key9"]  # the most recent survive


def test_loading_can_merge(tmp_path):
    """Merging keeps entries already paid for in this process."""
    path = str(tmp_path / "cache.json")
    source = ScoreCache(path=path)
    source.put("from-file", 1.0)
    source.save()

    target = ScoreCache()
    target.put("from-memory", 2.0)
    target.load(path, merge=True)

    assert target.get("from-file") == 1.0
    assert target.get("from-memory") == 2.0


def test_from_file_starts_empty_when_there_is_no_file(tmp_path):
    """The first run of a study must not have to special-case the missing file."""
    path = str(tmp_path / "never-written.json")
    cache = ScoreCache.from_file(path)

    assert len(cache) == 0
    assert cache.path == path

    cache.put("a", 1.0)
    cache.flush()
    assert ScoreCache.from_file(path).get("a") == 1.0


def test_from_file_can_insist_the_file_exists(tmp_path):
    """A run that depends on an existing cache may say so."""
    with pytest.raises(FileNotFoundError):
        ScoreCache.from_file(str(tmp_path / "absent.json"), missing_ok=False)


def test_from_file_adopts_the_recorded_bound(tmp_path):
    """Reloading must not silently shrink a cache to the default bound."""
    path = str(tmp_path / "cache.json")
    ScoreCache(max_size=17, path=path).save()
    assert ScoreCache.from_file(path).max_size == 17


def test_from_file_refuses_a_stale_file(tmp_path):
    """The convenience constructor must not be the loophole in the guard."""
    path = str(tmp_path / "cache.json")
    old = ScoreCache(oracle_id="stamp-1", path=path)
    old.put("a", 1.0)
    old.save()
    with pytest.raises(StaleCacheError):
        ScoreCache.from_file(path, oracle_id="stamp-2")


def test_save_needs_a_path():
    """Saving nowhere must fail rather than invent a filename."""
    with pytest.raises(ValueError, match="needs a path"):
        ScoreCache().save()


def test_flush_without_a_path_is_a_no_op():
    """A cache with no path must be flushable without a guard at every call site."""
    assert ScoreCache().flush() is None


def test_save_refuses_an_unserializable_value(tmp_path):
    """A value that cannot be written must raise, not be silently dropped."""
    cache = ScoreCache(path=str(tmp_path / "cache.json"))
    cache.put("a", object())
    with pytest.raises(ValueError, match="JSON-serializable"):
        cache.save()


def test_save_is_atomic(tmp_path):
    """No temporary file may survive a successful save."""
    path = str(tmp_path / "nested" / "cache.json")
    cache = ScoreCache(path=path)
    cache.put("a", 1.0)
    cache.save()

    assert sorted(item.name for item in (tmp_path / "nested").iterdir()) == ["cache.json"]


def test_lookup_many_reports_hits_by_position_and_misses_in_order():
    """The batch lookup shape the scoring step relies on."""
    cache = ScoreCache()
    cache.put("a", 1.0)
    cache.put("c", 3.0)

    hits, missing = cache.lookup_many(["a", "b", "c", "d"])
    assert hits == {0: 1.0, 2: 3.0}
    assert missing == [1, 3]


def test_repr_reports_the_state():
    """The repr is what a user reads in a notebook, so it must say something."""
    cache = ScoreCache(max_size=5, key_function=attribute_key("inchikey"))
    cache.put("a", 1.0)
    text = repr(cache)
    assert "1/5 entries" in text
    assert "inchikey_key" in text
    assert "disabled" in repr(ScoreCache(enabled=False))
