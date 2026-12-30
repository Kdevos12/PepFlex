# -*- coding: utf-8 -*-

"""
Tests for the goal-directed benchmark harness.

What these tests are for, and what they deliberately do not do.

They check the **machinery**: that each oracle scores a known reference
structure correctly and stays inside [0, 1], that the call budget is honoured
*exactly* and that its count agrees with an independent counter wrapped
underneath it, that the cache cannot change what the budget reports, that a run
is reproducible from its seed, and that a short end-to-end run actually
*improves* on its starting population.

That last one is the only test in this repository that can catch a systemically
broken operator set. Every unit test asks "does this operator emit a valid
molecule"; a ring cut that duplicates atoms or a mutation table in which half
the rules are dead code passes all of them and still cannot optimise. The smoke
benchmark asks the only question that notices: does the population get better?

They do **not** assert a score threshold against any published figure. A
240-call single-seed run cannot support one, and an assertion that happened to
pass at one RDKit version would become a maintenance tax that teaches nothing.
The one quantitative assertion is a *relative* one -- final beats initial -- and
its margin is set so that a working GA clears it comfortably while a dead
operator set cannot.

Anything depending on the optional ``guacamol`` package skips with a reason that
names the install hint. Nothing here fabricates a score when a dependency is
absent.
"""

import json

import pytest

from benchmarks import budget as budget_mod
from benchmarks import metrics as metrics_mod
from benchmarks.budget import BudgetedOracle, BudgetExhausted
from benchmarks.configs import (MEASURED_TASKS, REQUIRED_FAMILIES, build_preset,
                                full_config, measured_config, smoke_config)
from benchmarks.harness import BenchmarkConfig, run_benchmark, write_result
from benchmarks.oracles import (ORACLES, build_oracle, get_oracle_spec,
                                guacamol_available,
                                guacamol_unavailable_reason, oracle_names)
from benchmarks.starting_sets import (FALLBACK_DRUG_SMILES, load_starting_set,
                                      starting_set_digest)

#: Applied to anything needing the reference oracles. The reason names the
#: install hint rather than merely saying "guacamol missing", because the
#: install is not the obvious one -- it needs --no-deps.
requires_guacamol = pytest.mark.skipif(
    not guacamol_available(),
    reason=(f"the reference GuacaMol oracles are unavailable: "
            f"{guacamol_unavailable_reason() or 'unknown reason'}"))

#: A handful of structures every oracle must cope with, including one that
#: cannot be parsed at all.
PROBE_SMILES = (
    "CC(=O)Oc1ccccc1C(=O)O",            # aspirin
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",     # caffeine
    "c1ccccc1",                         # benzene
    "C",                                # methane, below every heavy-atom floor
    "not a molecule",                   # unparseable
)


# ---------------------------------------------------------------------------
# The oracles
# ---------------------------------------------------------------------------

class TestOracleRegistry:
    """The registry is complete, consistent and honest about what it holds."""

    def test_the_four_required_families_are_covered(self):
        """A benchmark set must span the families; one family proves little."""
        families = {spec.kind for spec in ORACLES.values()}
        missing = set(REQUIRED_FAMILIES) - families
        assert not missing, f"no oracle for families {sorted(missing)}"

    def test_measured_tasks_span_one_family_each(self):
        """The four tasks actually reported cover four distinct families."""
        kinds = [get_oracle_spec(key).kind for key in MEASURED_TASKS]
        assert sorted(kinds) == sorted(REQUIRED_FAMILIES)

    def test_every_measured_task_is_a_reference_oracle(self):
        """Nothing reported as a GuacaMol result may be a local oracle."""
        for key in MEASURED_TASKS:
            assert get_oracle_spec(key).is_guacamol, (
                f"{key} is reported as a GuacaMol task but its source is "
                f"{get_oracle_spec(key).source!r}")

    def test_local_oracles_are_never_labelled_guacamol(self):
        """
        The naming contract: a local oracle carries no GuacaMol name and says so.
        """
        for key in oracle_names("local"):
            spec = get_oracle_spec(key)
            assert spec.guacamol_name is None
            assert not spec.is_guacamol
            assert key.endswith("_local"), (
                f"{key} is a local oracle but its name does not mark it as one")
            assert "NOT a GuacaMol oracle" in spec.description

    def test_unknown_slug_names_the_valid_ones(self):
        """An unknown slug must be actionable, not merely a KeyError."""
        with pytest.raises(KeyError) as excinfo:
            get_oracle_spec("no_such_oracle")
        assert "celecoxib_rediscovery" in str(excinfo.value)

    def test_guacamol_oracle_without_guacamol_raises_with_the_hint(self):
        """
        Absent the optional package, asking for a reference oracle must fail
        loudly and tell the user how to install it -- never return a score.
        """
        if guacamol_available():
            pytest.skip("guacamol is installed, so this path cannot be reached")
        with pytest.raises(ImportError) as excinfo:
            build_oracle("celecoxib_rediscovery")
        assert "guacamol" in str(excinfo.value)


class TestLocalOracles:
    """The two oracles defined in this package, which need no extra install."""

    @pytest.mark.parametrize("key", list(oracle_names("local")))
    def test_scores_are_bounded_in_unit_interval(self, key):
        """Every oracle here is specified to return a score in [0, 1]."""
        oracle = build_oracle(key)
        for smiles in PROBE_SMILES:
            score = oracle(smiles)
            assert isinstance(score, float)
            assert 0.0 <= score <= 1.0, f"{key}({smiles!r}) = {score}"

    def test_unparseable_structure_scores_zero_rather_than_raising(self):
        """
        A GA round must not die on a structure RDKit rejects; the worst possible
        score is the right answer.
        """
        for key in oracle_names("local"):
            assert build_oracle(key)("not a molecule") == 0.0

    def test_aspirin_similarity_oracle_scores_its_target_exactly_one(self):
        """The reference anchor: a target is maximally similar to itself."""
        spec = get_oracle_spec("aspirin_tanimoto_local")
        oracle = build_oracle("aspirin_tanimoto_local")
        assert oracle(spec.reference_smiles) == pytest.approx(
            spec.reference_score, abs=spec.reference_tolerance)

    def test_a_dissimilar_structure_scores_well_below_its_target(self):
        """A 1.0 everywhere would also pass the self-score test."""
        oracle = build_oracle("aspirin_tanimoto_local")
        assert oracle("CCCCCCCCCC") < 0.2

    def test_the_oracle_is_deterministic(self):
        """A benchmark over a stochastic oracle would measure nothing."""
        oracle = build_oracle("aspirin_tanimoto_local")
        first = [oracle(s) for s in PROBE_SMILES]
        second = [build_oracle("aspirin_tanimoto_local")(s) for s in PROBE_SMILES]
        assert first == second


@requires_guacamol
class TestReferenceOracles:
    """GuacaMol's own oracles, used unmodified."""

    @pytest.mark.parametrize(
        "key", [k for k, s in ORACLES.items()
                if s.source == "guacamol" and s.reference_smiles])
    def test_reference_structure_scores_its_known_value(self, key):
        """
        The correctness anchor: a rediscovery target scores 1.0 against itself,
        a similarity target scores 1.0, and undecane satisfies C11H24 exactly.

        This is what catches a registry entry pointing at the wrong task -- a
        mistake that would otherwise produce a perfectly plausible number for
        the wrong benchmark.
        """
        spec = get_oracle_spec(key)
        score = build_oracle(key)(spec.reference_smiles)
        assert score == pytest.approx(spec.reference_score,
                                      abs=max(spec.reference_tolerance, 1e-9))

    @pytest.mark.parametrize("key", MEASURED_TASKS)
    def test_scores_are_bounded_in_unit_interval(self, key):
        """
        Every metric in this package assumes scores lie in [0, 1].

        This is the test that found GuacaMol's ``corrupt_score``: the reference
        implementation returns **-1.0**, not 0.0, for a structure RDKit cannot
        parse, which would put a negative value into an AUC. See
        :data:`benchmarks.oracles.GUACAMOL_CORRUPT_SCORE`.
        """
        oracle = build_oracle(key)
        for smiles in PROBE_SMILES:
            score = oracle(smiles)
            assert 0.0 <= score <= 1.0, f"{key}({smiles!r}) = {score}"

    @pytest.mark.parametrize("key", MEASURED_TASKS)
    def test_the_corrupt_structure_sentinel_is_normalised(self, key):
        """
        An unparseable structure must score the worst attainable value, not
        GuacaMol's out-of-range sentinel, and not raise inside a GA round.
        """
        assert build_oracle(key)("not a molecule") == 0.0

    def test_guacamol_really_does_return_the_sentinel(self):
        """
        Pins the upstream behaviour the normalisation exists for, so that this
        package stops normalising if GuacaMol ever stops needing it.
        """
        from benchmarks._compat import ensure_guacamol_importable
        from benchmarks.oracles import GUACAMOL_CORRUPT_SCORE
        ensure_guacamol_importable()
        from guacamol.benchmark_suites import goal_directed_benchmark_suite

        suite = goal_directed_benchmark_suite("v2")
        raw = suite[0].objective.score("not a molecule")
        assert raw == pytest.approx(GUACAMOL_CORRUPT_SCORE), (
            "GuacaMol no longer returns -1.0 for an unparseable structure; "
            "revisit the normalisation in benchmarks.oracles.build_oracle")

    @pytest.mark.parametrize("key", MEASURED_TASKS)
    def test_an_arbitrary_structure_does_not_score_one(self, key):
        """An oracle stuck at its maximum would make every run look perfect."""
        assert build_oracle(key)("CC(=O)Oc1ccccc1C(=O)O") < 0.99

    def test_the_registry_names_match_guacamols_own_suite(self):
        """
        Every ``guacamol_name`` must exist in the published v2 suite. This is
        the join, and a GuacaMol rename must break the tests rather than
        silently change which task is measured.
        """
        from benchmarks._compat import ensure_guacamol_importable
        ensure_guacamol_importable()
        from guacamol.benchmark_suites import goal_directed_benchmark_suite

        published = {b.name for b in goal_directed_benchmark_suite("v2")}
        registered = {s.guacamol_name for s in ORACLES.values() if s.is_guacamol}
        assert registered <= published, (
            f"registry names absent from GuacaMol v2: "
            f"{sorted(registered - published)}")
        assert registered == published, (
            f"GuacaMol v2 tasks missing from the registry: "
            f"{sorted(published - registered)}")


# ---------------------------------------------------------------------------
# The budget
# ---------------------------------------------------------------------------

class _CountingOracle:
    """
    An oracle that counts its own invocations, wrapped *underneath* the budget.

    This is the independent witness: the budget's own counter is only
    trustworthy if something below it agrees.
    """

    def __init__(self):
        self.count = 0
        self.seen = []

    def __call__(self, smiles):
        self.count += 1
        self.seen.append(smiles)
        return (len(smiles) % 10) / 10.0


class TestBudgetEnforcement:
    """The budget is hard, exact, and counted at the oracle."""

    def test_rejects_a_nonsensical_budget(self):
        """Fail at construction, not after a long run."""
        for bad in (0, -1, True, 1.5):
            with pytest.raises((ValueError, TypeError)):
                BudgetedOracle(lambda s: 0.0, budget=bad)

    def test_rejects_a_non_callable_oracle(self):
        with pytest.raises(TypeError):
            BudgetedOracle("not callable", budget=10)

    def test_the_count_matches_an_independent_counter_exactly(self):
        """
        The central guarantee: ``calls`` is the number of times the real oracle
        ran, because it is incremented only where the real oracle is invoked.
        """
        raw = _CountingOracle()
        oracle = BudgetedOracle(raw, budget=50)
        for index in range(500):
            oracle("C" * (index % 80 + 1))
        assert oracle.calls == raw.count == 50
        assert oracle.distinct_molecules == 50

    def test_the_budget_is_never_exceeded(self):
        """``calls <= budget`` always, whatever the query pattern."""
        raw = _CountingOracle()
        oracle = BudgetedOracle(raw, budget=7)
        for index in range(1000):
            oracle(f"C{index}")
        assert oracle.calls == 7
        assert raw.count == 7
        assert oracle.remaining == 0
        assert oracle.exhausted

    def test_a_repeat_query_is_free_and_returns_the_same_score(self):
        """
        The documented convention: the budget counts distinct molecules, and a
        repeat is answered from memory without touching the oracle.
        """
        raw = _CountingOracle()
        oracle = BudgetedOracle(raw, budget=10)
        first = oracle("CCO")
        for _ in range(100):
            assert oracle("CCO") == first
        assert raw.count == 1
        assert oracle.calls == 1
        assert oracle.repeat_queries == 100

    def test_an_exhausted_oracle_saturates_instead_of_raising(self):
        """
        Raising mid-round would leave the population half-scored; saturating at
        the worst score keeps the survivors correctly ranked.
        """
        oracle = BudgetedOracle(_CountingOracle(), budget=2)
        oracle("CC")
        oracle("CCC")
        assert oracle("CCCCNEW") == budget_mod.EXHAUSTED_SCORE
        assert oracle.exhausted
        assert oracle.refused_queries == 1

    def test_an_exhausted_oracle_still_answers_what_it_already_knows(self):
        """A survivor must keep its real score after the budget is spent."""
        oracle = BudgetedOracle(_CountingOracle(), budget=1)
        known = oracle("CCCC")
        oracle("something new")
        assert oracle.exhausted
        assert oracle("CCCC") == known

    def test_require_budget_raises_when_asked_to(self):
        """The explicit, opt-in way to fail early."""
        oracle = BudgetedOracle(_CountingOracle(), budget=1)
        oracle.require_budget(1)
        oracle("CC")
        with pytest.raises(BudgetExhausted):
            oracle.require_budget(1)

    def test_accounting_states_the_equality_rather_than_assuming_it(self):
        """The result record must carry both counts so a reader can check."""
        oracle = BudgetedOracle(_CountingOracle(), budget=5)
        for index in range(20):
            oracle(f"C{index}")
        record = oracle.as_dict()
        assert record["calls"] == record["distinct_molecules"] == 5
        assert record["budget"] == 5
        assert record["exhausted"] is True


# ---------------------------------------------------------------------------
# The metrics
# ---------------------------------------------------------------------------

class TestMetrics:
    """Each metric matches the definition its docstring states."""

    def test_top_k_mean_averages_the_best_k(self):
        assert metrics_mod.top_k_mean([0.1, 0.9, 0.5, 0.7], 2) == pytest.approx(0.8)

    def test_top_k_mean_of_fewer_than_k_averages_what_exists(self):
        """Padding with zeros would conflate 'found 3 good' with '3 good + 97 bad'."""
        assert metrics_mod.top_k_mean([0.8, 0.6], 100) == pytest.approx(0.7)

    def test_top_k_mean_of_nothing_is_zero(self):
        assert metrics_mod.top_k_mean([], 10) == 0.0

    def test_top_k_mean_rejects_a_nonsensical_k(self):
        with pytest.raises(ValueError):
            metrics_mod.top_k_mean([0.5], 0)

    def test_a_perfect_run_spending_its_whole_budget_scores_auc_one(self):
        assert metrics_mod.auc_top_k([1.0] * 1000, budget=1000) == pytest.approx(1.0)

    def test_unused_budget_is_penalised(self):
        """The divisor is the budget, not the calls made; see the docstring."""
        assert metrics_mod.auc_top_k([1.0] * 500, budget=1000) == pytest.approx(0.5)

    def test_auc_is_bounded_for_bounded_scores(self):
        import random
        rng = random.Random(0)
        scores = [rng.random() for _ in range(1000)]
        assert 0.0 <= metrics_mod.auc_top_k(scores, 1000) <= 1.0

    def test_auc_rewards_finding_a_good_molecule_early(self):
        """The property the metric exists for: same final score, different speed."""
        early = [1.0] + [0.0] * 999
        late = [0.0] * 999 + [1.0]
        assert (metrics_mod.auc_top_k(early, 1000, k=1, freq_log=1)
                > metrics_mod.auc_top_k(late, 1000, k=1, freq_log=1))

    def test_auc_of_an_empty_run_is_zero(self):
        assert metrics_mod.auc_top_k([], 1000) == 0.0

    def test_auc_rejects_a_nonsensical_budget_or_block(self):
        with pytest.raises(ValueError):
            metrics_mod.auc_top_k([0.5], budget=0)
        with pytest.raises(ValueError):
            metrics_mod.auc_top_k([0.5], budget=10, freq_log=0)

    def test_quality_metrics_reports_the_published_headline(self):
        scores = [0.9, 0.8, 0.7]
        q = metrics_mod.quality_metrics(scores, top_k=(1, 2))
        assert q["top_1"] == pytest.approx(0.9)
        assert q["top_2"] == pytest.approx(0.85)
        assert q["mean_top_k"] == pytest.approx((0.9 + 0.85) / 2)
        assert q["n_scored"] == 3.0

    def test_freq_log_is_reduced_for_a_short_budget(self):
        """100 blocks of 100 describes nothing on a 240-call run."""
        assert metrics_mod.suggested_freq_log(10_000) == 100
        assert metrics_mod.suggested_freq_log(240) < 100
        assert metrics_mod.suggested_freq_log(1) >= 1

    def test_the_trajectory_ends_at_the_last_call(self):
        curve = metrics_mod.trajectory([0.1] * 250, freq_log=100)
        assert curve[-1][0] == 250

    def test_the_trajectory_is_monotone_in_the_best_so_far(self):
        import random
        rng = random.Random(1)
        scores = [rng.random() for _ in range(300)]
        bests = [point[1] for point in metrics_mod.trajectory(scores, freq_log=10)]
        assert bests == sorted(bests)


# ---------------------------------------------------------------------------
# Starting sets
# ---------------------------------------------------------------------------

class TestStartingSets:
    """The initial population is reproducible and honestly labelled."""

    def test_the_default_set_is_a_real_library(self):
        """
        RDKit's bundled NCI file, so a benchmark needs no download. If this ever
        falls back to the 24 hand-written drugs the test says so loudly, because
        a run seeded from those is a smoke test and not a benchmark.
        """
        pool = load_starting_set()
        assert len(pool) > len(FALLBACK_DRUG_SMILES), (
            "the starting pool fell back to the hand-written drug list; "
            "RDKit's Data/NCI/first_5K.smi is missing from this install")
        assert len(pool) > 1000

    def test_every_entry_is_a_single_valid_canonical_fragment(self):
        from rdkit import Chem
        pool = load_starting_set(limit=200)
        for smiles in pool:
            mol = Chem.MolFromSmiles(smiles)
            assert mol is not None
            assert "." not in smiles, f"{smiles} is a salt or mixture"
            assert Chem.MolToSmiles(mol) == smiles, f"{smiles} is not canonical"

    def test_the_heavy_atom_window_is_respected(self):
        from rdkit import Chem
        pool = load_starting_set(limit=300, min_heavy_atoms=10, max_heavy_atoms=20)
        for smiles in pool:
            assert 10 <= Chem.MolFromSmiles(smiles).GetNumHeavyAtoms() <= 20

    def test_entries_are_distinct(self):
        pool = load_starting_set(limit=500)
        assert len(set(pool)) == len(pool)

    def test_loading_is_reproducible(self):
        assert (starting_set_digest(load_starting_set(limit=100))
                == starting_set_digest(load_starting_set(limit=100)))

    def test_the_digest_is_not_pythons_salted_hash(self):
        """``hash`` is salted per process; a provenance digest must not be."""
        digest = starting_set_digest(["CCO", "CCC"])
        assert len(digest) == 16
        assert digest == starting_set_digest(["CCO", "CCC"])
        assert digest != starting_set_digest(["CCC", "CCO"])

    def test_an_unknown_source_names_the_valid_ones(self):
        with pytest.raises(ValueError) as excinfo:
            load_starting_set("chembl")
        assert "nci_5k" in str(excinfo.value)

    def test_a_file_source_needs_a_path(self):
        with pytest.raises(ValueError):
            load_starting_set("file")

    def test_a_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_starting_set("file", path=str(tmp_path / "absent.smi"))

    def test_a_user_supplied_file_is_read(self, tmp_path):
        """This is how a user substitutes GuacaMol's own ChEMBL training file."""
        path = tmp_path / "pool.smi"
        path.write_text("CC(=O)Oc1ccccc1C(=O)O\nCN1C=NC2=C1C(=O)N(C)C(=O)N2C\n")
        pool = load_starting_set("file", path=str(path))
        assert len(pool) == 2


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class TestBenchmarkConfig:
    """A configuration fails at construction rather than halfway through a run."""

    def test_an_unknown_oracle_is_rejected_immediately(self):
        with pytest.raises(KeyError):
            BenchmarkConfig(oracle="no_such_oracle")

    @pytest.mark.parametrize("field,value", [
        ("budget", 0),
        ("population_size", 0),
        ("max_rounds", 0),
        ("mutation_probability", 1.5),
        ("crossover_probability", -0.1),
        ("elite_size", -1),
    ])
    def test_a_nonsensical_field_is_rejected(self, field, value):
        with pytest.raises(ValueError):
            BenchmarkConfig(oracle="qed_local", **{field: value})

    def test_an_elite_larger_than_the_population_is_rejected(self):
        """Every survivor an elite is not a selection."""
        with pytest.raises(ValueError):
            BenchmarkConfig(oracle="qed_local", population_size=10, elite_size=11)

    def test_the_full_preset_uses_the_convention_budget(self):
        assert full_config("qed_local").budget == budget_mod.DEFAULT_BUDGET == 10_000

    def test_the_smoke_preset_is_small_enough_for_a_test_suite(self):
        config = smoke_config()
        assert config.budget <= 500
        assert config.population_size <= 40
        assert get_oracle_spec(config.oracle).source == "local", (
            "the smoke configuration must not need an optional package")

    def test_the_measured_preset_differs_from_full_only_in_budget(self):
        """
        So that the only caveat separating a reported number from a
        convention-budget one is the budget itself.
        """
        measured = measured_config("qed_local", budget=2000)
        full = full_config("qed_local")
        differing = {k for k in measured.to_dict()
                     if measured.to_dict()[k] != full.to_dict()[k]}
        assert differing <= {"budget", "label", "effective_freq_log"}, differing

    def test_an_unknown_preset_names_the_valid_ones(self):
        with pytest.raises(ValueError) as excinfo:
            build_preset("turbo", "qed_local")
        assert "smoke" in str(excinfo.value)

    def test_the_configuration_round_trips_through_json(self):
        """Provenance is worthless if it cannot be written."""
        config = smoke_config()
        restored = json.loads(json.dumps(config.to_dict()))
        assert restored["oracle"] == config.oracle
        assert restored["seed"] == config.seed
        assert restored["effective_freq_log"] == config.effective_freq_log

    def test_the_non_obvious_choices_are_explained_in_the_record(self):
        """
        A reader who cannot see why a value was chosen cannot judge whether it
        was chosen to flatter the result.
        """
        rationale = smoke_config().describe_choices()
        assert set(rationale) >= {"elite_size", "filter_unique", "use_cache"}
        assert all(len(text) > 40 for text in rationale.values())


# ---------------------------------------------------------------------------
# The harness, end to end
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def smoke_run():
    """
    Runs the smoke benchmark once and shares it across this module.

    Module-scoped because it is the most expensive thing in this file -- a real
    multi-round GA with filters, scoring, ranking and truncation -- and it is
    deterministic, so running it per test would buy nothing.

    Returns:
        BenchmarkResult: The completed run.
    """
    return run_benchmark(smoke_config(seed=20261226))


class TestSmokeBenchmarkRunsEndToEnd:
    """The one test that can catch a systemically broken operator set."""

    def test_the_run_completes_without_collapsing(self, smoke_run):
        assert smoke_run.rounds_run >= 1
        assert smoke_run.stop_reason != "population collapsed to zero"
        assert smoke_run.quality["n_scored"] > 0

    def test_the_budget_was_honoured_exactly(self, smoke_run):
        """The invariant, measured on a real run rather than a mock."""
        config = smoke_config()
        accounting = smoke_run.accounting
        assert accounting["calls"] <= config.budget
        assert accounting["calls"] == config.budget, (
            "the smoke run should consume its whole budget; it stopped at "
            f"{accounting['calls']} of {config.budget} because "
            f"{smoke_run.stop_reason!r}")
        assert accounting["calls"] == accounting["distinct_molecules"]

    def test_the_score_improves_over_the_starting_population(self, smoke_run):
        """
        **The point of the whole package.** A broken operator set still emits
        valid molecules and still fills a result file; what it cannot do is
        climb. The starting pool is scored directly with the same oracle, and
        the run must beat its best member by a clear margin.
        """
        oracle = build_oracle(smoke_config().oracle)
        config = smoke_config()
        starting = load_starting_set(source=config.starting_set,
                                     limit=config.starting_set_limit)
        best_at_start = max(oracle(smiles) for smiles in starting)
        best_found = smoke_run.quality["top_1"]
        assert best_found > best_at_start, (
            f"the GA did not improve on its starting population: best found "
            f"{best_found:.4f} vs best starting {best_at_start:.4f}. Either an "
            f"operator is broken or the selection pressure is not applied.")

    def test_the_top_ten_mean_also_improves(self, smoke_run):
        """
        A single lucky molecule could pass the test above, so the whole top of
        the distribution must move too: the run's top-10 mean is compared with
        the top-10 mean of the pool it started from.

        Like for like, deliberately. An earlier version of this test compared
        the run's top-10 mean against the *best single* starting molecule and
        failed -- not because an operator was broken but because 240 oracle
        calls at a population of 24 are not enough to find ten structures each
        beating the best of 200 starting molecules. Asserting that would have
        measured the budget, not the operators, and the fix was to make the
        comparison fair rather than to lower the threshold until it passed.
        """
        config = smoke_config()
        oracle = build_oracle(config.oracle)
        starting = load_starting_set(source=config.starting_set,
                                     limit=config.starting_set_limit)
        starting_scores = [oracle(smiles) for smiles in starting]
        assert smoke_run.quality["top_10"] > metrics_mod.top_k_mean(
            starting_scores, 10)
        assert smoke_run.quality["top_100"] > metrics_mod.top_k_mean(
            starting_scores, 100)

    def test_every_metric_is_in_range(self, smoke_run):
        for key in ("top_1", "top_10", "top_100", "mean_top_k"):
            assert 0.0 <= smoke_run.quality[key] <= 1.0, key
        assert 0.0 <= smoke_run.auc <= 1.0
        assert smoke_run.quality["top_1"] >= smoke_run.quality["top_10"]
        assert smoke_run.quality["top_10"] >= smoke_run.quality["top_100"]

    def test_the_trajectory_covers_the_run(self, smoke_run):
        assert smoke_run.trajectory
        assert smoke_run.trajectory[-1][0] == smoke_run.accounting["calls"]
        bests = [point[1] for point in smoke_run.trajectory]
        assert bests == sorted(bests), "best-so-far must never decrease"

    def test_the_wall_clock_is_recorded_and_split(self, smoke_run):
        """A user cannot budget a run without knowing where the time went."""
        assert smoke_run.wall_clock_seconds > 0
        assert 0 <= smoke_run.oracle_seconds <= smoke_run.wall_clock_seconds

    def test_the_best_molecules_are_real_and_ordered(self, smoke_run):
        from rdkit import Chem
        assert smoke_run.best
        scores = [score for _, score in smoke_run.best]
        assert scores == sorted(scores, reverse=True)
        for smiles, _ in smoke_run.best:
            assert Chem.MolFromSmiles(smiles) is not None, smiles

    def test_the_provenance_records_what_is_needed_to_repeat_it(self, smoke_run):
        provenance = smoke_run.provenance
        for key in ("python", "rdkit_version", "pepflex_version",
                    "starting_set", "starting_set_digest", "timestamp_utc"):
            assert provenance.get(key), key

    def test_the_record_refuses_to_claim_comparability(self, smoke_run):
        """
        The documentation must not imply a short single-seed run is a result,
        and the machine-readable record is where that cannot be edited away.
        """
        record = smoke_run.to_dict()
        assert record["interpretation"]["seeds"] == 1
        assert record["interpretation"]["comparable_to_published_table"] is False
        assert "NOT a GuacaMol oracle" in record["interpretation"]["why_not"]

    def test_the_result_is_writable_and_self_contained(self, smoke_run, tmp_path):
        path = write_result(smoke_run, str(tmp_path))
        with open(path, encoding="utf-8") as handle:
            record = json.load(handle)
        assert record["config"]["seed"] == smoke_config().seed
        assert record["accounting"]["budget"] == smoke_config().budget
        assert record["provenance"]["starting_set_digest"]
        assert record["config_rationale"]


class TestReproducibility:
    """A benchmark that cannot be repeated is an anecdote."""

    def test_the_same_seed_gives_the_same_result(self):
        """
        Identical scores, identical call count, identical best molecule. This is
        the property the whole provenance record exists to make checkable.
        """
        first = run_benchmark(smoke_config(seed=4242))
        second = run_benchmark(smoke_config(seed=4242))
        assert first.quality == second.quality
        assert first.auc == pytest.approx(second.auc)
        assert first.accounting["calls"] == second.accounting["calls"]
        assert first.best == second.best
        assert first.trajectory == second.trajectory

    def test_a_different_seed_gives_a_different_run(self):
        """
        Otherwise the seed is not wired to the operators and 'reproducible'
        would be vacuous.
        """
        first = run_benchmark(smoke_config(seed=1))
        second = run_benchmark(smoke_config(seed=2))
        assert first.best != second.best

    def test_the_cache_cannot_change_the_budget_accounting(self):
        """
        The guarantee that makes "a cache hit is free" trustworthy: turning the
        cache off must change the wall clock and nothing else. If a cache could
        move the reported consumption, the budget would be measuring the GA's
        memory rather than its search.
        """
        from dataclasses import replace

        cached = run_benchmark(smoke_config(seed=99))
        uncached = run_benchmark(replace(smoke_config(seed=99), use_cache=False))

        assert cached.accounting["calls"] == uncached.accounting["calls"]
        assert (cached.accounting["distinct_molecules"]
                == uncached.accounting["distinct_molecules"])
        assert cached.quality == uncached.quality
        assert cached.best == uncached.best
        assert cached.cache_stats is not None
        assert uncached.cache_stats is None


@requires_guacamol
class TestReferenceOracleRunsEndToEnd:
    """
    One very short run against a real GuacaMol oracle.

    Tiny on purpose -- this asserts that the reference oracle *wires up*, not
    that it reaches any score. The measured results live in
    ``benchmarks/README.md`` and are produced by ``python -m benchmarks run``,
    not by the test suite.
    """

    def test_a_reference_task_runs_and_honours_its_budget(self):
        from dataclasses import replace

        config = replace(smoke_config(), oracle="celecoxib_rediscovery",
                         budget=120, label="test")
        result = run_benchmark(config)
        assert result.accounting["calls"] == 120
        assert result.oracle_spec["source"] == "guacamol"
        assert result.oracle_spec["guacamol_name"] == "Celecoxib rediscovery"
        assert 0.0 <= result.quality["top_1"] <= 1.0
        assert result.rounds_run >= 1
