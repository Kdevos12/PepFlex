# -*- coding: utf-8 -*-

"""
Tests for :mod:`pepflex.molecule.filters`.

The molecules used here are real and their descriptors are asserted against
values computed with RDKit, not merely checked for being finite: a filter that
silently returns the wrong number is worse than one that crashes.
"""

import logging

import pandas as pd
import pytest

from pepflex.core.evaluator import Evaluator
from pepflex.molecule import filters as F
from pepflex.molecule.molecule import Molecule

# --- Reference structures ---------------------------------------------------

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"
PARACETAMOL = "CC(=O)Nc1ccc(O)cc1"
IBUPROFEN = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
SODIUM_BENZOATE = "[Na+].[O-]C(=O)c1ccccc1"
BENZENE = "c1ccccc1"
QUINONE = "O=C1C=CC(=O)C=C1"           # PAINS: quinone_A(370)
CATECHOL = "Oc1ccccc1O"                # PAINS: catechol_A(92)
#: A deliberately oversized, greasy-free peptide-like chain: 12 glycines.
OVERSIZED_PEPTIDE = "NCC(=O)" * 11 + "NCC(=O)O"

DRUGS = [ASPIRIN, CAFFEINE, PARACETAMOL, IBUPROFEN]


# --- Descriptors ------------------------------------------------------------

@pytest.mark.parametrize(
    "smiles,heavy,mw,clogp,hbd,hba,tpsa,rot",
    [
        (ASPIRIN, 13, 180.16, 1.31, 1, 3, 63.60, 2),
        (CAFFEINE, 14, 194.19, -1.03, 0, 3, 61.82, 0),
        (PARACETAMOL, 11, 151.16, 1.35, 2, 2, 49.33, 1),
        (IBUPROFEN, 15, 206.28, 3.07, 1, 1, 37.30, 4),
    ],
)
def test_compute_properties_matches_known_values(smiles, heavy, mw, clogp,
                                                 hbd, hba, tpsa, rot):
    """Descriptors of four known drugs match their RDKit reference values."""
    properties = F.compute_properties(smiles)
    assert properties["num_heavy_atoms"] == heavy
    assert properties["molecular_weight"] == pytest.approx(mw, abs=0.01)
    assert properties["clogp"] == pytest.approx(clogp, abs=0.01)
    assert properties["hbd"] == hbd
    assert properties["hba"] == hba
    assert properties["tpsa"] == pytest.approx(tpsa, abs=0.01)
    assert properties["rotatable_bonds"] == rot
    assert properties["num_fragments"] == 1


def test_compute_properties_on_invalid_smiles_is_empty():
    """An unparseable SMILES yields no properties rather than raising."""
    assert F.compute_properties("not_a_molecule") == {}
    assert F.compute_properties("C1CC") == {}


def test_compute_properties_accepts_molecule_objects():
    """Predicates and descriptors accept a Molecule as well as a string."""
    molecule = Molecule(ASPIRIN)
    assert F.compute_properties(molecule)["num_heavy_atoms"] == 13
    assert F.is_single_fragment(molecule) is True
    assert F.inchikey_of(molecule) == "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"


# --- Validity and fragments -------------------------------------------------

def test_validity_predicate():
    """RDKit-parseable structures pass and broken ones fail."""
    assert F.is_valid(ASPIRIN) is True
    assert F.is_valid("c1ccccc") is False
    assert F.is_valid("") is False
    assert F.is_valid(None) is False


def test_sodium_benzoate_is_rejected_as_multi_fragment():
    """A salt form is valid but must be rejected as a mixture."""
    assert F.is_valid(SODIUM_BENZOATE) is True
    assert F.is_single_fragment(SODIUM_BENZOATE) is False
    assert F.compute_properties(SODIUM_BENZOATE)["num_fragments"] == 2
    for smiles in DRUGS:
        assert F.is_single_fragment(smiles) is True


# --- Heavy-atom bounds ------------------------------------------------------

def test_heavy_atom_bounds_default_window():
    """The default 8-40 window rejects benzene below and a 12-mer above."""
    assert F.DEFAULT_MIN_HEAVY_ATOMS == 8
    assert F.DEFAULT_MAX_HEAVY_ATOMS == 40
    assert F.compute_properties(BENZENE)["num_heavy_atoms"] == 6
    assert F.in_heavy_atom_range(BENZENE) is False
    assert F.compute_properties(OVERSIZED_PEPTIDE)["num_heavy_atoms"] == 49
    assert F.in_heavy_atom_range(OVERSIZED_PEPTIDE) is False
    for smiles in DRUGS:
        assert F.in_heavy_atom_range(smiles) is True


def test_heavy_atom_bounds_are_inclusive_and_overridable():
    """The bounds are inclusive and can be widened per call."""
    assert F.in_heavy_atom_range(BENZENE, min_heavy_atoms=6) is True
    assert F.in_heavy_atom_range(BENZENE, min_heavy_atoms=7) is False
    assert F.in_heavy_atom_range(OVERSIZED_PEPTIDE, 8, 49) is True
    assert F.in_heavy_atom_range(OVERSIZED_PEPTIDE, 8, 48) is False


# --- Property profile -------------------------------------------------------

def test_default_profile_accepts_drugs_and_rejects_the_peptide():
    """The default drug-like envelope passes four drugs and fails a 12-mer."""
    for smiles in DRUGS:
        assert F.passes_property_profile(smiles) is True, smiles
    assert F.passes_property_profile(OVERSIZED_PEPTIDE) is False


def test_profile_violations_name_the_offending_bounds():
    """Violations are reported individually so a user can see what failed."""
    properties = F.compute_properties(OVERSIZED_PEPTIDE)
    violations = F.DEFAULT_PROFILE.violations(properties)
    offenders = {message.split("=")[0] for message in violations}
    # MW 702, cLogP -10.5, HBD 13, HBA 13, TPSA 390, 23 rotatable bonds.
    assert offenders == {"molecular_weight", "clogp", "hbd", "hba", "tpsa",
                         "rotatable_bonds"}
    assert properties["molecular_weight"] == pytest.approx(702.67, abs=0.1)
    assert properties["rotatable_bonds"] == 23


def test_caffeine_sits_near_the_clogp_lower_bound():
    """cLogP has a lower bound too, and caffeine is what calibrates it."""
    assert F.compute_properties(CAFFEINE)["clogp"] == pytest.approx(-1.03, abs=0.01)
    assert F.DEFAULT_PROFILE.clogp == (-2.0, 5.0)
    assert F.passes_property_profile(CAFFEINE) is True
    # A -1.0 lower bound, the obvious choice, would have rejected caffeine.
    assert F.passes_property_profile(
        CAFFEINE, F.DEFAULT_PROFILE.with_bounds(clogp=(-1.0, 5.0))) is False
    strict = F.DEFAULT_PROFILE.with_bounds(clogp=(0.0, 5.0))
    assert F.passes_property_profile(CAFFEINE, strict) is False
    assert F.passes_property_profile(IBUPROFEN, strict) is True


def test_shipped_profiles_differ_as_documented():
    """The fragment profile is tighter than drug-like; ibuprofen shows it."""
    assert F.FRAGMENT_PROFILE.molecular_weight == (100.0, 300.0)
    assert F.passes_property_profile(IBUPROFEN, F.FRAGMENT_PROFILE) is False
    assert F.passes_property_profile(PARACETAMOL, F.FRAGMENT_PROFILE) is True
    assert F.passes_property_profile(IBUPROFEN, F.LEAD_LIKE_PROFILE) is True


def test_profile_is_frozen_and_overrides_are_validated():
    """A profile cannot be mutated in place and rejects unknown field names."""
    with pytest.raises(Exception):
        F.DEFAULT_PROFILE.molecular_weight = (0.0, 1.0)
    with pytest.raises(TypeError):
        F.DEFAULT_PROFILE.with_bounds(molecular_weigth=(0.0, 1.0))
    widened = F.DEFAULT_PROFILE.with_bounds(molecular_weight=(50.0, 800.0))
    assert widened.molecular_weight == (50.0, 800.0)
    assert F.DEFAULT_PROFILE.molecular_weight == (100.0, 500.0)


def test_open_ended_bounds_are_allowed():
    """A None bound disables that side of the comparison."""
    profile = F.PropertyProfile(molecular_weight=(None, None), clogp=(None, 5.0),
                                hbd=(None, None), hba=(None, None),
                                tpsa=(None, None), rotatable_bonds=(None, None),
                                name="mw-free")
    assert F.passes_property_profile(OVERSIZED_PEPTIDE, profile) is True


# --- Synthetic accessibility ------------------------------------------------

@pytest.mark.skipif(not F.sa_score_available(),
                    reason="RDKit Contrib SA_Score is unavailable in this build")
def test_sa_score_known_values():
    """SA scores match the Ertl-Schuffenhauer reference implementation."""
    assert F.sa_score(ASPIRIN) == pytest.approx(1.58, abs=0.02)
    assert F.sa_score(CAFFEINE) == pytest.approx(2.30, abs=0.02)
    assert F.sa_score(PARACETAMOL) == pytest.approx(1.42, abs=0.05)
    # Aspirin is trivially accessible; a strained polycycle is not.
    hard = F.sa_score("C1C2C3C4C1C1C2C3C41")
    assert hard is not None and hard > F.sa_score(ASPIRIN) + 2.0


@pytest.mark.skipif(not F.sa_score_available(),
                    reason="RDKit Contrib SA_Score is unavailable in this build")
def test_sa_filter_threshold():
    """The SA filter keeps easy molecules and drops a hard one."""
    assert F.passes_sa_score(ASPIRIN) is True
    assert F.passes_sa_score(ASPIRIN, max_sa_score=1.0) is False
    assert F.passes_sa_score("C1C2C3C4C1C1C2C3C41", max_sa_score=4.0) is False


def test_sa_filter_degrades_gracefully_and_rejects_invalid(monkeypatch):
    """Without the Contrib module every valid molecule passes, invalid ones do not."""
    monkeypatch.setattr(F, "_SASCORER", None)
    monkeypatch.setattr(F, "_SASCORER_TRIED", True)
    assert F.sa_score(ASPIRIN) is None
    assert F.passes_sa_score(ASPIRIN, max_sa_score=0.0) is True
    assert F.passes_sa_score("not_a_molecule") is False


# --- Structural alerts ------------------------------------------------------

def test_pains_hits_are_detected():
    """Known PAINS classes are matched and named by RDKit's catalog."""
    assert F.structural_alerts(QUINONE) == ["quinone_A(370)"]
    assert F.structural_alerts(CATECHOL) == ["catechol_A(92)"]
    assert F.passes_structural_alerts(QUINONE) is False
    assert F.passes_structural_alerts(CATECHOL) is False


def test_drugs_are_pains_clean():
    """The four reference drugs match no PAINS pattern."""
    for smiles in DRUGS:
        assert F.structural_alerts(smiles) == [], smiles
        assert F.passes_structural_alerts(smiles) is True


def test_brenk_is_stricter_than_pains_and_opt_in():
    """BRENK flags aspirin and paracetamol, which is why it is not a default."""
    assert F.DEFAULT_ALERT_CATALOGS == ("PAINS",)
    assert "phenol_ester" in F.structural_alerts(ASPIRIN, ("BRENK",))
    assert "hydroquinone" in F.structural_alerts(PARACETAMOL, ("BRENK",))
    assert F.structural_alerts(CAFFEINE, ("PAINS", "BRENK")) == []


def test_unknown_catalog_name_raises():
    """A typo in a catalog name fails loudly instead of silently filtering nothing."""
    with pytest.raises(ValueError, match="Unknown RDKit filter catalog"):
        F.structural_alerts(ASPIRIN, ("PAONS",))


# --- Uniqueness -------------------------------------------------------------

def test_uniqueness_filter_accepts_each_inchikey_once():
    """Tautologically identical structures written differently collapse to one."""
    unique = F.UniquenessFilter()
    assert unique(ASPIRIN) is True
    assert unique("O=C(O)c1ccccc1OC(C)=O") is False  # same molecule, other SMILES
    assert unique(CAFFEINE) is True
    assert len(unique.seen) == 2
    unique.reset()
    assert unique(ASPIRIN) is True


def test_uniqueness_filter_respects_a_preexisting_pool():
    """InChIKeys already in the pool are rejected on first sight."""
    unique = F.UniquenessFilter(seen=[Molecule(ASPIRIN).inchikey])
    assert unique(ASPIRIN) is False
    assert unique(CAFFEINE) is True


# --- FilterPipeline ---------------------------------------------------------

def test_filter_pipeline_counts_which_filter_rejected_what():
    """The per-filter tally identifies the filter that ate the population."""
    pipeline = F.default_filter_pipeline()
    survivors = pipeline.filter([
        ASPIRIN,              # passes
        SODIUM_BENZOATE,      # multi-fragment
        BENZENE,              # too small
        OVERSIZED_PEPTIDE,    # too large
        QUINONE,              # 8 heavy atoms, passes size: PAINS hit
        CATECHOL,             # 8 heavy atoms, passes size: PAINS hit
        ASPIRIN,              # duplicate
        CAFFEINE,             # passes
    ])
    assert survivors == [ASPIRIN, CAFFEINE]
    counts = pipeline.rejection_counts
    assert counts["single_fragment"] == 1
    assert counts["heavy_atoms"] == 2          # benzene (6), the 12-mer (49)
    assert counts["structural_alerts"] == 2    # quinone, catechol
    assert counts["uniqueness"] == 1           # second aspirin
    assert pipeline.n_seen == 8
    assert pipeline.n_passed == 2
    assert sum(counts.values()) == pipeline.n_seen - pipeline.n_passed


def test_filter_pipeline_report_and_reset():
    """The report is human-readable and reset clears counters and memory."""
    pipeline = F.default_filter_pipeline()
    pipeline.filter([ASPIRIN, SODIUM_BENZOATE])
    report = pipeline.report()
    assert "1/2 passed" in report
    assert "rejected by single_fragment: 1" in report
    pipeline.reset_counts()
    assert pipeline.n_seen == 0
    assert all(count == 0 for count in pipeline.rejection_counts.values())
    assert pipeline.filter([ASPIRIN]) == [ASPIRIN]  # uniqueness memory cleared


def test_filter_pipeline_rejects_duplicate_names_and_non_callables():
    """Pipeline construction errors are programming errors and raise."""
    pipeline = F.FilterPipeline()
    pipeline.add("validity", F.is_valid)
    with pytest.raises(KeyError):
        pipeline.add("validity", F.is_valid)
    with pytest.raises(TypeError):
        pipeline.add("nope", "not callable")


def test_filter_pipeline_treats_a_raising_predicate_as_a_rejection():
    """A broken predicate rejects rather than crashing the GA."""
    def explode(_obj):
        raise RuntimeError("boom")

    pipeline = F.FilterPipeline().add("explode", explode)
    assert pipeline(ASPIRIN) is False
    assert pipeline.rejection_counts["explode"] == 1


def test_pipeline_can_be_configured_without_stateful_or_expensive_filters():
    """Uniqueness, SA and alerts can each be switched off."""
    pipeline = F.default_filter_pipeline(max_sa_score=None, alert_catalogs=(),
                                         unique=False)
    assert [name for name, _ in pipeline.filters] == [
        "validity", "single_fragment", "heavy_atoms", "properties"]
    assert pipeline.filter([ASPIRIN, ASPIRIN]) == [ASPIRIN, ASPIRIN]


# --- DataFrame pipeline steps ----------------------------------------------

def _frame(smiles_list):
    """
    Builds the kind of frame ``Evaluator`` step E0 produces.

    Args:
        smiles_list (list): SMILES strings, one per row.

    Returns:
        pandas.DataFrame: The serialized molecules.
    """
    return pd.DataFrame([Molecule(s).to_dict() for s in smiles_list])


def test_dataframe_steps_drop_the_expected_rows():
    """Each step is a DataFrame -> DataFrame function dropping only its own rows."""
    df = _frame([ASPIRIN, SODIUM_BENZOATE, BENZENE, OVERSIZED_PEPTIDE, CAFFEINE])

    after_validity = F.validity_step()(df)
    assert len(after_validity) == 4
    assert SODIUM_BENZOATE not in set(after_validity["smiles"])

    after_size = F.heavy_atom_step()(after_validity)
    assert sorted(after_size["num_heavy_atoms"]) == [13, 14]

    after_properties = F.property_step()(after_size)
    assert len(after_properties) == 2
    assert list(after_properties.index) == [0, 1]


def test_structural_alert_step_drops_pains_rows():
    """The alert step removes a PAINS hit and keeps clean drugs."""
    df = _frame([ASPIRIN, QUINONE, CAFFEINE])
    kept = F.structural_alert_step()(df)
    assert set(kept["smiles"]) == {Molecule(ASPIRIN).smiles, Molecule(CAFFEINE).smiles}


def test_uniqueness_step_uses_the_exported_inchikey_column():
    """Deduplication reuses the inchikey column Molecule already exports."""
    df = _frame([ASPIRIN, CAFFEINE, ASPIRIN])
    assert "inchikey" in df.columns
    kept = F.uniqueness_step()(df)
    assert len(kept) == 2
    assert kept["inchikey"].tolist() == [Molecule(ASPIRIN).inchikey,
                                         Molecule(CAFFEINE).inchikey]


def test_uniqueness_step_is_stateful_across_calls():
    """A step instance remembers keys between rounds, as a pool filter must."""
    step = F.uniqueness_step()
    assert len(step(_frame([ASPIRIN, CAFFEINE]))) == 2
    assert len(step(_frame([ASPIRIN, PARACETAMOL]))) == 1


def test_uniqueness_step_recomputes_when_the_column_is_missing():
    """A bare SMILES frame is deduplicated by recomputing the InChIKey."""
    df = pd.DataFrame({"smiles": [ASPIRIN, "O=C(O)c1ccccc1OC(C)=O", CAFFEINE]})
    assert len(F.uniqueness_step()(df)) == 2


def test_steps_report_dropped_rows_in_the_log(caplog):
    """Every step logs how many rows it dropped, which is how a GA is debugged."""
    df = _frame([ASPIRIN, SODIUM_BENZOATE, BENZENE])
    with caplog.at_level(logging.INFO, logger="pepflex.molecule.filters"):
        F.validity_step()(df)
        F.heavy_atom_step()(df)
    messages = [record.getMessage() for record in caplog.records]
    assert any("filter_validity_single_fragment' dropped 1/3" in m for m in messages)
    # Only benzene is out of range here: sodium benzoate has 10 heavy atoms and
    # is caught by the validity/fragment step, not by the size step.
    assert any("filter_heavy_atoms' dropped 1/3" in m for m in messages)


def test_step_on_an_empty_frame_is_a_no_op():
    """An empty population passes through without raising."""
    empty = pd.DataFrame()
    assert F.validity_step()(empty).empty
    assert F.uniqueness_step()(empty).empty


def test_step_with_a_missing_column_raises_clearly():
    """A misnamed SMILES column is a configuration error and fails loudly."""
    df = pd.DataFrame({"structure": [ASPIRIN]})
    with pytest.raises(KeyError, match="needs column 'smiles'"):
        F.validity_step()(df)


def test_make_dataframe_step_names_itself_for_the_evaluator():
    """Steps carry a __name__, which Evaluator uses to label them."""
    step = F.make_dataframe_step(F.is_valid, "my_filter")
    assert step.__name__ == "my_filter"
    assert F.property_step(F.FRAGMENT_PROFILE).__name__ == "filter_properties_fragment"
    assert F.structural_alert_step(("PAINS", "BRENK")).__name__ == "filter_alerts_BRENK_PAINS"


# --- Integration with the real Evaluator ------------------------------------

def test_filters_run_as_steps_inside_a_real_evaluator():
    """
    The filters plug into the existing Evaluator with no extra machinery.

    This is the claim of section 3.4 of the design note, tested end to end: the
    filter steps are passed as the ``evaluation_pipeline`` of a genuine
    ``Evaluator``, and the ranker only ever sees the survivors.
    """
    population = [Molecule(s) for s in
                  [ASPIRIN, SODIUM_BENZOATE, BENZENE, OVERSIZED_PEPTIDE,
                   QUINONE, CAFFEINE, ASPIRIN]]

    def rank_by_heavy_atoms(df):
        """Ranks survivors by heavy-atom count, descending."""
        ordered = df.sort_values("num_heavy_atoms", ascending=False)
        return (list(ordered["smiles"]), list(ordered["num_heavy_atoms"]))

    evaluator = Evaluator(evaluation_pipeline=F.default_filter_steps(),
                          ranker_function=rank_by_heavy_atoms)
    ranked, scores = evaluator.evaluate(population, round_identifier="test")

    assert ranked == [Molecule(CAFFEINE).smiles, Molecule(ASPIRIN).smiles]
    assert scores == [14, 13]


def test_evaluator_pipeline_order_is_cheapest_first():
    """The default step list runs parsing before the SMARTS catalogs."""
    names = [step.__name__ for step in F.default_filter_steps()]
    assert names[0] == "filter_validity_single_fragment"
    assert names.index("filter_heavy_atoms") < names.index("filter_properties_default")
    assert names.index("filter_properties_default") < names.index("filter_alerts_PAINS")
    assert names[-1] == "filter_uniqueness"


def test_filter_steps_can_be_combined_with_a_scoring_step():
    """A filter pipeline composes with an ordinary scoring step."""
    def score(df):
        """Adds a trivial score column."""
        df = df.copy()
        df["score"] = df["smiles"].apply(lambda s: F.compute_properties(s)["clogp"])
        return df

    evaluator = Evaluator(
        evaluation_pipeline=F.default_filter_steps() + [score],
        ranker_function=lambda df: (list(df["smiles"]), list(df["score"])),
    )
    ranked, scores = evaluator.evaluate([Molecule(s) for s in (IBUPROFEN, BENZENE)])
    assert ranked == [Molecule(IBUPROFEN).smiles]
    assert scores[0] == pytest.approx(3.07, abs=0.01)


# --- Unstable functional groups ---------------------------------------------
#
# The two-directional self-test. A one-directional one is worthless here: a
# table of reject patterns trivially catches everything if it is written
# loosely enough, and the expensive failure is the *false positive* that
# silently deletes a user's legitimate chemistry. So both directions are
# asserted, and the known-bad probes are the actual molecules that motivated
# the table rather than invented ones.

#: Marketed drugs and stable reference motifs that must NOT be flagged. Each
#: one either is a drug or is a motif a naive version of one of the patterns
#: would wrongly catch; the comment says which pattern it guards.
UNSTABLE_FILTER_MUST_PASS = [
    ASPIRIN, CAFFEINE, PARACETAMOL, IBUPROFEN,
    "NC1=NC2=C(S1)C=C(OC(F)(F)F)C=C2",   # riluzole: OCF3, geminal_polyhalide
    "O=[N+]([O-])c1ccccc1",              # nitro, charge-separated: N_O_single_bond
    "C[n+]1ccccc1[O-]",                  # aromatic N-oxide: N_O_single_bond
    "NC(=N)N",                           # guanidine: aminal, imine_acyclic
    "CC(=N)N",                           # amidine: imine_acyclic
    "CC(=O)NN",                          # acylhydrazide: hydrazine_NN
    "CS(=O)(=O)NN",                      # sulfonylhydrazide: hydrazine_NN
    "FC(F)(F)c1ccccc1",                  # plain CF3: geminal_polyhalide
    "Oc1ccccc1",                         # phenol: enol_isolated
    "CC(=O)NC",                          # amide: thiocarbonyl, imine_acyclic
    "OCC(O)CO",                          # glycerol: gem_diol
    "c1ccc2[nH]cnc2c1",                  # benzimidazole C2-H: aminal
    "CC(=NO)C",                          # oxime: imine_acyclic
    "CC(=NN)C",                          # hydrazone: imine_acyclic
    "OB(O)c1ccccc1",                     # boronic acid: silicon_boron_...
    "COP(=O)(OC)OC",                     # phosphate triester: ...phosphorus_odd
    "NCC(N)C",                           # 1,2-diamine: NOT an aminal
    "COC(=O)c1ccc(cc1)C1N(CCc2c(C)[nH]c3ccccc23)C(=O)C(O)=C1C(C)=O",
                                          # a vinylogous acid: enol_isolated
    "COc1ccc2cc1-c1ccccc1C2",            # biaryl, no 3-ring: arene_in_three...
]

#: Known-bad probes, each mapped to the rule that must catch it. The first
#: three are real Pareto-front members from the run that motivated the table;
#: the last two are real front members from a later run whose own 31-pattern
#: filter did **not** catch them, which is why those two patterns exist.
UNSTABLE_FILTER_MUST_CATCH = {
    "CN1CC[C@@]1(OO)c1ccccc1": "peroxide_OO",
    "N[C@H]1C(=O)OOC1O": "peroxide_OO",
    "Cc1ccccc1O[C@H](CSN)c1cccc(N)c1": "sulfenamide_SN",
    "O[C@H](c1ccccc1)[C@@H](Cl)OCCN": "alpha_halo_ether",
    "CNCCC(Nc1cc2c3c1c23)Oc1ccccc1OC": "arene_in_three_membered_ring",
    "CN(C)CN(C)C": "aminal",
    "OC(O)c1ccccc1": "gem_diol",
    "NNc1ccccc1": "hydrazine_NN",
    "CC(=S)N": "thiocarbonyl",
    "CCS": "thiol_free",
    "CONC": "N_O_single_bond",
    "CC(=O)OC(C)=O": "anhydride",
    "CSSC": "disulfide_SS",
    "C1OC1C": "epoxide_aziridine",
    "CC=NCC": "imine_acyclic",
    "OC(C)(N)C": "hemiaminal",
    "CC(=O)Cl": "acyl_halide",
    "CS(=O)(=O)Cl": "sulfonyl_halide",
}


@pytest.mark.parametrize("smiles", UNSTABLE_FILTER_MUST_PASS)
def test_no_false_positive_on_a_drug_or_a_stable_motif(smiles):
    """
    Direction one: the filter must not delete legitimate chemistry.

    This is the expensive direction. A pattern that flags a marketed drug is a
    bad pattern, not a finding, and the campaign that built this table caught
    exactly that in one of its own additions by running this assertion.
    """
    assert F.unstable_groups(smiles) == [], smiles


@pytest.mark.parametrize("smiles,expected", sorted(UNSTABLE_FILTER_MUST_CATCH.items()))
def test_the_motifs_that_motivated_the_table_are_caught(smiles, expected):
    """Direction two: every known-bad motif is caught, by name."""
    hits = F.unstable_groups(smiles)
    assert expected in hits, (smiles, hits)
    assert not F.is_chemically_plausible(smiles)


def test_every_rule_smarts_compiles():
    """A table entry whose SMARTS does not compile is a silent hole."""
    from rdkit import Chem

    for rule in F.UNSTABLE_GROUP_RULES:
        assert Chem.MolFromSmarts(rule.smarts) is not None, rule.name
        assert rule.note.strip(), rule.name
    assert len(F.UNSTABLE_GROUP_NAMES) == len(set(F.UNSTABLE_GROUP_NAMES))
    assert set(F.UNSTABLE_GROUP_RULES_BY_NAME) == set(F.UNSTABLE_GROUP_NAMES)


def test_an_unparseable_structure_is_distinguishable_from_a_clean_one():
    """'Could not be read' is not 'carries no unstable group'."""
    assert F.unstable_groups("not a molecule") == ["unparseable"]
    assert F.unstable_groups(ASPIRIN) == []
    assert not F.is_chemically_plausible("not a molecule")


def test_rules_can_be_narrowed_by_name_and_replaced_wholesale():
    """The table is user-overridable, which a reject table has to be."""
    peroxide = "CN1CC[C@@]1(OO)c1ccccc1"
    assert F.unstable_groups(peroxide, rule_names=["aminal"]) == []
    assert F.unstable_groups(peroxide, rule_names=["peroxide_OO"]) == ["peroxide_OO"]
    only_thiols = (F.UNSTABLE_GROUP_RULES_BY_NAME["thiol_free"],)
    assert F.unstable_groups(peroxide, rules=only_thiols) == []
    assert F.unstable_groups("CCS", rules=only_thiols) == ["thiol_free"]
    with pytest.raises(KeyError, match="Unknown unstable-group rule"):
        F.unstable_groups(ASPIRIN, rule_names=["no_such_rule"])


def test_the_unstable_group_step_drops_only_the_implausible_rows():
    """The step is an ordinary ``DataFrame -> DataFrame`` Evaluator step."""
    frame = pd.DataFrame({"smiles": [ASPIRIN, "CN1CC[C@@]1(OO)c1ccccc1",
                                     IBUPROFEN, "CC(=O)Cl"]})
    step = F.unstable_group_step()
    assert step.__name__ == "filter_unstable_groups"
    kept = step(frame)
    assert list(kept["smiles"]) == [ASPIRIN, IBUPROFEN]


def test_the_unstable_group_step_is_in_the_default_set_and_can_be_turned_off():
    """
    The default changed; both halves of that are asserted.

    It runs after the cheap property and alert steps and before uniqueness, so
    the SMARTS pass only sees rows that already cleared the arithmetic.
    """
    names = [step.__name__ for step in F.default_filter_steps()]
    assert "filter_unstable_groups" in names
    assert names.index("filter_alerts_PAINS") < names.index("filter_unstable_groups")
    assert names.index("filter_unstable_groups") < names.index("filter_uniqueness")
    without = [step.__name__ for step in
               F.default_filter_steps(reject_unstable_groups=False)]
    assert "filter_unstable_groups" not in without


def test_the_default_pipeline_rejects_what_pains_and_properties_do_not():
    """
    The measured gap, as one assertion.

    A peroxide inside the property envelope, with no PAINS alert and a low SA
    score, passed every guard rail this module shipped. That is the defect:
    the three filters in front of it could not express "this is not a
    molecule anyone can make".
    """
    peroxide = "CN1CC[C@@]1(OO)c1ccccc1"
    assert F.passes_structural_alerts(peroxide)
    assert F.passes_property_profile(peroxide)
    assert F.passes_sa_score(peroxide)
    assert not F.is_chemically_plausible(peroxide)

    frame = pd.DataFrame({"smiles": [peroxide, ASPIRIN]})
    for step in F.default_filter_steps(reject_unstable_groups=False):
        frame = step(frame)
    assert peroxide in set(frame["smiles"])

    frame = pd.DataFrame({"smiles": [peroxide, ASPIRIN]})
    for step in F.default_filter_steps():
        frame = step(frame)
    assert peroxide not in set(frame["smiles"])


def test_the_audit_counts_every_rule_including_the_zeros():
    """A stable table is what makes two runs' numbers comparable."""
    result = F.unstable_group_audit([ASPIRIN, "CN1CC[C@@]1(OO)c1ccccc1", "CCS"])
    assert result["n_total"] == 3
    assert result["n_flagged"] == 2
    assert result["counts"]["peroxide_OO"] == 1
    assert result["counts"]["thiol_free"] == 1
    assert result["counts"]["anhydride"] == 0
    assert set(result["counts"]) == set(F.UNSTABLE_GROUP_NAMES)
    assert {entry["smiles"] for entry in result["flagged"]} == {
        "CN1CC[C@@]1(OO)c1ccccc1", "CCS"}
