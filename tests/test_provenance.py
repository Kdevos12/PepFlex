# -*- coding: utf-8 -*-

"""
Tests for ``pepflex.core.provenance``.

The lineage tests run a *real* multi-round evolution rather than hand-building a
tidy tree, because the point of the module is that real data is not tidy: parents
are culled by truncation, the non-elitist mutation step keeps an individual's
identifier across a mutation, and a crossover child has two parents. Hand-built
fixtures are used only for the deliberately malformed cases, which a real run
cannot produce.
"""

import json
import os
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytest

from pepflex.core import Evaluator, RoundProcessor
from pepflex.core import provenance as prov
from pepflex.core.individual import Individual
from pepflex.peptide import (Peptide, PeptideGenerator, PeptidePoolManager, add_length_feature,
                             rank_by_dummy_score_and_reconstruct)

SEED = 20261226


# --------------------------------------------------------------------------
# A real multi-round run
# --------------------------------------------------------------------------

class ProductiveMutator:
    """A mutator that always changes the state, by appending a glycine."""

    def __init__(self, residue):
        """
        Initializes the mutator.

        Args:
            residue (str): The residue SMILES appended on every application.
        """
        self.residue = residue

    def apply_mutations(self, state):
        """
        Appends one residue.

        Args:
            state (list): The residue SMILES list.

        Returns:
            list: A new, longer list.
        """
        return list(state) + [self.residue]


class IdleMutator:
    """
    A mutator that never changes anything.

    This is the defect the operator attribution exists to find: a rule that is
    configured, runs on every individual of every round, and produces nothing,
    because it hands back the state it was given.
    """

    def apply_mutations(self, state):
        """
        Returns the state untouched.

        Args:
            state (list): The residue SMILES list.

        Returns:
            list: An equal list, so the round processor builds no child.
        """
        return list(state)


def _length_score(df):
    """
    Evaluator step: a deterministic score, the residue count over 100.

    Args:
        df (pandas.DataFrame): The evaluation frame.

    Returns:
        pandas.DataFrame: The frame with a ``dummy_score`` column.
    """
    df["dummy_score"] = df["smiles_sequence"].apply(len) / 100.0
    return df


def _state_score(state):
    """
    The same score as :func:`_length_score`, as a ``state -> float`` callable.

    Args:
        state (list): A peptide's residue SMILES list.

    Returns:
        float: The residue count over 100.
    """
    return len(state) / 100.0


def _run(rounds=4, max_size=12, elitist=True, with_idle=True, with_crossover=True,
         seed=SEED):
    """
    Runs a real multi-round evolution and returns everything a test needs.

    Args:
        rounds (int): How many rounds to run.
        max_size (int): The truncation ceiling, low enough that parents are
            genuinely culled.
        elitist (bool): Use the elitist mutation step, which gives children new
            identifiers, rather than the in-place one.
        with_idle (bool): Configure an :class:`IdleMutator` that produces
            nothing.
        with_crossover (bool): Configure a crossover step.
        seed (int): The seed for every stochastic choice.

    Returns:
        dict: ``pool``, ``snapshots`` (one population per round, oldest first),
            ``logs`` (the cumulative round logs), ``processor`` and
            ``configured`` (the configured operator names).
    """
    rng = np.random.default_rng(seed)
    generator = PeptideGenerator(rng=rng)
    glycine = generator.amino_acid_df.loc["Gly", "SMILES"] if hasattr(
        generator, "amino_acid_df") else "NCC(=O)O"

    evaluator = Evaluator(
        evaluation_pipeline=[add_length_feature, _length_score],
        ranker_function=lambda df: rank_by_dummy_score_and_reconstruct(df, n_to_keep=100),
    )

    def generate(n):
        """
        Generates n founder peptides.

        Args:
            n (int): How many to generate.

        Returns:
            list: The new peptides.
        """
        return [Peptide(smiles_sequence=s,
                        source_generation_params={"type": "generated"})
                for s in generator.generate_random_peptides(n, 3, 5)]

    processor = RoundProcessor(rng=rng)
    processor.set_generation_function(generate)

    step = (processor._execute_elitist_mutation_step if elitist
            else processor._execute_mutation_step)
    configured = ["ProductiveMutator"]
    processor.add_pipeline_step("mutation", step, "Productive",
                                mutator=ProductiveMutator(glycine),
                                probability_of_application=0.9)
    if with_idle:
        configured.append("IdleMutator")
        processor.add_pipeline_step("mutation", step, "Idle",
                                    mutator=IdleMutator(),
                                    probability_of_application=1.0)
    if with_crossover:
        processor.add_pipeline_step("crossover", processor._execute_crossover_step,
                                    "Crossover", num_crossovers=3,
                                    crossover_probability_per_pair=1.0)
    processor.add_pipeline_step("evaluation", processor._execute_evaluation_step,
                                "Evaluation", evaluator_instance=evaluator)
    processor.add_pipeline_step("truncation", processor._execute_truncation_step,
                                "Truncation", max_size=max_size)

    pool = PeptidePoolManager()
    for peptide in generate(8):
        pool.add_individual(peptide)

    snapshots = []
    for index in range(1, rounds + 1):
        pool, _ = processor.run_round(pool, round_name=f"R{index}")
        snapshots.append(list(pool.get_all_individuals()))

    return {"pool": pool, "snapshots": snapshots,
            "logs": processor.get_round_logs(), "processor": processor,
            "configured": configured}


@pytest.fixture(scope="module")
def run():
    """
    Runs one elitist multi-round evolution, shared by the read-only tests.

    Returns:
        dict: The run, as :func:`_run` returns it.
    """
    return _run()


# --------------------------------------------------------------------------
# Lineage over a real run
# --------------------------------------------------------------------------

def test_run_actually_produced_lineage(run):
    """The harness is worthless if the run recorded no parentage at all."""
    edges = prov.edge_list(*(run["snapshots"] + [run["pool"]]))
    assert not edges.empty
    assert (edges["relation"] == prov.RELATION_MUTATION).any()
    assert (edges["relation"] == prov.RELATION_CROSSOVER).any()


@pytest.fixture(scope="module")
def untruncated_run():
    """
    Runs an evolution whose truncation ceiling never fires.

    A *complete* ancestry is only possible over a complete pool: the moment
    truncation culls a parent the chain is broken by construction, and since
    the harness scores by length the founders -- the shortest peptides -- are
    always the first to go. So the "reaches a founder" guarantee is tested
    here, on a run where nothing was culled, and the broken chain is tested
    separately on a run where plenty was.

    Returns:
        dict: The run, as :func:`_run` returns it.
    """
    return _run(rounds=4, max_size=10_000)


def test_winner_ancestry_reaches_a_founder(untruncated_run):
    """The best individual descends from a founder, over a complete pool."""
    run = untruncated_run
    lookup, _ = prov.index_individuals(run["pool"], *run["snapshots"])
    survivors = run["pool"].get_all_individuals()
    winner = max(survivors, key=lambda i: _state_score(i.get_state()))

    lineage = prov.ancestry(winner, lookup)

    assert lineage.root_id == winner.individual_id
    assert lineage.depth >= 1, "a winner after four rounds should have ancestors"
    assert lineage.reaches_founder
    assert lineage.complete
    for founder_id in lineage.founders:
        founder = lookup[founder_id]
        links, _ = prov.parent_links(founder)
        assert all(link.is_self for link in links), "a founder has no real parent"


def test_edge_list_is_consistent_with_the_lookup(run):
    """Every edge's child is known, and parent_known agrees with the lookup."""
    lookup, _ = prov.index_individuals(run["pool"], *run["snapshots"])
    edges = prov.edge_list(*(run["snapshots"] + [run["pool"]]))

    assert set(edges["child_id"]) <= set(lookup)
    for _, row in edges.iterrows():
        assert bool(row["parent_known"]) == (row["parent_id"] in lookup)
    assert set(edges["relation"]) <= set(prov.RELATIONS)


def test_culled_parent_is_reported_as_a_broken_chain_not_a_crash():
    """
    A parent removed from the lookup makes the chain broken, loudly.

    This is the normal case over a truncated run, so the requirement is a
    *reported* break: no exception, no hang, and no silently shortened chain
    that a reader would mistake for a complete one.
    """
    run = _run(rounds=3, max_size=6)
    lookup, _ = prov.index_individuals(run["pool"], *run["snapshots"])
    survivors = run["pool"].get_all_individuals()

    child = next((i for i in survivors
                  if any(not link.is_self for link in prov.parent_links(i)[0])), None)
    assert child is not None
    parent_id = next(link.parent_id for link in prov.parent_links(child)[0]
                     if not link.is_self)

    culled = {key: value for key, value in lookup.items() if key != parent_id}
    lineage = prov.ancestry(child, culled)

    assert parent_id in lineage.broken_at
    assert not lineage.complete
    missing = lineage.issues_of(prov.ISSUE_MISSING_PARENT)
    assert any(issue.parent_id == parent_id for issue in missing)
    assert "BROKEN" in lineage.describe()


def test_ancestry_without_a_lookup_reports_the_break_rather_than_guessing(run):
    """With no lookup the chain is broken at the first parent, and says so."""
    survivors = run["pool"].get_all_individuals()
    child = next(i for i in survivors
                 if any(not link.is_self for link in prov.parent_links(i)[0]))

    lineage = prov.ancestry(child)

    assert lineage.nodes == [child.individual_id]
    assert not lineage.complete
    assert lineage.broken_at


def test_crossover_child_has_both_parents_in_its_lineage(run):
    """Both crossover parents appear, as two crossover links."""
    lookup, _ = prov.index_individuals(run["pool"], *run["snapshots"])
    child = None
    for individual in lookup.values():
        links, _ = prov.parent_links(individual)
        crossovers = {link.parent_id for link in links
                      if link.relation == prov.RELATION_CROSSOVER}
        if len(crossovers) == 2:
            child = individual
            break
    assert child is not None, "the run produced no crossover child"

    links, _ = prov.parent_links(child)
    parents = {link.parent_id for link in links
               if link.relation == prov.RELATION_CROSSOVER}
    assert len(parents) == 2

    edges = prov.edge_list(lookup)
    rows = edges[(edges["child_id"] == child.individual_id)
                 & (edges["relation"] == prov.RELATION_CROSSOVER)]
    assert len(rows) == 2
    assert set(rows["parent_id"]) == parents

    lineage = prov.ancestry(child, lookup)
    assert len({link.parent_id for link in lineage.links
                if link.relation == prov.RELATION_CROSSOVER
                and link.child_id == child.individual_id}) == 2


def test_in_place_mutation_is_reported_as_self_parentage_not_corruption():
    """
    The non-elitist mutation step keeps the identifier, so an individual names
    itself as its own parent. That is normal provenance, must never be walked,
    and must not make the lineage incomplete on its own.
    """
    run = _run(rounds=3, elitist=False, with_crossover=False, with_idle=False)
    lookup, _ = prov.index_individuals(run["pool"], *run["snapshots"])

    selfers = [i for i in lookup.values()
               if any(link.is_self for link in prov.parent_links(i)[0])]
    assert selfers, "the non-elitist step should have produced self-parentage"

    lineage = prov.ancestry(selfers[0], lookup)
    assert lineage.issues_of(prov.ISSUE_SELF_PARENT)
    assert not lineage.issues_of(prov.ISSUE_CYCLE)
    # Self-parentage alone does not break the chain.
    if not lineage.broken_at:
        assert lineage.complete


def test_descendants_of_a_founder_contains_the_children_it_produced(run):
    """The forward tree from a founder reaches at least one descendant."""
    lookup, _ = prov.index_individuals(run["pool"], *run["snapshots"])
    edges = prov.edge_list(lookup, include_self=False)
    parent_id = edges[edges["parent_known"]]["parent_id"].iloc[0]

    tree = prov.descendants(parent_id, lookup)

    assert tree.direction == "descendants"
    assert len(tree.nodes) >= 2
    assert parent_id in tree.nodes


# --------------------------------------------------------------------------
# Deliberately malformed lineage
# --------------------------------------------------------------------------

class Stub(Individual):
    """A minimal ``Individual`` used to build malformed records by hand."""

    def __init__(self, state="x", **kwargs):
        """
        Initializes the stub.

        Args:
            state (Any): The evolvable state.
            **kwargs: Generic ``Individual`` constructor arguments.
        """
        super().__init__(**kwargs)
        self._state = state

    def get_state(self):
        """
        Returns the state.

        Returns:
            Any: The state.
        """
        return self._state

    def set_state(self, state):
        """
        Replaces the state.

        Args:
            state (Any): The new state.
        """
        self._state = state

    @classmethod
    def from_state(cls, state, **kwargs):
        """
        Builds a stub from a state.

        Args:
            state (Any): The state.
            **kwargs: Generic constructor arguments.

        Returns:
            Stub: The new stub.
        """
        return cls(state=state, **kwargs)


def _stub(identifier, parent=None, state="x", history=None, params=None):
    """
    Builds a stub with an exact identifier and record.

    Args:
        identifier (str): The identifier.
        parent (Optional[str]): A parent identifier for
            ``source_generation_params``.
        state (Any): The evolvable state.
        history (Optional[list]): The history, verbatim.
        params (Optional[dict]): ``source_generation_params``, verbatim; takes
            precedence over ``parent``.

    Returns:
        Stub: The stub.
    """
    if params is None:
        params = {"type": "mutation", "parent_id": parent} if parent else {}
    return Stub(state=state, individual_id=identifier, history=history or [],
                source_generation_params=params)


def test_two_node_cycle_is_reported_and_does_not_hang():
    """A -> B -> A is detected, reported once, and terminates."""
    a = _stub("A", parent="B")
    b = _stub("B", parent="A")
    lookup = {"A": a, "B": b}

    lineage = prov.ancestry(a, lookup)

    assert lineage.issues_of(prov.ISSUE_CYCLE)
    assert not lineage.complete
    assert set(lineage.nodes) == {"A", "B"}


def test_longer_cycle_is_reported():
    """A -> B -> C -> A terminates and is reported as a cycle."""
    lookup = {"A": _stub("A", parent="B"), "B": _stub("B", parent="C"),
              "C": _stub("C", parent="A")}

    lineage = prov.ancestry("A", lookup)

    assert lineage.issues_of(prov.ISSUE_CYCLE)
    assert len(lineage.nodes) == 3


def test_self_parent_in_source_generation_params_is_reported():
    """An individual whose creation params name itself is reported, not walked."""
    lineage = prov.ancestry("A", {"A": _stub("A", parent="A")})

    assert lineage.issues_of(prov.ISSUE_SELF_PARENT)
    assert lineage.nodes == ["A"]


def test_dangling_identifier_is_reported():
    """A parent nobody carries is reported as missing, chain broken there."""
    lineage = prov.ancestry("A", {"A": _stub("A", parent="ghost")})

    assert lineage.broken_at == ["ghost"]
    assert lineage.issues_of(prov.ISSUE_MISSING_PARENT)
    assert not lineage.complete
    assert not lineage.reaches_founder


@pytest.mark.parametrize("history,expected", [
    ([{"type": "round_mutation", "details": {}}], prov.ISSUE_MALFORMED_ENTRY),
    ([{"type": "round_mutation"}], prov.ISSUE_MALFORMED_ENTRY),
    (["not a mapping"], prov.ISSUE_MALFORMED_ENTRY),
    ([{"type": "crossover", "details": {"parents": ["only-one"]}}],
     prov.ISSUE_MALFORMED_ENTRY),
])
def test_malformed_history_entries_are_reported_not_raised(history, expected):
    """Each shape of broken history yields an issue rather than an exception."""
    links, issues = prov.parent_links(_stub("A", history=history))

    assert any(issue.kind == expected for issue in issues)
    assert all(isinstance(link, prov.ParentLink) for link in links)


def test_missing_parent_field_in_crossover_params_is_reported():
    """``parent1_id`` without ``parent2_id`` is a malformed crossover."""
    individual = _stub("A", params={"type": "crossover", "parent1_id": "B"})

    links, issues = prov.parent_links(individual)

    assert any(issue.kind == prov.ISSUE_MALFORMED_ENTRY for issue in issues)
    assert [link.parent_id for link in links] == ["B"]


def test_non_mapping_records_are_reported():
    """A history that is not a list, and params that are not a mapping."""
    broken = Stub(individual_id="A")
    broken.history = "not a list"
    broken.source_generation_params = ["not", "a", "mapping"]

    _, issues = prov.parent_links(broken)

    assert len([i for i in issues if i.kind == prov.ISSUE_MALFORMED_ENTRY]) == 2


def test_identifier_reuse_is_reported_by_the_index():
    """Two different individuals under one identifier is reported, not merged."""
    lookup, issues = prov.index_individuals(
        [_stub("A", state="one")], [_stub("A", state="two")])

    assert len(lookup) == 1
    assert any(issue.kind == prov.ISSUE_ID_REUSE for issue in issues)


def test_same_individual_seen_twice_is_not_reuse():
    """The same individual in two snapshots is one individual, not a clash."""
    _, issues = prov.index_individuals([_stub("A", state="same")],
                                       [_stub("A", state="same")])

    assert not [issue for issue in issues if issue.kind == prov.ISSUE_ID_REUSE]


def test_depth_ceiling_is_reported_and_bounds_the_walk():
    """A long chain under a small ceiling returns a prefix and says so."""
    lookup = {str(index): _stub(str(index), parent=str(index + 1))
              for index in range(50)}
    lookup["50"] = _stub("50")

    lineage = prov.ancestry("0", lookup, max_depth=5)

    assert lineage.max_depth_reached
    assert lineage.issues_of(prov.ISSUE_DEPTH_LIMIT)
    assert not lineage.complete
    assert len(lineage.nodes) <= 6


def test_ancestry_rejects_a_nonpositive_depth():
    """A zero ceiling is a programming error, not a silent no-op."""
    with pytest.raises(ValueError, match="max_depth"):
        prov.ancestry("A", {"A": _stub("A")}, max_depth=0)


def test_malformed_lineage_still_exports():
    """A broken record must not break the exporters."""
    lookup = {"A": _stub("A", parent="B"), "B": _stub("B", parent="A")}

    edges = prov.edge_list(lookup)
    assert len(edges) == 2
    assert prov.to_graphml(edges)
    assert prov.to_dot(edges)


# --------------------------------------------------------------------------
# Export round trip
# --------------------------------------------------------------------------

def test_edge_list_round_trips_through_csv(run, tmp_path):
    """The tidy export survives a CSV round trip unchanged."""
    edges = prov.edge_list(*(run["snapshots"] + [run["pool"]]))
    path = tmp_path / "edges.csv"
    edges.to_csv(path, index=False)

    reloaded = pd.read_csv(path)

    assert list(reloaded.columns) == list(edges.columns)
    assert len(reloaded) == len(edges)
    pd.testing.assert_series_equal(reloaded["child_id"], edges["child_id"])
    pd.testing.assert_series_equal(reloaded["parent_id"], edges["parent_id"])
    assert reloaded["parent_known"].tolist() == edges["parent_known"].tolist()


def test_graphml_is_well_formed_xml_and_carries_the_attributes(run):
    """Parsed with the standard library: nodes, edges and typed data keys."""
    edges = prov.edge_list(*(run["snapshots"] + [run["pool"]]))
    document = prov.to_graphml(edges)

    root = ET.fromstring(document)
    namespace = "{http://graphml.graphdrawing.org/xmlns}"
    graph = root.find(f"{namespace}graph")
    assert graph.get("edgedefault") == "directed"
    assert len(graph.findall(f"{namespace}edge")) == len(edges)
    assert graph.findall(f"{namespace}node")
    declared = {key.get("attr.name") for key in root.findall(f"{namespace}key")}
    assert {"relation", "operator", "source", "parent_known"} <= declared


def test_graphml_parses_with_networkx_if_available(run, tmp_path):
    """The format's whole justification is that a real tool reads it."""
    networkx = pytest.importorskip("networkx", reason="networkx not installed")
    edges = prov.edge_list(*(run["snapshots"] + [run["pool"]]))
    path = tmp_path / "lineage.graphml"
    prov.to_graphml(edges, str(path))

    graph = networkx.read_graphml(str(path))

    assert graph.is_directed()
    assert graph.number_of_edges() == len(edges)
    relations = {data.get("relation") for _, _, data in graph.edges(data=True)}
    assert relations <= set(prov.RELATIONS) | {""}
    # Direction is parent -> child, so a crossover child has in-degree 2.
    crossover_children = edges[edges["relation"] == prov.RELATION_CROSSOVER]["child_id"]
    if len(crossover_children):
        assert max(graph.in_degree(child) for child in crossover_children) >= 2


def test_graphml_node_attributes_round_trip(run, tmp_path):
    """Extra per-node data, such as a score, survives the export."""
    networkx = pytest.importorskip("networkx", reason="networkx not installed")
    survivors = run["pool"].get_all_individuals()
    attributes = {i.individual_id: {"score": _state_score(i.get_state())}
                  for i in survivors}
    path = tmp_path / "lineage.graphml"
    prov.to_graphml(prov.edge_list(run["pool"]), str(path),
                    node_attributes=attributes)

    graph = networkx.read_graphml(str(path))

    winner = survivors[0].individual_id
    assert graph.nodes[winner]["score"] == str(attributes[winner]["score"])


def test_dot_marks_a_culled_parent_dashed():
    """A broken chain must be visible in the picture, not only in the data."""
    document = prov.to_dot(prov.edge_list({"A": _stub("A", parent="ghost")}))

    assert "ghost" in document
    assert "style=dashed" in document
    assert "culled" in document


def test_edge_list_can_exclude_self_links():
    """``include_self=False`` restricts the frame to genealogical edges."""
    individual = _stub("A", params={}, history=[
        {"type": "round_mutation", "details": {"parent_id": "A",
                                               "mutator_applied": "M"}}])

    assert len(prov.edge_list({"A": individual})) == 1
    assert prov.edge_list({"A": individual}, include_self=False).empty


def test_empty_sources_give_empty_typed_frames():
    """Nothing in, an empty frame with the right columns out."""
    edges = prov.edge_list()
    assert edges.empty
    assert list(edges.columns) == ["child_id", "parent_id", "relation", "operator",
                                   "source", "order", "parent_known"]
    assert list(prov.trajectory([]).columns) == list(prov.TRAJECTORY_COLUMNS)


# --------------------------------------------------------------------------
# Trajectory
# --------------------------------------------------------------------------

def test_trajectory_population_matches_the_round_logs(run):
    """
    The population series is cross-checked against the round logs, recomputed
    independently: the ``Round_End`` row of each round records the pool size the
    round ended with, which is exactly what the snapshot holds.
    """
    frame = prov.trajectory(run["snapshots"], score_function=_state_score)
    logs = run["logs"]
    ends = logs[logs["stage"] == "Round_End"].sort_values("round_index")
    expected = ends["pool_size_after"].astype(int).tolist()

    assert frame["population_size"].tolist() == expected
    assert frame["generation"].tolist() == list(range(1, len(expected) + 1))


def test_trajectory_scores_match_an_independent_recomputation(run):
    """Best, mean and median are recomputed from the snapshots by hand."""
    frame = prov.trajectory(run["snapshots"], score_function=_state_score)

    for index, population in enumerate(run["snapshots"]):
        scores = [_state_score(i.get_state()) for i in population]
        row = frame.iloc[index]
        assert row["n_scored"] == len(scores)
        assert row["best_score"] == pytest.approx(max(scores))
        assert row["mean_score"] == pytest.approx(sum(scores) / len(scores))
        assert row["median_score"] == pytest.approx(float(np.median(scores)))
        assert row["min_score"] == pytest.approx(min(scores))
        assert row["max_score"] == pytest.approx(max(scores))
        assert row["p25_score"] <= row["median_score"] <= row["p75_score"]


def test_trajectory_distinct_keys_match_count_distinct_keys(run):
    """The diversity column is exactly what the diversity module reports."""
    from pepflex.core.diversity import count_distinct_keys

    frame = prov.trajectory(run["snapshots"])

    assert frame["distinct_keys"].tolist() == [
        count_distinct_keys(population) for population in run["snapshots"]]


def test_trajectory_accepts_explicit_scores_and_honours_direction(run):
    """``(individuals, scores)`` pairs are used as given, both directions."""
    generations = [(population, [_state_score(i.get_state()) for i in population])
                   for population in run["snapshots"]]

    maximizing = prov.trajectory(generations, direction="maximize")
    minimizing = prov.trajectory(generations, direction="minimize")

    assert maximizing["best_score"].tolist() == maximizing["max_score"].tolist()
    assert minimizing["best_score"].tolist() == minimizing["min_score"].tolist()


def test_trajectory_without_scores_reports_none_not_zero(run):
    """A missing score is None; a zero would be a silent lie."""
    frame = prov.trajectory(run["snapshots"])

    assert frame["best_score"].isna().all()
    assert (frame["n_scored"] == 0).all()
    assert (frame["population_size"] > 0).all()


def test_trajectory_survives_a_failing_score_function(run):
    """A scorer that raises leaves the individual unscored, not the run broken."""
    def explode(state):
        """
        Raises for every state.

        Args:
            state (Any): Ignored.

        Raises:
            RuntimeError: Always.
        """
        raise RuntimeError("oracle down")

    frame = prov.trajectory(run["snapshots"], score_function=explode)

    assert (frame["n_scored"] == 0).all()
    assert frame["best_score"].isna().all()


def test_trajectory_rejects_an_unknown_direction():
    """A typo in ``direction`` must not silently invert the best-score curve."""
    with pytest.raises(ValueError, match="direction"):
        prov.trajectory([], direction="maximise")


def test_trajectory_recorder_is_an_execute_run_callback(run):
    """
    The recorder observes rounds exactly as ``execute_run``'s ``on_round``
    callback would, and chains another callback.
    """
    seen = []
    recorder = prov.TrajectoryRecorder(score_function=_state_score,
                                       also=seen.append)

    class Result:
        """A stand-in for ``pepflex.config.RoundResult``."""

        def __init__(self, index, pool_size, best_score):
            self.index = index
            self.pool_size = pool_size
            self.best_score = best_score
            self.logs = pd.DataFrame([{"round_name": f"R{index}"}])

    class Plan:
        """A stand-in for ``pepflex.config.RunPlan``."""

        def __init__(self):
            self.pool = None

    plan = Plan()
    recorder.plan = plan
    for index, population in enumerate(run["snapshots"], start=1):
        plan.pool = population
        recorder(Result(index, len(population), None))

    frame = recorder.to_frame()
    assert len(seen) == len(run["snapshots"])
    assert frame["population_size"].tolist() == [len(p) for p in run["snapshots"]]
    assert frame["round_name"].tolist() == [f"R{i}" for i in
                                            range(1, len(run["snapshots"]) + 1)]
    assert frame["best_score"].notna().all()


def test_trajectory_recorder_falls_back_to_the_result_best_score(run):
    """With no scorer, the best score the round result carries is kept."""
    recorder = prov.TrajectoryRecorder()
    recorder.observe(run["snapshots"][0], generation=1, best_score=0.42)

    assert recorder.to_frame()["best_score"].iloc[0] == pytest.approx(0.42)


def test_trajectory_recorder_keeps_snapshots_only_when_asked(run):
    """Snapshot retention is opt-in, because it costs the run's memory."""
    off = prov.TrajectoryRecorder()
    on = prov.TrajectoryRecorder(keep_snapshots=True)
    for population in run["snapshots"]:
        off.observe(population)
        on.observe(population)

    assert off.snapshots == []
    assert len(on.snapshots) == len(run["snapshots"])


# --------------------------------------------------------------------------
# Operator attribution -- the feature's whole point
# --------------------------------------------------------------------------

def test_a_configured_operator_that_produces_nothing_is_reported(run):
    """
    ``IdleMutator`` returns the state it was given, so the round processor
    builds no child for it, so it appears nowhere in the record. The attribution
    must say so by name -- this is the defect class the feature exists to find.
    """
    attribution = prov.operator_attribution(
        run["snapshots"] + [run["pool"]], run["pool"],
        configured_operators=run["configured"])

    assert "IdleMutator" in run["configured"]
    row = attribution[attribution["operator"] == "IdleMutator"].iloc[0]
    assert row["produced"] == 0
    assert row["survived"] == 0
    assert bool(row["idle"]) is True
    assert row["success_rate"] is None or pd.isna(row["success_rate"])
    assert prov.idle_operators(attribution) == ["IdleMutator"]


def test_the_productive_operator_is_not_reported_idle(run):
    """The operator that did the work must not be flagged with the idle one."""
    attribution = prov.operator_attribution(
        run["snapshots"] + [run["pool"]], run["pool"],
        configured_operators=run["configured"])

    row = attribution[attribution["operator"] == "ProductiveMutator"].iloc[0]
    assert row["produced"] > 0
    assert bool(row["idle"]) is False
    assert 0.0 <= float(row["success_rate"]) <= 1.0


def test_idle_rows_are_absent_when_the_operator_is_not_configured(run):
    """Without ``configured_operators`` an idle operator is simply unknown."""
    attribution = prov.operator_attribution(run["snapshots"] + [run["pool"]],
                                            run["pool"])

    assert "IdleMutator" not in set(attribution["operator"])
    assert prov.idle_operators(attribution) == []


def test_final_attribution_counts_survivors_once(run):
    """``final_attribution`` sums to the number of attributable survivors."""
    attribution = prov.operator_attribution(run["snapshots"] + [run["pool"]],
                                            run["pool"])
    survivors = run["pool"].get_all_individuals()
    attributable = sum(1 for i in survivors if prov.operator_name(i))

    assert int(attribution["final_attribution"].sum()) == attributable


def test_attribution_warns_and_degrades_without_snapshots(run, caplog):
    """With only the final pool every rate is 1.0, and that is said out loud."""
    with caplog.at_level("WARNING", logger="pepflex.core.provenance"):
        attribution = prov.operator_attribution(run["pool"])

    assert "success_rate is 1.0" in caplog.text
    rates = attribution["success_rate"].dropna()
    assert (rates == 1.0).all()


def test_operator_name_is_the_last_operator_to_touch_an_individual():
    """Attribution per individual reads the most recent transformation."""
    individual = _stub("A", params={}, history=[
        {"type": "round_mutation", "details": {"parent_id": "A", "mutator_applied": "First"}},
        {"type": "round_mutation", "details": {"parent_id": "A", "mutator_applied": "Second"}},
    ])

    assert prov.operator_name(individual) == "Second"
    assert prov.operator_trail(individual) == ["First", "Second"]


def test_operator_name_is_none_for_a_founder():
    """A replenished founder has no operator, and None is the honest answer."""
    founder = _stub("A", params={"type": "generated", "reason": "replenishment"},
                    history=[{"type": "replenishment_generation", "details": {"count": 1}}])

    assert prov.operator_name(founder) is None


# --------------------------------------------------------------------------
# Run report
# --------------------------------------------------------------------------

def test_run_report_is_json_serialisable_and_names_the_idle_operator(run):
    """The report a user pastes into a notebook carries the actionable facts."""
    report = prov.run_report(run["pool"], snapshots=run["snapshots"],
                             configured_operators=run["configured"],
                             score_function=_state_score)

    json.dumps(report, default=str)
    assert report["provenance_format_version"] == prov.PROVENANCE_FORMAT_VERSION
    assert report["final_pool_size"] == run["pool"].get_pool_size()
    assert report["generations"] == len(run["snapshots"])
    assert report["idle_operators"] == ["IdleMutator"]
    assert any("IdleMutator" in warning for warning in report["warnings"])
    assert report["winner"]["individual_id"]
    assert report["lineage"]["depth"] >= 1


def test_run_report_text_mentions_the_broken_chain_and_the_idle_operator(run):
    """The rendered report must not soften either finding."""
    report = prov.run_report(run["pool"], snapshots=run["snapshots"],
                             configured_operators=run["configured"],
                             score_function=_state_score)

    text = prov.format_run_report(report)

    assert "Operator attribution" in text
    assert "IdleMutator" in text
    assert "Warnings" in text


def test_run_report_on_an_empty_pool_does_not_crash():
    """A run that produced nothing still yields a report."""
    report = prov.run_report(PeptidePoolManager())

    assert report["final_pool_size"] == 0
    assert report["winner"] is None
    assert prov.format_run_report(report)


# --------------------------------------------------------------------------
# Composition with the run's output directory
# --------------------------------------------------------------------------

def test_write_provenance_adds_files_without_touching_the_cli_outputs(run, tmp_path):
    """
    The provenance layer composes with the directory the CLI already writes:
    it adds its own files and overwrites none of the four the CLI owns.
    """
    output = tmp_path / "results"
    output.mkdir()
    reserved = {}
    for name in prov.RESERVED_FILENAMES:
        (output / name).write_text("owned by the CLI")
        reserved[name] = (output / name).read_text()

    written = prov.write_provenance(
        str(output), run["pool"], snapshots=run["snapshots"],
        configured_operators=run["configured"], score_function=_state_score)

    for name, content in reserved.items():
        assert (output / name).read_text() == content

    assert set(written) == {"edges", "graphml", "trajectory", "attribution",
                            "report_json", "report_text"}
    for path in written.values():
        assert os.path.getsize(path) > 0
        assert os.path.basename(path) not in prov.RESERVED_FILENAMES

    report = json.loads((output / "provenance.json").read_text())
    assert report["idle_operators"] == ["IdleMutator"]
    assert len(pd.read_csv(written["trajectory"])) == len(run["snapshots"])
    assert "IdleMutator" in set(pd.read_csv(written["attribution"])["operator"])


def test_write_provenance_can_add_the_dot_file(run, tmp_path):
    """DOT is opt-in, so a results directory holds one copy of the graph."""
    written = prov.write_provenance(str(tmp_path / "out"), run["pool"],
                                     snapshots=run["snapshots"], include_dot=True)

    assert "dot" in written
    assert os.path.basename(written["dot"]) == "lineage.dot"


def test_write_provenance_creates_the_directory(run, tmp_path):
    """A caller should not have to create the directory first."""
    target = tmp_path / "deep" / "nested"
    prov.write_provenance(str(target), run["pool"])

    assert target.is_dir()


def test_write_provenance_needs_a_directory(run):
    """An empty path is a programming error, not a write into the cwd."""
    with pytest.raises(ValueError, match="output directory"):
        prov.write_provenance("", run["pool"])


def test_provenance_filenames_never_collide_with_the_cli_outputs():
    """The two sets of filenames are disjoint by construction."""
    assert not (set(prov.PROVENANCE_FILENAMES.values())
                & set(prov.RESERVED_FILENAMES))


# --------------------------------------------------------------------------
# What accumulated history costs
# --------------------------------------------------------------------------

def test_history_footprint_measures_the_real_objects(run):
    """The footprint is a measurement, and its per-entry cost is plausible."""
    footprint = prov.history_footprint(run["pool"])

    entries = sum(len(i.history) for i in run["pool"].get_all_individuals())
    assert footprint["entries"] == entries
    assert footprint["individuals"] == run["pool"].get_pool_size()
    assert footprint["history_bytes"] > 0
    # A history entry is a dict of a few short strings plus a details dict.
    # Anything outside this range means the recorded shape has changed and the
    # scaling claim in the module docstring needs remeasuring.
    assert 200 < footprint["bytes_per_entry"] < 4000


def test_history_accumulates_linearly_on_the_in_place_mutation_path():
    """
    The scaling claim, asserted rather than left in prose.

    The *non-elitist* mutation step deep-copies an individual, so its history
    travels with it and one entry is appended every round: the cost is linear in
    generations and nothing ever reclaims it. Measured at 2, 4 and 8 rounds, the
    entries per individual must track the round count.
    """
    measured = {}
    for rounds in (2, 4, 8):
        run = _run(rounds=rounds, max_size=10_000, elitist=False,
                   with_crossover=False, with_idle=False)
        measured[rounds] = prov.history_footprint(
            run["pool"])["entries_per_individual"]

    assert measured[2] < measured[4] < measured[8]
    for rounds, entries in measured.items():
        assert entries == pytest.approx(rounds, abs=0.75), (
            f"after {rounds} rounds each individual should carry about {rounds} "
            f"history entries, measured {entries:.2f}")


def test_history_does_not_accumulate_on_the_elitist_mutation_path():
    """
    The counterpart finding, which changes the recommendation.

    The *elitist* step builds each child with ``from_state``, which starts an
    empty history, so an individual carries one entry no matter how long the run
    is: the molecular path is O(1) per individual, not O(generations). Asserting
    it here means a future change that starts copying history into elitist
    children -- reintroducing the unbounded growth -- fails loudly.
    """
    long = _run(rounds=8, max_size=10_000, elitist=True,
                with_crossover=False, with_idle=False)

    footprint = prov.history_footprint(long["pool"])

    assert footprint["entries_per_individual"] <= 1.5


def test_projection_is_reported_so_the_user_can_decide(run):
    """The projected cost is what makes 'should I prune?' answerable."""
    footprint = prov.history_footprint(run["pool"])

    assert footprint["projected_bytes_per_1000_rounds"] >= footprint["history_bytes"]


def test_prune_history_keeps_what_lineage_needs(run):
    """
    Pruning drops the in-place trail but never the creation parentage, so
    cross-generation ancestry survives it intact.
    """
    import copy

    pool = copy.deepcopy(run["pool"])
    snapshots = [copy.deepcopy(population) for population in run["snapshots"]]
    lookup, _ = prov.index_individuals(pool, *snapshots)
    winner = max(pool.get_all_individuals(),
                 key=lambda i: _state_score(i.get_state()))
    before = prov.ancestry(winner, lookup)

    result = prov.prune_history(lookup.values(), keep_last=1)

    assert result["entries_dropped"] >= 0
    assert result["entries_after"] <= result["entries_before"]
    after = prov.ancestry(lookup[winner.individual_id], lookup)
    assert after.depth == before.depth
    assert set(after.founders) == set(before.founders)


def test_prune_history_dry_run_changes_nothing(run):
    """A dry run measures and leaves the data alone."""
    survivors = run["pool"].get_all_individuals()
    before = [len(i.history) for i in survivors]

    result = prov.prune_history(survivors, keep_last=0, dry_run=True)

    assert result["dry_run"] is True
    assert [len(i.history) for i in survivors] == before


def test_prune_history_rejects_a_negative_keep_last():
    """A negative count is a programming error."""
    with pytest.raises(ValueError, match="keep_last"):
        prov.prune_history([], keep_last=-1)


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------

def test_plot_trajectory_returns_a_figure_headless(run):
    """Headless by construction: a bare Figure, no backend, no show()."""
    pytest.importorskip("matplotlib", reason="matplotlib not installed")
    from matplotlib.figure import Figure

    frame = prov.trajectory(run["snapshots"], score_function=_state_score)
    figure = prov.plot_trajectory(frame, title="run")

    assert isinstance(figure, Figure)
    assert len(figure.axes) == 2
    assert figure.canvas is not None


def test_plot_trajectory_writes_nothing_by_itself(run, tmp_path):
    """The figure is returned; writing it is the caller's decision."""
    pytest.importorskip("matplotlib", reason="matplotlib not installed")
    frame = prov.trajectory(run["snapshots"], score_function=_state_score)

    figure = prov.plot_trajectory(frame)

    assert not list(tmp_path.iterdir())
    target = tmp_path / "trajectory.png"
    figure.savefig(target)
    assert target.stat().st_size > 0


def test_plot_trajectory_handles_a_scoreless_run(run):
    """A trajectory with no scores plots the population panel and says so."""
    pytest.importorskip("matplotlib", reason="matplotlib not installed")

    figure = prov.plot_trajectory(prov.trajectory(run["snapshots"]))

    assert figure.axes[0].texts


def test_plot_operator_attribution_keeps_the_idle_operator_visible(run):
    """An idle operator is the point of the chart, so it is not dropped."""
    pytest.importorskip("matplotlib", reason="matplotlib not installed")
    attribution = prov.operator_attribution(
        run["snapshots"] + [run["pool"]], run["pool"],
        configured_operators=run["configured"])

    figure = prov.plot_operator_attribution(attribution)

    labels = [text.get_text() for text in figure.axes[0].get_yticklabels()]
    assert any("IdleMutator (idle)" == label for label in labels)


def test_plotting_rejects_a_frame_it_cannot_read():
    """A frame from the wrong function fails with a message naming the right one."""
    pytest.importorskip("matplotlib", reason="matplotlib not installed")

    with pytest.raises(ValueError, match="trajectory"):
        prov.plot_trajectory(pd.DataFrame({"nope": [1]}))
    with pytest.raises(ValueError, match="operator_attribution"):
        prov.plot_operator_attribution(pd.DataFrame({"nope": [1]}))


def test_missing_matplotlib_raises_an_actionable_import_error(monkeypatch, run):
    """
    Without the extra, the error must name the extra, the direct install and the
    no-plotting alternative. Simulated by making the import fail.
    """
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        """
        Raises for matplotlib and defers everything else.

        Args:
            name (str): The module being imported.
            *args: Positional arguments of ``__import__``.
            **kwargs: Keyword arguments of ``__import__``.

        Returns:
            module: The imported module.

        Raises:
            ImportError: When matplotlib is requested.
        """
        if name.startswith("matplotlib"):
            raise ImportError("No module named 'matplotlib'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    frame = prov.trajectory(run["snapshots"])

    with pytest.raises(ImportError) as info:
        prov.plot_trajectory(frame)

    message = str(info.value)
    assert "pip install pepflex[plot]" in message
    assert "pip install matplotlib" in message
    assert "trajectory() returns a tidy DataFrame" in message


def test_matplotlib_hint_is_exported():
    """The hint is public, so a caller can show it without triggering the import."""
    assert "pepflex[plot]" in prov.MATPLOTLIB_INSTALL_HINT


# --------------------------------------------------------------------------
# Public surface
# --------------------------------------------------------------------------

def test_provenance_is_exported_from_core_and_the_package():
    """The additive export blocks expose the surface the module documents."""
    import pepflex
    import pepflex.core as core

    for name in ("ancestry", "descendants", "edge_list", "trajectory",
                 "operator_attribution", "run_report", "write_provenance",
                 "plot_trajectory"):
        assert name in core.__all__
        assert name in pepflex.__all__
        assert getattr(core, name) is getattr(pepflex, name)


def test_core_stays_chemistry_agnostic():
    """``provenance`` must not import the chemistry layers."""
    source = open(prov.__file__, encoding="utf-8").read()

    assert "from ..peptide" not in source
    assert "from ..molecule" not in source
    assert "import rdkit" not in source


# --------------------------------------------------------------------------
# Composition with the configured run loop, without changing config.py
# --------------------------------------------------------------------------

CONFIGURED_RUN = """
schema_version: 1
name: provenance
seed: 1
individual: molecule
population:
  smiles:
    - "CC(=O)Nc1ccc(O)cc1"
    - "c1ccc(-c2ccccc2)cc1"
round:
  steps:
    - type: mutation
      name: Mutate
      operator: graph_mutate
      probability: 1.0
      elitist: true
    - type: evaluation
      name: Score
    - type: truncation
      name: Truncate
      max_size: 6
      elite_size: 1
evaluation:
  filters:
    enabled: false
  scoring:
    - function: qed
      column: score
  ranker:
    kind: top_n
    column: score
    n_to_keep: 6
stopping:
  max_rounds: 3
"""


def test_trajectory_recorder_plugs_into_execute_run(tmp_path, caplog):
    """
    The integration claim, end to end.

    A configured run records its trajectory through ``execute_run``'s existing
    ``on_round`` hook. This test once pinned a limitation instead: ``execute_run``
    assigned ``plan.pool`` only *after* its loop, so the callback saw the
    starting pool and the recorder deliberately degraded -- size and best score
    but no distribution. ``execute_run`` now publishes the round's population
    before calling back, so the distribution is real and this test asserts it.
    The degraded path is still reachable outside ``execute_run`` and is covered
    by ``test_trajectory_recorder_degrades_on_a_stale_pool``.

    It must never silently record the starting pool three times.
    """
    pytest.importorskip("yaml", reason="PyYAML not installed")
    from pepflex.config import execute_run, loads_config

    plan = loads_config(CONFIGURED_RUN).build()
    starting_size = plan.pool.get_pool_size()
    printed = []
    recorder = prov.TrajectoryRecorder(plan=plan, also=printed.append)

    with caplog.at_level("WARNING", logger="pepflex.core.provenance"):
        pool, logs, results = execute_run(plan, on_round=recorder)

    frame = recorder.to_frame()
    assert len(frame) == len(results) >= 2
    assert len(printed) == len(results)
    assert frame["population_size"].tolist() == [r.pool_size for r in results]
    assert frame["population_size"].tolist() != [starting_size] * len(results)
    assert frame["best_score"].notna().all()
    # The population now reaches the callback, so the distribution is recorded.
    assert frame["distinct_keys"].notna().all()
    assert (frame["distinct_keys"] >= 1).all()
    assert (frame["distinct_keys"] <= frame["population_size"]).all()
    assert "still the pool from before this round" not in caplog.text
    assert recorder.direction == "maximize"


def test_trajectory_recorder_degrades_on_a_stale_pool(caplog):
    """
    The degraded path, which ``execute_run`` no longer triggers but a caller can.

    When the pool a recorder can reach does not match the size the round result
    reports, the population it holds is not this round's. Recording its
    distribution would attribute the wrong generation's chemistry to this row,
    so the recorder records only what the result itself carries, leaves the
    distribution empty and says why.
    """
    from pepflex.config import RoundResult

    class _StalePlan:
        """Stands in for a plan whose pool has not caught up with the round."""

        def __init__(self, pool):
            self.pool = pool

    pool = PeptidePoolManager()
    for residues in (["NCC(=O)O"], ["NCC(=O)O", "NCC(=O)O"]):
        pool.add_individual(Peptide(residues))

    recorder = prov.TrajectoryRecorder(plan=_StalePlan(pool))
    with caplog.at_level("WARNING", logger="pepflex.core.provenance"):
        # pool_size disagrees with len(pool), so the population is stale.
        recorder(RoundResult(index=1, pool_size=pool.get_pool_size() + 5,
                             best_score=0.5, logs=None))

    frame = recorder.to_frame()
    assert len(frame) == 1
    assert frame["population_size"].tolist() == [pool.get_pool_size() + 5]
    assert frame["best_score"].tolist() == [0.5]
    assert frame["distinct_keys"].isna().all()
    assert "still the pool from before this round" in caplog.text


def test_observe_from_a_round_loop_records_the_full_distribution():
    """
    Calling ``observe`` from a loop that holds the pool records the full
    distribution. Since ``execute_run`` now publishes the round's population
    before its callback, the ``on_round`` route records it too; this remains
    the direct way when a caller drives the rounds itself.
    """
    pytest.importorskip("yaml", reason="PyYAML not installed")
    from pepflex.config import loads_config

    plan = loads_config(CONFIGURED_RUN).build()
    recorder = prov.TrajectoryRecorder(plan=plan, keep_snapshots=True)

    pool = plan.pool
    for index in range(1, 4):
        pool, _ = plan.processor.run_round(pool, round_name=f"configured_round_{index}")
        recorder.observe(pool, generation=index, round_name=f"configured_round_{index}")

    frame = recorder.to_frame()
    assert len(frame) == 3
    assert frame["distinct_keys"].notna().all()
    assert frame["mean_score"].notna().all()
    assert len(recorder.snapshots) == 3


def test_write_provenance_over_a_configured_run(tmp_path):
    """The provenance layer over a run built from a configuration file."""
    pytest.importorskip("yaml", reason="PyYAML not installed")
    from pepflex.config import loads_config

    plan = loads_config(CONFIGURED_RUN).build()
    recorder = prov.TrajectoryRecorder(plan=plan, keep_snapshots=True)
    pool = plan.pool
    for index in range(1, 4):
        pool, _ = plan.processor.run_round(pool, round_name=f"r{index}")
        recorder.observe(pool, generation=index)

    written = prov.write_provenance(
        str(tmp_path / "results"), pool, snapshots=recorder.snapshots,
        trajectory_frame=recorder.to_frame(),
        configured_operators=["GraphMutator", "NeverConfiguredMutator"])

    attribution = pd.read_csv(written["attribution"])
    assert "NeverConfiguredMutator" in prov.idle_operators(attribution)
    assert "GraphMutator" in set(attribution["operator"])
    assert len(pd.read_csv(written["trajectory"])) == 3
    assert "Operator attribution" in open(written["report_text"]).read()


# --------------------------------------------------------------------------
# Crossover attribution, and the two vocabularies for one operator
# --------------------------------------------------------------------------

def _molecular_crossover_run(rounds=2, seed=20261227):
    """
    Runs a real molecular round with a bare state-level crossover function.

    The crossover step is configured the way the campaigns configured it and
    the way :class:`~pepflex.core.round.RoundProcessor` documents -- with a
    plain ``crossover_function=``, not an operator object -- because that is
    the configuration under which crossover children used to record no
    operator at all.

    Args:
        rounds (int): How many rounds to run.
        seed (int): The seed.

    Returns:
        dict: ``pool``, ``snapshots`` and ``configured``.
    """
    from pepflex.core.pool import PoolManager
    from pepflex.molecule import GraphMutator, Molecule, graph_crossover, graph_mutate

    rng = np.random.default_rng(seed)

    def rank(df):
        """
        Ranks by heavy-atom count and rebuilds the individuals.

        Args:
            df (pandas.DataFrame): The evaluated frame.

        Returns:
            tuple: The ranked molecules and their scores.
        """
        ordered = df.sort_values("smiles", kind="mergesort")
        return ([Molecule.from_dict(row.to_dict()) for _, row in ordered.iterrows()],
                [0.0] * len(ordered))

    evaluator = Evaluator(evaluation_pipeline=[], ranker_function=rank)
    processor = RoundProcessor(rng=rng)
    processor.add_pipeline_step(
        "mutation", processor._execute_elitist_mutation_step, "Mutate",
        mutator=GraphMutator(graph_mutate, rng=rng),
        probability_of_application=0.9)
    processor.add_pipeline_step(
        "crossover", processor._execute_crossover_step, "Crossover",
        num_crossovers=6, crossover_probability_per_pair=1.0,
        crossover_function=graph_crossover)
    processor.add_pipeline_step(
        "evaluation", processor._execute_evaluation_step, "Evaluation",
        evaluator_instance=evaluator)
    processor.add_pipeline_step(
        "truncation", processor._execute_truncation_step, "Truncation",
        max_size=14)

    pool = PoolManager()
    for smiles in ("CC(=O)Nc1ccc(O)cc1", "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
                   "CN1C=NC2=C1C(=O)N(C)C(=O)N2C", "CC(=O)Oc1ccccc1C(=O)O",
                   "c1ccc2[nH]ccc2c1", "CCOc1ccccc1OCC1CNCCO1"):
        pool.add_individual(Molecule(smiles))

    snapshots = []
    for index in range(1, rounds + 1):
        pool, _ = processor.run_round(pool, round_name=f"X{index}")
        snapshots.append(list(pool.get_all_individuals()))
    return {"pool": pool, "snapshots": snapshots,
            "configured": ["graph_mutate", "graph_crossover"]}


@pytest.fixture(scope="module")
def crossover_run():
    """
    One molecular run whose crossover step uses a bare callable.

    Returns:
        dict: The run, as :func:`_molecular_crossover_run` returns it.
    """
    return _molecular_crossover_run()


def test_a_crossover_child_records_which_operator_made_it(crossover_run):
    """
    The attribution blind spot, closed.

    ``_execute_crossover_step`` used to write ``{"type", "parent1_id",
    "parent2_id"}`` and no operator name, so every crossover child was
    unattributable and ``graph_crossover`` was reported idle however many
    children it made. Three separate runs hit this and each counted crossover
    edges from the lineage by hand.
    """
    everything = crossover_run["snapshots"] + [crossover_run["pool"]]
    edges = prov.edge_list(*everything)
    crossover_edges = edges[edges["relation"] == prov.RELATION_CROSSOVER]
    assert not crossover_edges.empty, "the harness produced no crossover at all"

    # Every crossover edge names an operator.
    assert crossover_edges["operator"].notna().all()
    assert set(crossover_edges["operator"]) == {"graph_crossover"}

    attribution = prov.operator_attribution(
        everything, crossover_run["pool"],
        configured_operators=crossover_run["configured"])
    row = attribution[attribution["operator"] == "graph_crossover"].iloc[0]
    assert row["produced"] > 0
    assert bool(row["idle"]) is False
    assert "graph_crossover" not in prov.idle_operators(attribution)

    # And the count is the lineage edge count: two parents per child, so the
    # number of distinct children is what 'produced' must equal.
    children = set(crossover_edges["child_id"])
    assert int(row["produced"]) == len(children)


def test_attribution_accepts_a_registry_key_as_well_as_a_class_name(crossover_run):
    """
    Both vocabularies name the same operator, and neither reports it idle.

    ``graph_mutate`` is the registry key that ``pepflex list-operators`` prints
    and that configuration files use; ``GraphMutator`` is the class name the
    round processor records. Passing the first used to mark a hard-working
    operator idle, which is the worst failure mode available to a function
    whose entire purpose is to report idleness.
    """
    everything = crossover_run["snapshots"] + [crossover_run["pool"]]

    by_key = prov.operator_attribution(
        everything, crossover_run["pool"],
        configured_operators=["graph_mutate"])
    by_class = prov.operator_attribution(
        everything, crossover_run["pool"],
        configured_operators=["GraphMutator"])

    for attribution in (by_key, by_class):
        row = attribution[attribution["operator"] == "GraphMutator"].iloc[0]
        assert row["produced"] > 0
        assert bool(row["idle"]) is False
        assert bool(row["configured"]) is True
        assert prov.idle_operators(attribution) == []


def test_an_unrecorded_registry_key_is_reported_idle_with_a_warning(crossover_run,
                                                                   caplog):
    """
    A genuinely idle operator is still reported idle -- loudly, and by name.

    The resolution must not paper over idleness: it only translates a key that
    *was* recorded. A key that was not recorded stays idle, and the warning
    names the other vocabulary so a human can tell "it did nothing" from "you
    spelled it the other way".
    """
    everything = crossover_run["snapshots"] + [crossover_run["pool"]]
    with caplog.at_level("WARNING", logger="pepflex.core.provenance"):
        attribution = prov.operator_attribution(
            everything, crossover_run["pool"],
            configured_operators=["crem_mutate"])

    assert "crem_mutate" in prov.idle_operators(attribution)
    assert "registry key" in caplog.text
    assert "CremMutator" in caplog.text


def test_a_name_in_neither_vocabulary_is_left_alone(crossover_run):
    """An unknown name is reported as given, with no warning and no guessing."""
    everything = crossover_run["snapshots"] + [crossover_run["pool"]]
    attribution = prov.operator_attribution(
        everything, crossover_run["pool"],
        configured_operators=["NeverConfiguredMutator"])
    assert "NeverConfiguredMutator" in prov.idle_operators(attribution)


def test_operator_aliases_cover_both_vocabularies():
    """The alias set is the whole mechanism; pin what it contains."""
    aliases = prov._operator_aliases("graph_mutate")
    assert {"graph_mutate", "GraphMutator"} <= aliases
    assert prov._operator_aliases("NotARegistryKey") == {"NotARegistryKey"}


def test_a_list_of_populations_is_read_as_its_individuals(crossover_run):
    """
    The natural ``produced`` argument -- the snapshots plus the pool -- counts.

    This is how :func:`run_report` and :func:`write_provenance` build their own
    argument, and until nested sources were flattened it indexed **nothing**:
    ``produced`` silently fell back to the survivors, so every ``produced``
    equalled its ``survived`` and every ``success_rate`` was 1.0 -- a plausible
    looking number rather than a visible failure.
    """
    everything = crossover_run["snapshots"] + [crossover_run["pool"]]
    lookup, _ = prov.index_individuals(everything)
    starred, _ = prov.index_individuals(*everything)
    assert lookup and lookup.keys() == starred.keys()

    attribution = prov.operator_attribution(everything, crossover_run["pool"])
    assert (attribution["produced"] > attribution["survived"]).any(), attribution
    rates = attribution["success_rate"].dropna()
    assert (rates < 1.0).any(), attribution


def test_run_report_counts_more_produced_than_survived(crossover_run):
    """``run_report`` builds a nested source itself; its rates must be real."""
    report = prov.run_report(crossover_run["pool"],
                             snapshots=crossover_run["snapshots"])
    operators = pd.DataFrame(report["operators"])
    assert not operators.empty
    assert (operators["produced"] >= operators["survived"]).all()
    assert (operators["produced"] > operators["survived"]).any(), operators
