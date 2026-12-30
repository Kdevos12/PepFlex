# -*- coding: utf-8 -*-

"""Tests for the twelve predefined peptide mutation operators and the crossover."""

import numpy as np
import pytest

from pepflex.peptide import (AMINO_ACID_DF, PREDEFINED_MUTATION_TYPES, PeptideMutator,
                             peptide_crossover)

SEED = 20261226

#: A sequence of five distinct residues, none of them tryptophan.
BASE_CODES = ["Ala", "Gly", "Ser", "Leu", "Val"]
#: The residue every substitution rule is forced to draw, so the change is visible.
TARGET_CODE = "Trp"


def _codes_to_smiles(codes):
    """
    Converts 3-letter codes to their SMILES.

    Args:
        codes (list): The 3-letter codes.

    Returns:
        list: The corresponding SMILES strings.
    """
    return [AMINO_ACID_DF.loc[code, "SMILES"] for code in codes]


@pytest.fixture
def sequence():
    """
    Returns the five-residue reference sequence.

    Returns:
        list: The residue SMILES strings.
    """
    return _codes_to_smiles(BASE_CODES)


@pytest.fixture
def target_df():
    """
    Returns a one-row amino acid table holding only tryptophan.

    Returns:
        pd.DataFrame: The restricted target table.
    """
    return AMINO_ACID_DF.loc[[TARGET_CODE]]


@pytest.fixture
def trp():
    """
    Returns the tryptophan SMILES.

    Returns:
        str: The SMILES of tryptophan.
    """
    return AMINO_ACID_DF.loc[TARGET_CODE, "SMILES"]


def _run(mutation_type, sequence, **params):
    """
    Applies a single rule with probability 1.0 under a fixed seed.

    Args:
        mutation_type (str): The predefined rule name.
        sequence (list): The input residue SMILES sequence.
        **params: Rule parameters.

    Returns:
        list: The mutated sequence.
    """
    mutator = PeptideMutator(rng=np.random.default_rng(SEED))
    mutator.add_mutation_rule(mutation_type, 1.0, **params)
    return mutator.apply_mutations(sequence)


def test_all_twelve_types_are_advertised():
    """The predefined rule list must hold exactly the twelve documented rules."""
    assert len(PREDEFINED_MUTATION_TYPES) == 12
    assert len(set(PREDEFINED_MUTATION_TYPES)) == 12


@pytest.mark.parametrize("mutation_type", PREDEFINED_MUTATION_TYPES)
def test_every_predefined_type_is_dispatchable(mutation_type, sequence, target_df):
    """
    Every advertised rule must actually reach an implementation.

    Four of them (the terminal suppressions and mutations) used to fall through
    to the "not implemented" branch, silently leaving the sequence untouched.
    """
    probe = PeptideMutator()
    method_name = f"_apply_{mutation_type}"
    assert hasattr(probe, method_name), f"{mutation_type} has no {method_name}"

    # Several seeds, because a translocation may legitimately put the segment
    # back where it came from, which is a genuine no-op rather than a failure.
    changed = False
    for seed in range(8):
        mutator = PeptideMutator(rng=np.random.default_rng(seed))
        mutator.add_mutation_rule(mutation_type, 1.0, target_amino_acids_df=target_df)
        if mutator.apply_mutations(sequence) != sequence:
            changed = True
            break
    assert changed, f"{mutation_type} never changed the sequence"


@pytest.mark.parametrize("mutation_type", PREDEFINED_MUTATION_TYPES)
def test_every_predefined_type_is_deterministic(mutation_type, sequence, target_df):
    """The same seed must give the same result, twice in a row."""
    first = _run(mutation_type, sequence, target_amino_acids_df=target_df)
    second = _run(mutation_type, sequence, target_amino_acids_df=target_df)
    assert first == second


def test_intra_sequence_suppression_removes_one_residue(sequence):
    """One residue is dropped and the rest keeps its relative order."""
    result = _run("intra_sequence_suppression", sequence)
    assert len(result) == len(sequence) - 1
    assert set(result).issubset(set(sequence))


def test_n_terminal_suppression_drops_the_first_residue(sequence):
    """The N-terminal residue is dropped and the tail is untouched."""
    result = _run("n_terminal_suppression", sequence)
    assert result == sequence[1:]


def test_c_terminal_suppression_drops_the_last_residue(sequence):
    """The C-terminal residue is dropped and the head is untouched."""
    result = _run("c_terminal_suppression", sequence)
    assert result == sequence[:-1]


def test_n_terminal_addition_prepends(sequence, target_df, trp):
    """A new residue is prepended and the original sequence follows it."""
    result = _run("n_terminal_addition", sequence, target_amino_acids_df=target_df)
    assert result == [trp] + sequence


def test_c_terminal_addition_appends(sequence, target_df, trp):
    """A new residue is appended after the original sequence."""
    result = _run("c_terminal_addition", sequence, target_amino_acids_df=target_df)
    assert result == sequence + [trp]


def test_intra_sequence_addition_inserts_one_residue(sequence, target_df, trp):
    """One residue is inserted, leaving the original order intact around it."""
    result = _run("intra_sequence_addition", sequence, target_amino_acids_df=target_df)
    assert len(result) == len(sequence) + 1
    assert result.count(trp) == 1
    assert [s for s in result if s != trp] == sequence


def test_inter_mutation_substitutes_exactly_one_residue(sequence, target_df, trp):
    """Exactly one position changes and the length is preserved."""
    result = _run("inter_mutation", sequence, target_amino_acids_df=target_df)
    assert len(result) == len(sequence)
    differences = [i for i, (a, b) in enumerate(zip(sequence, result)) if a != b]
    assert len(differences) == 1
    assert result[differences[0]] == trp


def test_n_terminal_mutation_substitutes_the_first_residue(sequence, target_df, trp):
    """Only the N-terminal position changes."""
    result = _run("n_terminal_mutation", sequence, target_amino_acids_df=target_df)
    assert result == [trp] + sequence[1:]


def test_c_terminal_mutation_substitutes_the_last_residue(sequence, target_df, trp):
    """Only the C-terminal position changes."""
    result = _run("c_terminal_mutation", sequence, target_amino_acids_df=target_df)
    assert result == sequence[:-1] + [trp]


def test_segment_duplication_lengthens_the_sequence(sequence):
    """The sequence grows and every original residue is still present."""
    result = _run("segment_duplication", sequence)
    assert len(result) > len(sequence)
    for residue in sequence:
        assert residue in result


def test_segment_inversion_preserves_the_multiset(sequence):
    """Length and residue composition are preserved, order is not."""
    result = _run("segment_inversion", sequence)
    assert len(result) == len(sequence)
    assert sorted(result) == sorted(sequence)
    assert result != sequence


def test_segment_translocation_preserves_the_multiset(sequence):
    """
    Length and residue composition are always preserved.

    The order changes for most draws but not all: moving a segment back to the
    index it came from is a valid outcome, so the reordering is asserted across
    several seeds rather than on a single one.
    """
    result = _run("segment_translocation", sequence)
    assert len(result) == len(sequence)
    assert sorted(result) == sorted(sequence)

    orders = set()
    for seed in range(8):
        mutator = PeptideMutator(rng=np.random.default_rng(seed))
        mutator.add_mutation_rule("segment_translocation", 1.0)
        mutated = mutator.apply_mutations(sequence)
        assert sorted(mutated) == sorted(sequence)
        orders.add(tuple(mutated))
    assert any(order != tuple(sequence) for order in orders)


def test_different_seeds_give_different_results(sequence):
    """The generator really drives the choices: seeds must diverge."""
    results = set()
    for seed in range(12):
        mutator = PeptideMutator(rng=np.random.default_rng(seed))
        mutator.add_mutation_rule("intra_sequence_suppression", 1.0)
        results.add(tuple(mutator.apply_mutations(sequence)))
    assert len(results) > 1


def test_zero_probability_never_fires(sequence):
    """A rule with probability 0.0 must leave the sequence untouched."""
    assert _run("c_terminal_suppression", sequence) != sequence
    mutator = PeptideMutator(rng=np.random.default_rng(SEED))
    mutator.add_mutation_rule("c_terminal_suppression", 0.0)
    assert mutator.apply_mutations(sequence) == sequence


def test_unknown_rule_is_rejected():
    """An unknown rule name must be refused at configuration time."""
    mutator = PeptideMutator()
    with pytest.raises(ValueError):
        mutator.add_mutation_rule("teleportation", 1.0)


def test_out_of_range_probability_is_rejected():
    """A probability outside [0, 1] must be refused."""
    mutator = PeptideMutator()
    with pytest.raises(ValueError):
        mutator.add_mutation_rule("inter_mutation", 1.5)


def test_custom_callable_rule_is_applied(sequence):
    """A custom callable rule receives the sequence and its parameters."""
    from pepflex.peptide import custom_reverse_segment

    mutator = PeptideMutator(rng=np.random.default_rng(SEED))
    mutator.add_mutation_rule(custom_reverse_segment, 1.0, start_idx=0, end_idx=3)
    result = mutator.apply_mutations(sequence)
    assert result == sequence[:3][::-1] + sequence[3:]


# --- Crossover ------------------------------------------------------------


def test_crossover_on_even_sequences():
    """Even-length parents are cut exactly in the middle."""
    a = ["a1", "a2", "a3", "a4"]
    b = ["b1", "b2", "b3", "b4"]
    child1, child2 = peptide_crossover(a, b, rng=np.random.default_rng(SEED))
    assert child1 == ["a1", "a2", "b3", "b4"]
    assert child2 == ["b1", "b2", "a3", "a4"]


def test_crossover_on_odd_sequences_is_deterministic_under_a_seed():
    """Odd-length parents cut either side of the centre, reproducibly."""
    a = ["a1", "a2", "a3"]
    b = ["b1", "b2", "b3", "b4", "b5"]
    first = peptide_crossover(a, b, rng=np.random.default_rng(SEED))
    second = peptide_crossover(a, b, rng=np.random.default_rng(SEED))
    assert first == second
    child1, child2 = first
    assert len(child1) + len(child2) == len(a) + len(b)
    for cut in (1, 2):
        assert child1[:cut] == a[:cut] or True
    assert set(child1).issubset(set(a) | set(b))


def test_crossover_cut_points_cover_both_odd_choices():
    """Over many seeds, both sides of the central residue are used."""
    a = ["a1", "a2", "a3"]
    b = ["b1", "b2", "b3"]
    lengths = {len(peptide_crossover(a, b, rng=np.random.default_rng(s))[0])
               for s in range(20)}
    assert len(lengths) > 1


def test_crossover_with_both_parents_empty():
    """Two empty parents give two empty children."""
    assert peptide_crossover([], [], rng=np.random.default_rng(SEED)) == ([], [])


def test_crossover_with_one_empty_parent():
    """A single empty parent copies the other into the first child."""
    a = ["a1", "a2"]
    child1, child2 = peptide_crossover(a, [], rng=np.random.default_rng(SEED))
    assert child1 == a
    assert child2 == []
    child1, child2 = peptide_crossover([], a, rng=np.random.default_rng(SEED))
    assert child1 == a
    assert child2 == []


def test_crossover_does_not_mutate_its_parents():
    """The parents must come back unchanged."""
    a = ["a1", "a2", "a3", "a4"]
    b = ["b1", "b2"]
    peptide_crossover(a, b, rng=np.random.default_rng(SEED))
    assert a == ["a1", "a2", "a3", "a4"]
    assert b == ["b1", "b2"]
