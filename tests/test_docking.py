# -*- coding: utf-8 -*-

"""
Tests for the docking interface: contract, argument construction, parsing, null.

**No docking binary exists in this environment and none is simulated.** What is
tested here is therefore everything that can honestly be tested without one:

* the abstract contract -- that a backend cannot exist without declaring its
  polarity and units, and that ``fitness`` normalises the sign;
* the command line :class:`~pepflex.molecule.docking.SubprocessDockingBackend`
  builds, which is pure string substitution and needs no binary;
* the parsing of **recorded fixture text written by hand** from the documented
  AutoDock Vina and smina output formats;
* the null backend's refusal, and that it names what to install.

What is *not* tested, and is marked as such, is a real docking run. There is no
fake ``vina`` executable here pretending to produce affinities: a test against
a fake binary tests the fake. The one test that would need a real program is
guarded by ``pytest.mark.skipif`` and skips.
"""

import os

import pytest

from pepflex.molecule import conformers as cf
from pepflex.molecule import docking as dk

PARACETAMOL = "CC(=O)Nc1ccc(O)cc1"

#: Recorded AutoDock Vina 1.2 stdout. Written by hand from the documented
#: format; it did not come out of a binary, here or anywhere.
VINA_FIXTURE = """\
AutoDock Vina v1.2.5

Scoring function : vina
Rigid receptor: receptor.pdbqt
Ligand: ligand.pdbqt
Grid center: X 12.400 Y -3.100 Z 28.000

mode |   affinity | dist from best mode
     | (kcal/mol) | rmsd l.b.| rmsd u.b.
-----+------------+----------+----------
   1       -9.412      0.000      0.000
   2       -8.771      1.843      2.964
   3       -8.105      2.117      3.482
   4       -7.330      3.009      5.112
"""

#: Recorded smina ``--score_only`` stdout, likewise written by hand.
SMINA_FIXTURE = """\
   _mi_na
smina is based off AutoDock Vina. Please cite appropriately.

Weights      Terms
-0.035579    gauss(o=0,_w=0.5,_c=8)
-0.005156    gauss(o=3,_w=2,_c=8)

Using random seed: 42
Affinity: -7.52431 (kcal/mol)
Intramolecular energy: 1.23456
Term values, before weighting:
##  -0.1 2.3 0.0
"""

#: Output that is real-looking but carries no affinity at all.
UNPARSEABLE_FIXTURE = "Error: could not read the ligand file.\n"


# --------------------------------------------------------------------------
# The contract
# --------------------------------------------------------------------------

def test_a_backend_cannot_be_instantiated_without_declaring_its_polarity():
    """``higher_is_better`` is abstract on purpose: guessing it inverts selection."""
    class Incomplete(dk.DockingBackend):
        """A backend that forgot the two things it must declare."""

        def score(self, smiles, ensemble):
            """
            Returns nothing useful.

            Args:
                smiles (str): Ignored.
                ensemble: Ignored.

            Returns:
                float: Zero.
            """
            return 0.0

    with pytest.raises(TypeError):
        Incomplete()


def test_a_complete_backend_satisfies_the_contract():
    """The minimum a usable backend has to supply is three members."""
    backend = _ProbabilityBackend()
    assert backend.higher_is_better is True
    assert backend.score_units == "probability"
    assert backend.score(PARACETAMOL, cf.EMPTY_ENSEMBLE) == 0.75
    assert "higher_is_better=True" in repr(backend)


def test_fitness_normalises_the_sign_so_larger_is_always_better():
    """This is the method that keeps a maximising framework from optimising badly."""
    affinity = _AffinityBackend()
    probability = _ProbabilityBackend()
    # An affinity of -9.4 kcal/mol is a good binder, so its fitness is +9.4.
    assert affinity.score(PARACETAMOL, cf.EMPTY_ENSEMBLE) == -9.4
    assert affinity.fitness(PARACETAMOL, cf.EMPTY_ENSEMBLE) == 9.4
    # A probability needs no flip.
    assert probability.fitness(PARACETAMOL, cf.EMPTY_ENSEMBLE) == 0.75


def test_fitness_fetches_an_ensemble_when_none_is_supplied():
    """A backend scores; the conformer cache embeds. The split must be wired up."""
    backend = _EnsembleSizeBackend()
    value = backend.fitness(PARACETAMOL, num_confs=2)
    assert value >= 1


def test_score_many_isolates_per_molecule_failure():
    """One unscorable structure in a generation must not abort the generation."""
    backend = _PickyBackend()
    results = backend.score_many([PARACETAMOL, "C1#CC1", "c1ccccc1"],
                                 num_confs=1)
    assert len(results) == 3
    assert [r.ok for r in results] == [True, False, True]
    assert results[1].error
    assert results[1].score != results[1].score  # NaN, as declared


def test_score_many_checks_readiness_once_before_the_batch():
    """A misconfigured backend must fail before 200 molecules are attempted."""
    with pytest.raises(dk.DockingError):
        dk.NullDockingBackend().score_many([PARACETAMOL])


def test_a_docking_result_defaults_to_not_ok():
    """The safe default for a result object is "this is not a score"."""
    result = dk.DockingResult(smiles=PARACETAMOL)
    assert result.ok is False
    assert result.score != result.score
    assert result.extra == {}


# --------------------------------------------------------------------------
# The null backend
# --------------------------------------------------------------------------

def test_the_null_backend_raises_an_actionable_error():
    """It must name the binaries, the receptor and the box, not just complain."""
    with pytest.raises(dk.DockingError) as excinfo:
        dk.NullDockingBackend().score(PARACETAMOL, cf.EMPTY_ENSEMBLE)
    message = str(excinfo.value)
    for expected in ("vina", "smina", "receptor", "SubprocessDockingBackend",
                     "box"):
        assert expected in message, expected
    assert "pip install" not in message or "vina.scripps.edu" in message


def test_the_null_backend_does_not_fabricate_a_score():
    """There is no code path through it that returns a number."""
    backend = dk.NullDockingBackend()
    for call in (lambda: backend.score(PARACETAMOL, cf.EMPTY_ENSEMBLE),
                 lambda: backend.fitness(PARACETAMOL, cf.EMPTY_ENSEMBLE),
                 backend.check_ready):
        with pytest.raises(dk.DockingError):
            call()


def test_the_null_backend_declares_the_vina_convention():
    """Swapping a real backend in must not flip a selection step by surprise."""
    assert dk.NullDockingBackend().higher_is_better is False
    assert dk.NullDockingBackend().score_units == "none"


def test_a_reason_is_prepended_to_the_install_hint():
    """A configuration error should say which key was missing, then what to do."""
    with pytest.raises(dk.DockingError, match="receptor was not configured"):
        dk.NullDockingBackend("The receptor was not configured.").check_ready()


# --------------------------------------------------------------------------
# Argument construction
# --------------------------------------------------------------------------

def test_the_vina_command_line_is_built_as_documented():
    """Pure substitution, so it is testable without a binary -- and is."""
    backend = dk.SubprocessDockingBackend(
        binary="/opt/vina", receptor="/data/kinase.pdbqt",
        box_center=(12.4, -3.1, 28.0), box_size=(22.0, 20.0, 18.0),
        exhaustiveness=16, num_modes=5, seed=7, cpu=2)
    command = backend.build_command("/tmp/lig.sdf", "/tmp/out.sdf",
                                    "/tmp/d.log")
    assert command[0] == "/opt/vina"
    pairs = dict(zip(command[1::2], command[2::2]))
    assert pairs["--receptor"] == "/data/kinase.pdbqt"
    assert pairs["--ligand"] == "/tmp/lig.sdf"
    assert pairs["--out"] == "/tmp/out.sdf"
    assert pairs["--center_x"] == "12.4"
    assert pairs["--center_y"] == "-3.1"
    assert pairs["--center_z"] == "28.0"
    assert pairs["--size_x"] == "22.0"
    assert pairs["--exhaustiveness"] == "16"
    assert pairs["--num_modes"] == "5"
    assert pairs["--seed"] == "7"
    assert pairs["--cpu"] == "2"


def test_the_smina_score_only_command_needs_no_box():
    """Rescoring a supplied pose has no search, so no search box is required."""
    backend = dk.SubprocessDockingBackend(
        binary="smina", receptor="/data/kinase.pdb",
        command_template=dk.SMINA_SCORE_ONLY_TEMPLATE)
    command = backend.build_command("/tmp/lig.sdf", "/tmp/out.sdf")
    assert "--score_only" in command
    assert not any(part.startswith("--center") for part in command)


def test_a_template_needing_a_box_without_one_is_rejected_at_construction():
    """Failing at construction beats failing on the thousandth molecule."""
    with pytest.raises(ValueError, match="box_center"):
        dk.SubprocessDockingBackend(binary="vina", receptor="/data/r.pdbqt")


def test_an_unknown_template_field_is_reported_with_the_valid_ones():
    """A user editing the template deserves to be told what is available."""
    backend = dk.SubprocessDockingBackend(
        binary="vina", receptor="/data/r.pdbqt",
        command_template=("{binary}", "--flex", "{flexible_residues}"))
    with pytest.raises(dk.DockingError, match="unknown field"):
        backend.build_command("/tmp/l.sdf", "/tmp/o.sdf")


def test_a_custom_template_is_honoured_verbatim():
    """Everything program-specific is a constructor argument, not a hard-coded one."""
    backend = dk.SubprocessDockingBackend(
        binary="gnina", receptor="/data/r.pdb",
        command_template=("{binary}", "-r", "{receptor}", "-l", "{ligand}",
                          "--cnn_scoring", "rescore"),
        higher_is_better=True, score_units="CNNaffinity")
    assert backend.build_command("/l.sdf", "/o.sdf") == [
        "gnina", "-r", "/data/r.pdb", "-l", "/l.sdf", "--cnn_scoring",
        "rescore"]
    assert backend.higher_is_better is True
    assert backend.score_units == "CNNaffinity"


def test_a_backend_can_be_constructed_on_a_machine_that_cannot_run_it():
    """Which is exactly what makes every test above possible."""
    backend = dk.SubprocessDockingBackend(
        binary="/nonexistent/vina", receptor="/nonexistent/r.pdbqt",
        box_center=(0.0, 0.0, 0.0))
    assert backend.build_command("/l.sdf", "/o.sdf")
    with pytest.raises(dk.DockingError, match="not found on PATH"):
        backend.check_ready()


def test_a_missing_receptor_is_reported_separately_from_a_missing_binary():
    """Two different mistakes deserve two different messages."""
    backend = dk.SubprocessDockingBackend(
        binary="python3", receptor="/nonexistent/receptor.pdbqt",
        box_center=(0.0, 0.0, 0.0))
    with pytest.raises(dk.DockingError, match="does not exist"):
        backend.check_ready()


# --------------------------------------------------------------------------
# Parsing recorded fixture text
# --------------------------------------------------------------------------

def test_the_vina_affinity_table_is_parsed():
    """Rows are matched structurally, so a changed header does not break it."""
    modes = dk.parse_vina_output(VINA_FIXTURE)
    assert modes == [(1, -9.412), (2, -8.771), (3, -8.105), (4, -7.330)]


def test_the_vina_parser_ignores_everything_that_is_not_a_table_row():
    """Banner, paths and the grid centre must not be mistaken for affinities."""
    assert dk.parse_vina_output("AutoDock Vina v1.2.5\nGrid center: X 12.4\n") \
        == []
    assert dk.parse_vina_output("") == []
    assert dk.parse_vina_output(UNPARSEABLE_FIXTURE) == []


def test_the_smina_score_only_affinity_is_parsed():
    """``Affinity:`` lines, not the weights table above them."""
    assert dk.parse_smina_score_only(SMINA_FIXTURE) == [-7.52431]
    assert dk.parse_smina_score_only("") == []


def test_the_default_parser_returns_the_best_mode():
    """Best means most negative for an affinity, which is why polarity is declared."""
    parser = dk.SubprocessDockingBackend._default_parser
    assert parser(VINA_FIXTURE) == -9.412
    assert parser(SMINA_FIXTURE) == -7.52431


def test_unparseable_output_raises_rather_than_defaulting_to_zero():
    """A run whose output cannot be read has not produced a score."""
    with pytest.raises(dk.DockingError, match="Could not parse an affinity"):
        dk.SubprocessDockingBackend._default_parser(UNPARSEABLE_FIXTURE)


def test_the_error_quotes_the_output_it_could_not_read():
    """Otherwise debugging a parser against a new release is guesswork."""
    with pytest.raises(dk.DockingError) as excinfo:
        dk.SubprocessDockingBackend._default_parser("surprising output")
    assert "surprising output" in str(excinfo.value)


# --------------------------------------------------------------------------
# Ligand preparation
# --------------------------------------------------------------------------

def test_the_ligand_writer_writes_every_conformer(tmp_path):
    """A docking program is handed the whole ensemble, not just one pose."""
    from rdkit import Chem

    ensemble = cf.generate_conformers(PARACETAMOL, num_confs=3,
                                      prune_rms_thresh=-1.0)
    path = str(tmp_path / "ligand.sdf")
    dk.SubprocessDockingBackend._write_sdf(ensemble.mol, ensemble.conf_ids,
                                           path)
    assert os.path.isfile(path)
    supplier = Chem.SDMolSupplier(path, removeHs=False)
    written = [mol for mol in supplier if mol is not None]
    assert len(written) == 3
    assert all(mol.GetNumConformers() == 1 for mol in written)


def test_an_empty_ensemble_is_unscorable_rather_than_zero_scoring():
    """A strained structure has no geometry to dock, and that is not a score."""
    backend = dk.SubprocessDockingBackend(
        binary="vina", receptor="/data/r.pdbqt", box_center=(0.0, 0.0, 0.0))
    with pytest.raises(dk.DockingError, match="nothing to dock"):
        backend.score("C1#CC1", cf.EMPTY_ENSEMBLE)


# --------------------------------------------------------------------------
# Binary discovery, and the one test that needs a real program
# --------------------------------------------------------------------------

def test_binary_discovery_reports_honestly():
    """In this environment the honest answer is "none"."""
    assert dk.find_docking_binary(["definitely-not-a-docking-program"]) is None
    assert dk.docking_binary_available(["definitely-not-a-docking-program"]) \
        is False
    # Discovery itself works; it finds a real executable when asked for one.
    assert dk.find_docking_binary(["python3"]) is not None


@pytest.mark.skipif(not dk.docking_binary_available(),
                    reason="no vina/smina/gnina/qvina2 binary is installed; "
                           "the subprocess backend is untested against a real "
                           "docking program and is documented as such")
def test_a_real_docking_run_produces_a_score():  # pragma: no cover
    """Skipped here, by design. Nothing stands in for a real binary.

    This is the only test that would validate the adapter end to end, and it
    cannot run in this environment. It is left in place, skipping, so that a
    user who does install a binary and a receptor gets the check rather than a
    silent gap -- and so that the absence is visible in the suite's output
    instead of being invisible.
    """
    binary = dk.find_docking_binary()
    receptor = os.environ.get("PEPFLEX_TEST_RECEPTOR", "")
    if not receptor or not os.path.isfile(receptor):
        pytest.skip("set PEPFLEX_TEST_RECEPTOR to a prepared receptor file")
    backend = dk.SubprocessDockingBackend(
        binary=binary, receptor=receptor,
        command_template=dk.SMINA_SCORE_ONLY_TEMPLATE)
    ensemble = cf.conformer_ensemble(PARACETAMOL, num_confs=1)
    assert isinstance(backend.score(PARACETAMOL, ensemble), float)


def test_the_module_documents_that_the_adapter_is_untested_here():
    """The warning is load-bearing; deleting it must break a test."""
    assert "never been run against a real" in dk.__doc__
    assert "fabricates a score" in dk.__doc__
    assert "UNTESTED" in dk.SubprocessDockingBackend.__doc__.upper()


# --------------------------------------------------------------------------
# Test-only backends
# --------------------------------------------------------------------------

class _AffinityBackend(dk.DockingBackend):
    """A backend standing in for a vina-style affinity, for contract tests only."""

    name = "affinity-stub"

    @property
    def higher_is_better(self) -> bool:
        """Returns False: a more negative affinity is a better one."""
        return False

    @property
    def score_units(self) -> str:
        """Returns ``"kcal/mol"``."""
        return "kcal/mol"

    def score(self, smiles, ensemble) -> float:
        """
        Returns a fixed number.

        This is **not** a docking score and is not presented as one: it is a
        constant used to check that :meth:`DockingBackend.fitness` flips the
        sign. No test in this file treats it as chemistry.

        Args:
            smiles (str): Ignored.
            ensemble: Ignored.

        Returns:
            float: ``-9.4``.
        """
        return -9.4


class _ProbabilityBackend(dk.DockingBackend):
    """A backend standing in for an ML rescorer, for contract tests only."""

    name = "probability-stub"

    @property
    def higher_is_better(self) -> bool:
        """Returns True: a higher probability is a better one."""
        return True

    @property
    def score_units(self) -> str:
        """Returns ``"probability"``."""
        return "probability"

    def score(self, smiles, ensemble) -> float:
        """
        Returns a fixed number, not a prediction.

        Args:
            smiles (str): Ignored.
            ensemble: Ignored.

        Returns:
            float: ``0.75``.
        """
        return 0.75


class _EnsembleSizeBackend(_ProbabilityBackend):
    """Reports the ensemble size, to check that the ensemble really arrives."""

    name = "ensemble-size-stub"

    def score(self, smiles, ensemble) -> float:
        """
        Returns the number of conformers it was handed.

        Args:
            smiles (str): Ignored.
            ensemble (ConformerEnsemble): The ensemble under test.

        Returns:
            float: Its length.

        Raises:
            DockingError: If the ensemble is empty.
        """
        if not ensemble:
            raise dk.DockingError("no conformers")
        return float(len(ensemble))


class _PickyBackend(_ProbabilityBackend):
    """Fails on anything that cannot be embedded, to check failure isolation."""

    name = "picky-stub"

    def score(self, smiles, ensemble) -> float:
        """
        Returns a constant for embeddable molecules and raises for the rest.

        Args:
            smiles (str): Used only in the message.
            ensemble (ConformerEnsemble): Checked for emptiness.

        Returns:
            float: ``0.75``.

        Raises:
            DockingError: If the ensemble is empty.
        """
        if not ensemble:
            raise dk.DockingError(f"no geometry for {smiles}")
        return 0.75
