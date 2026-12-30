# -*- coding: utf-8 -*-

"""
The docking interface: a contract, a subprocess reference adapter, and no fakes.

A fitness function in structure-based design is usually a docking score, so a
framework for evolutionary screening needs somewhere for one to plug in. What
it must **not** do is invent one. This module therefore ships an *interface*
and a *reference implementation that shells out to a binary you supply*, and
nothing that produces a number without a docking program having produced it.

.. warning::

   **The subprocess backend in this module has never been run against a real
   docking binary.** The environment PepFlex was developed in has no vina,
   smina, qvina or gnina executable and no network route to obtain one, so what
   is tested here is exactly what can be tested without one: the command line
   that :class:`SubprocessDockingBackend` constructs, the working directory and
   input files it prepares, and the parsing of recorded output text written by
   hand from the documented formats. **The adapter is unvalidated against real
   output and must be verified against your own binary before any result from
   it is trusted.** Treat the parsing in particular as a starting point:
   AutoDock Vina's table format has changed between releases and smina's
   ``--score_only`` output differs from its docking output.

   Nothing here fabricates a score. :class:`NullDockingBackend` raises with
   installation instructions, and the subprocess backend raises
   :class:`DockingError` rather than returning a sentinel when the binary is
   missing, the run fails, or the output cannot be parsed.

Design
------

:class:`DockingBackend` is deliberately thin, because the only thing every
docking program agrees on is "molecule in, number out":

* it takes a molecule **and its conformer ensemble**, because a docking
  program needs 3D input and because
  :mod:`pepflex.molecule.conformers` already knows how to produce and cache
  one. Passing the ensemble rather than re-embedding inside each backend keeps
  the expensive step under the cache;
* it **declares its polarity**. :attr:`DockingBackend.higher_is_better` is an
  abstract property for a reason: a Vina affinity in kcal/mol is better when it
  is more negative, a ChemPLP or Glide gscore has its own convention, and an
  ML rescorer usually reports a probability where higher wins. A selection
  operator that guesses wrong optimises for the worst binders in the pool and
  looks like it is working, so the direction is part of the contract rather
  than a convention;
* it exposes :meth:`DockingBackend.fitness`, which flips the sign when needed
  so a maximising framework can consume any backend uniformly. **Use that in a
  fitness function**, not :meth:`DockingBackend.score`.

Failure is loud here, unlike everywhere else in this package. An operator that
cannot transform a molecule has found ordinary chemistry and returns an empty
list; a docking backend that cannot score a molecule has a configuration or
installation problem, and silently returning ``0.0`` or ``nan`` from it would
corrupt a whole campaign. Per-molecule failure is reported as
:class:`DockingResult` with ``ok=False`` through :meth:`score_many`, so one bad
structure does not abort a generation; setup failure raises.

References:
    Trott, O.; Olson, A. J. AutoDock Vina: improving the speed and accuracy of
    docking with a new scoring function, efficient optimization, and
    multithreading. *J. Comput. Chem.* 2010, 31, 455-461.
    DOI: 10.1002/jcc.21334 -- the output format the default parser targets.

    Eberhardt, J.; Santos-Martins, D.; Tillack, A. F.; Forli, S. AutoDock Vina
    1.2.0: new docking methods, expanded force field, and Python bindings.
    *J. Chem. Inf. Model.* 2021, 61, 3891-3898. -- the 1.2 output table, whose
    header differs from 1.1's.

    Koes, D. R.; Baumgartner, M. P.; Camacho, C. J. Lessons learned in
    empirical scoring with smina from the CSAR 2011 benchmarking exercise.
    *J. Chem. Inf. Model.* 2013, 53, 1893-1904. -- smina, and its
    ``--score_only`` mode.

    McNutt, A. T. et al. GNINA 1.0: molecular docking with deep learning.
    *J. Cheminform.* 2021, 13, 43.

    O'Boyle, N. M. et al. Open Babel: an open chemical toolbox.
    *J. Cheminform.* 2011, 3, 33. -- the usual SDF-to-PDBQT conversion step a
    vina-style command template has to include.

    Tran-Nguyen, V.-K.; Junaid, M.; Simeon, S.; Ballester, P. J. A practical
    guide to machine-learning scoring for structure-based virtual screening.
    *Nat. Protoc.* 2023, 18, 3460-3511. -- why the polarity of a score must be
    declared rather than assumed.
"""

import logging
import os
import re
import shutil
import subprocess
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .conformers import ConformerEnsemble, conformer_ensemble

logger = logging.getLogger(__name__)

try:
    from rdkit import Chem
except ImportError:  # pragma: no cover - exercised only without RDKit
    Chem = None

__all__ = [
    "DockingError",
    "DockingResult",
    "DockingBackend",
    "NullDockingBackend",
    "SubprocessDockingBackend",
    "VINA_COMMAND_TEMPLATE",
    "SMINA_SCORE_ONLY_TEMPLATE",
    "parse_vina_output",
    "parse_smina_score_only",
    "find_docking_binary",
    "docking_binary_available",
    "DOCKING_INSTALL_HINT",
]


#: What to tell a user who asked for a docking score without a docking program.
DOCKING_INSTALL_HINT = (
    "No docking backend is configured. PepFlex ships the interface, not a "
    "docking program: there is no bundled scoring function and none is "
    "simulated.\n"
    "To dock, you need all three of:\n"
    "  1. A docking binary on PATH or at a known path. AutoDock Vina "
    "(https://vina.scripps.edu, Apache-2.0), smina "
    "(https://github.com/mwojcikowski/smina, GPL-2.0) and gnina "
    "(https://github.com/gnina/gnina, Apache-2.0) are the usual choices.\n"
    "  2. A prepared receptor file (PDBQT for vina, PDB or PDBQT for smina) "
    "and a search box -- centre and size in angstrom, or a reference ligand "
    "for smina's --autobox_ligand.\n"
    "  3. A SubprocessDockingBackend configured with that binary, that "
    "receptor and a command template, or your own DockingBackend subclass.\n"
    "Example:\n"
    "    from pepflex.molecule.docking import SubprocessDockingBackend\n"
    "    backend = SubprocessDockingBackend(\n"
    "        binary='/usr/local/bin/smina',\n"
    "        receptor='/data/kinase.pdbqt',\n"
    "        box_center=(12.4, -3.1, 28.0), box_size=(20.0, 20.0, 20.0))\n"
    "Note that SubprocessDockingBackend is UNTESTED against a real binary; "
    "verify its command line and its parsing against your installation before "
    "trusting a campaign to it."
)

#: Command template for an AutoDock Vina-style run. Formatted with
#: ``binary``, ``receptor``, ``ligand``, ``out``, ``log``, ``cx`` ``cy`` ``cz``
#: (box centre), ``sx`` ``sy`` ``sz`` (box size), ``exhaustiveness``,
#: ``num_modes``, ``seed`` and ``cpu``. Vina needs PDBQT input, so a real
#: pipeline inserts an Open Babel or Meeko conversion step ahead of this; the
#: template is a *starting point*, which is why it is a module-level, editable
#: constant rather than a hard-coded string.
VINA_COMMAND_TEMPLATE: Tuple[str, ...] = (
    "{binary}", "--receptor", "{receptor}", "--ligand", "{ligand}",
    "--out", "{out}",
    "--center_x", "{cx}", "--center_y", "{cy}", "--center_z", "{cz}",
    "--size_x", "{sx}", "--size_y", "{sy}", "--size_z", "{sz}",
    "--exhaustiveness", "{exhaustiveness}", "--num_modes", "{num_modes}",
    "--seed", "{seed}", "--cpu", "{cpu}",
)

#: Command template for smina's ``--score_only`` mode, which rescores the pose
#: it is given instead of searching -- the cheap option when the conformer
#: ensemble is already where you want it. Formatted with the same fields.
SMINA_SCORE_ONLY_TEMPLATE: Tuple[str, ...] = (
    "{binary}", "--receptor", "{receptor}", "--ligand", "{ligand}",
    "--score_only", "--cpu", "{cpu}",
)


class DockingError(RuntimeError):
    """
    Raised when a docking backend cannot produce a score it was asked for.

    Deliberately an error rather than a sentinel value: a docking score that
    quietly becomes 0.0 on failure silently reweights an entire selection step.
    """


@dataclass(frozen=True)
class DockingResult:
    """
    One molecule's docking outcome, successful or not.

    Attributes:
        smiles (str): The molecule that was scored.
        score (float): The backend's raw score, in the backend's own units and
            polarity. ``float("nan")`` when ``ok`` is False.
        ok (bool): Whether the score is meaningful.
        error (str): Why it is not, when ``ok`` is False.
        pose_path (Optional[str]): Path to the written pose file, when the
            backend kept one.
        extra (Dict[str, Any]): Backend-specific detail, such as the full
            per-mode affinity table.
    """

    smiles: str = ""
    score: float = float("nan")
    ok: bool = False
    error: str = ""
    pose_path: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class DockingBackend(ABC):
    """
    The contract every docking backend satisfies.

    A backend takes **a molecule together with a conformer ensemble** and
    returns one number. It must declare whether that number is better when it
    is larger or smaller, because nothing downstream can work that out.

    Implementing one means supplying three things:

    * :attr:`higher_is_better` -- the polarity. Not optional, not defaulted.
    * :attr:`score_units` -- what the number means, for the record.
    * :meth:`score` -- molecule plus ensemble in, float out, raising
      :class:`DockingError` when it cannot.

    Everything else -- sign normalisation in :meth:`fitness`, batching with
    per-molecule error isolation in :meth:`score_many`, ensemble resolution in
    :meth:`ensemble_for` -- is implemented here once.

    A backend is responsible for *scoring*, never for *embedding*: the ensemble
    arrives ready, from the cache in :mod:`pepflex.molecule.conformers`, so a
    GA pays the ETKDG cost once per structure rather than once per backend.
    """

    #: Human-readable name, used in log lines and error messages.
    name: str = "docking"

    @property
    @abstractmethod
    def higher_is_better(self) -> bool:
        """
        Returns whether a larger score is a better one.

        False for a Vina-style affinity in kcal/mol, where -11 beats -7; True
        for a probability or a normalised ML score.

        Returns:
            bool: The polarity of :meth:`score`.
        """

    @property
    @abstractmethod
    def score_units(self) -> str:
        """
        Returns the units of :meth:`score`, for the record.

        Returns:
            str: For example ``"kcal/mol"`` or ``"arbitrary"``.
        """

    @abstractmethod
    def score(self, smiles: str, ensemble: ConformerEnsemble) -> float:
        """
        Scores one molecule.

        Args:
            smiles (str): The molecule's canonical SMILES.
            ensemble (ConformerEnsemble): Its conformers. May be empty, in
                which case a backend that needs 3D input must raise rather than
                invent a geometry.

        Returns:
            float: The score, in :attr:`score_units`, with the polarity
                :attr:`higher_is_better` declares.

        Raises:
            DockingError: If the molecule cannot be scored.
        """

    def ensemble_for(self, smiles: str, **conformer_params
                     ) -> ConformerEnsemble:
        """
        Fetches a conformer ensemble for a molecule, from the shared cache.

        Args:
            smiles (str): The molecule's SMILES.
            **conformer_params: Any
                :class:`~pepflex.molecule.conformers.ConformerParams` field.

        Returns:
            ConformerEnsemble: The ensemble, possibly empty.
        """
        return conformer_ensemble(smiles, **conformer_params)

    def fitness(self, smiles: str,
                ensemble: Optional[ConformerEnsemble] = None,
                **conformer_params) -> float:
        """
        Returns the score sign-normalised so that **larger is always better**.

        This is the method a fitness function should call. It hides the
        polarity difference between an affinity and a probability, which is
        exactly the difference that is easy to get backwards and invisible when
        you do.

        Args:
            smiles (str): The molecule's SMILES.
            ensemble (Optional[ConformerEnsemble]): Its conformers. Fetched
                from the cache when omitted.
            **conformer_params: Forwarded to :meth:`ensemble_for` when the
                ensemble has to be fetched.

        Returns:
            float: The score, negated when the backend's polarity says smaller
                is better.

        Raises:
            DockingError: If the molecule cannot be scored.
        """
        if ensemble is None:
            ensemble = self.ensemble_for(smiles, **conformer_params)
        raw = self.score(smiles, ensemble)
        return float(raw) if self.higher_is_better else -float(raw)

    def score_many(self, smiles_list: Sequence[str],
                   **conformer_params) -> List[DockingResult]:
        """
        Scores a list of molecules, isolating per-molecule failure.

        One unscorable structure in a generation of 200 must not abort the
        generation, so a failure here becomes a :class:`DockingResult` with
        ``ok=False`` rather than an exception. A failure of *setup* -- a missing
        binary, an unreadable receptor -- still raises, because every molecule
        would fail the same way and reporting that 200 times is not useful.

        Args:
            smiles_list (Sequence[str]): The molecules to score.
            **conformer_params: Forwarded to :meth:`ensemble_for`.

        Returns:
            List[DockingResult]: One result per input, in order.

        Raises:
            DockingError: If the backend itself is not usable at all.
        """
        self.check_ready()
        results: List[DockingResult] = []
        for smiles in smiles_list:
            try:
                ensemble = self.ensemble_for(smiles, **conformer_params)
                value = self.score(smiles, ensemble)
                results.append(DockingResult(smiles=smiles, score=float(value),
                                             ok=True))
            except DockingError as exc:
                logger.debug("%s could not score %s: %s", self.name, smiles,
                             exc)
                results.append(DockingResult(smiles=smiles, ok=False,
                                             error=str(exc)))
        return results

    def check_ready(self) -> None:
        """
        Verifies that the backend can run at all, raising if it cannot.

        Called once at the top of :meth:`score_many`. The default is a no-op;
        a backend with external requirements should override it so that a
        misconfiguration surfaces before a whole population is attempted.

        Raises:
            DockingError: If the backend is not usable.
        """
        return None

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(name={self.name!r}, "
                f"higher_is_better={self.higher_is_better}, "
                f"units={self.score_units!r})")


class NullDockingBackend(DockingBackend):
    """
    The default backend: it refuses to score, and says what to install.

    This exists so that a pipeline wired for docking fails immediately and
    informatively rather than silently optimising a placeholder. Every call to
    :meth:`score` raises :class:`DockingError` carrying
    :data:`DOCKING_INSTALL_HINT`, which names the binaries, the receptor and
    the box a real backend needs.

    Its polarity is declared as "lower is better", matching the vina-style
    convention most users will substitute, so that swapping a real backend in
    does not flip the direction of a selection step by surprise.
    """

    name = "null"

    def __init__(self, reason: str = ""):
        """
        Initializes the null backend.

        Args:
            reason (str): Extra context prepended to the install hint, e.g.
                which configuration key was missing.
        """
        self.reason = reason

    @property
    def higher_is_better(self) -> bool:
        """Returns False: the vina-style convention this stands in for."""
        return False

    @property
    def score_units(self) -> str:
        """Returns ``"none"``: this backend produces no score."""
        return "none"

    def score(self, smiles: str, ensemble: ConformerEnsemble) -> float:
        """
        Always raises, naming what the user must install and configure.

        Args:
            smiles (str): Ignored.
            ensemble (ConformerEnsemble): Ignored.

        Returns:
            float: Never returns.

        Raises:
            DockingError: Always, with :data:`DOCKING_INSTALL_HINT`.
        """
        prefix = f"{self.reason}\n" if self.reason else ""
        raise DockingError(prefix + DOCKING_INSTALL_HINT)

    def check_ready(self) -> None:
        """
        Always raises.

        Raises:
            DockingError: Always, with :data:`DOCKING_INSTALL_HINT`.
        """
        prefix = f"{self.reason}\n" if self.reason else ""
        raise DockingError(prefix + DOCKING_INSTALL_HINT)


# --------------------------------------------------------------------------
# Output parsing
# --------------------------------------------------------------------------

_VINA_ROW = re.compile(
    r"^\s*(\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")
_SMINA_AFFINITY = re.compile(
    r"^\s*Affinity:\s*(-?\d+\.?\d*)", re.MULTILINE)


def parse_vina_output(text: str) -> List[Tuple[int, float]]:
    """
    Parses the per-mode affinity table AutoDock Vina writes to stdout.

    The table is the block of ``mode | affinity | rmsd l.b. | rmsd u.b.`` rows
    that follows the header. Rows are matched structurally -- an integer and
    three floats on a line of their own -- rather than by locating the header
    text, because the header wording has changed between Vina 1.1 and 1.2 while
    the row shape has not.

    **This parser has not been checked against output from a real binary in
    this environment**; see the module warning.

    Args:
        text (str): The captured stdout.

    Returns:
        List[Tuple[int, float]]: ``(mode, affinity_kcal_per_mol)`` pairs in file
            order. Empty when no table was found.
    """
    modes: List[Tuple[int, float]] = []
    for line in (text or "").splitlines():
        match = _VINA_ROW.match(line)
        if match:
            modes.append((int(match.group(1)), float(match.group(2))))
    return modes


def parse_smina_score_only(text: str) -> List[float]:
    """
    Parses the ``Affinity:`` lines smina writes in ``--score_only`` mode.

    **Unchecked against a real binary in this environment**; see the module
    warning.

    Args:
        text (str): The captured stdout.

    Returns:
        List[float]: One affinity per scored pose, in file order. Empty when
            none was found.
    """
    return [float(value) for value in _SMINA_AFFINITY.findall(text or "")]


def find_docking_binary(
        candidates: Sequence[str] = ("vina", "smina", "gnina", "qvina2")
) -> Optional[str]:
    """
    Returns the path of the first docking binary found on ``PATH``.

    Args:
        candidates (Sequence[str]): Executable names to try, in order.

    Returns:
        Optional[str]: The resolved path, or None when none is installed.
    """
    for name in candidates:
        path = shutil.which(name)
        if path:
            return path
    return None


def docking_binary_available(
        candidates: Sequence[str] = ("vina", "smina", "gnina", "qvina2")
) -> bool:
    """
    Returns whether any docking binary is installed.

    Written for ``pytest.mark.skipif``: the tests that would need a real binary
    are skipped rather than run against a stand-in, because a fake binary
    pretending to be vina tests the fake.

    Args:
        candidates (Sequence[str]): Executable names to try.

    Returns:
        bool: True when at least one is on ``PATH``.
    """
    return find_docking_binary(candidates) is not None


# --------------------------------------------------------------------------
# The reference subprocess adapter
# --------------------------------------------------------------------------

class SubprocessDockingBackend(DockingBackend):
    """
    Reference backend: writes an SDF, runs a user-supplied binary, parses stdout.

    .. warning::

       **Untested against a real docking binary.** None was available where
       this was written (see the module warning), so what the test suite covers
       is argument construction, input preparation and the parsing of recorded
       fixture text -- not a single real docking run. Verify the command line
       and the parser against your own installation before trusting it.

    Everything that differs between docking programs is a constructor
    argument rather than a hard-coded assumption: the command template, the
    working directory, the input writer and the parser. The defaults target an
    AutoDock Vina-style command line.

    Note the input-format gap, stated plainly because it will bite: this writes
    the ligand as **SDF**, and AutoDock Vina reads **PDBQT**. A real pipeline
    either inserts an Open Babel or Meeko conversion into ``command_template``
    or passes ``ligand_writer`` that produces PDBQT. smina and gnina read SDF
    directly and need no conversion. The default is SDF because that is what
    RDKit writes losslessly; it is not a claim that vina will accept it.

    Attributes:
        binary (str): Path to the executable.
        receptor (str): Path to the prepared receptor file.
        box_center (Optional[Tuple[float, float, float]]): Search-box centre.
        box_size (Tuple[float, float, float]): Search-box dimensions.
        command_template (Tuple[str, ...]): Argument template, formatted per
            call with ``str.format``.
        workdir (Optional[str]): Directory for input and output files. A fresh
            temporary directory per call when None.
        parser (Callable[[str], float]): Turns captured stdout into one score.
        timeout (float): Seconds before the subprocess is killed.
        higher_is_better_value (bool): Declared polarity.
    """

    name = "subprocess"

    def __init__(self, binary: str, receptor: str,
                 box_center: Optional[Tuple[float, float, float]] = None,
                 box_size: Tuple[float, float, float] = (20.0, 20.0, 20.0),
                 command_template: Sequence[str] = VINA_COMMAND_TEMPLATE,
                 workdir: Optional[str] = None,
                 parser: Optional[Any] = None,
                 timeout: float = 600.0,
                 exhaustiveness: int = 8, num_modes: int = 9,
                 seed: int = 42, cpu: int = 1,
                 higher_is_better: bool = False,
                 score_units: str = "kcal/mol",
                 keep_poses: bool = False,
                 ligand_writer: Optional[Any] = None):
        """
        Initializes the subprocess backend.

        Args:
            binary (str): Path to, or name on ``PATH`` of, the executable. It
                is **not** resolved here: a backend is allowed to be
                constructed and inspected on a machine that cannot run it,
                which is what makes the argument-construction tests possible.
            receptor (str): Path to the prepared receptor.
            box_center (Optional[Tuple[float, float, float]]): Search-box
                centre in angstrom. Required by templates that reference it.
            box_size (Tuple[float, float, float]): Search-box dimensions.
            command_template (Sequence[str]): Argument template. Each element
                is formatted with ``str.format``; see
                :data:`VINA_COMMAND_TEMPLATE` for the available fields.
            workdir (Optional[str]): Where to write inputs and outputs. A
                per-call temporary directory when None.
            parser (Optional[Callable[[str], float]]): Maps stdout to one
                score. Defaults to "best affinity in the Vina table".
            timeout (float): Subprocess timeout in seconds.
            exhaustiveness (int): Template field.
            num_modes (int): Template field.
            seed (int): Template field. Fixed by default, so a docking run is
                as reproducible as the program allows.
            cpu (int): Template field. 1 by default.
            higher_is_better (bool): Declared polarity of the parsed score.
            score_units (str): Declared units.
            keep_poses (bool): Keep the written pose file and report its path.
            ligand_writer (Optional[Callable]): ``(mol, conf_ids, path) ->
                None``. Defaults to an SDF writer.

        Raises:
            ValueError: If the template references a box centre and none was
                given.
        """
        self.binary = binary
        self.receptor = receptor
        self.box_center = box_center
        self.box_size = box_size
        self.command_template = tuple(command_template)
        self.workdir = workdir
        self.parser = parser or self._default_parser
        self.timeout = float(timeout)
        self.exhaustiveness = int(exhaustiveness)
        self.num_modes = int(num_modes)
        self.seed = int(seed)
        self.cpu = int(cpu)
        self._higher_is_better = bool(higher_is_better)
        self._score_units = str(score_units)
        self.keep_poses = bool(keep_poses)
        self.ligand_writer = ligand_writer or self._write_sdf

        joined = " ".join(self.command_template)
        if "{cx}" in joined and box_center is None:
            raise ValueError(
                "This command template references a search-box centre "
                "({cx}/{cy}/{cz}) but box_center is None. Pass the centre of "
                "the binding site in angstrom, or use a template that does "
                "not need one, such as SMINA_SCORE_ONLY_TEMPLATE."
            )

    @property
    def higher_is_better(self) -> bool:
        """Returns the polarity declared at construction."""
        return self._higher_is_better

    @property
    def score_units(self) -> str:
        """Returns the units declared at construction."""
        return self._score_units

    @staticmethod
    def _default_parser(text: str) -> float:
        """
        Returns the best (most negative) affinity in a Vina-style table.

        Args:
            text (str): Captured stdout.

        Returns:
            float: The best affinity.

        Raises:
            DockingError: If no affinity could be parsed, which is reported
                rather than defaulted: a docking run whose output cannot be
                read has not produced a score.
        """
        modes = parse_vina_output(text)
        if modes:
            return min(affinity for _, affinity in modes)
        smina = parse_smina_score_only(text)
        if smina:
            return min(smina)
        raise DockingError(
            "Could not parse an affinity from the docking program's output. "
            "The first 400 characters were:\n" + (text or "")[:400]
        )

    @staticmethod
    def _write_sdf(mol: Any, conf_ids: Sequence[int], path: str) -> None:
        """
        Writes the ensemble's conformers to an SDF file.

        Args:
            mol (Chem.Mol): The molecule carrying the conformers.
            conf_ids (Sequence[int]): Which conformers to write.
            path (str): Destination path.

        Raises:
            DockingError: If RDKit is unavailable or writing fails.
        """
        if Chem is None:  # pragma: no cover
            raise DockingError("RDKit is required to write a ligand file.")
        try:
            writer = Chem.SDWriter(path)
            try:
                for conf_id in conf_ids:
                    writer.write(mol, confId=int(conf_id))
            finally:
                writer.close()
        except Exception as exc:
            raise DockingError(f"Could not write the ligand file: {exc}")

    def build_command(self, ligand_path: str, out_path: str,
                      log_path: str = "") -> List[str]:
        """
        Builds the argument list for one run, without running anything.

        Public and side-effect free on purpose: this is the part of the adapter
        that **can** be tested without a binary, and it is.

        Args:
            ligand_path (str): Path of the written ligand file.
            out_path (str): Path the program should write poses to.
            log_path (str): Path for a log file, for templates that take one.

        Returns:
            List[str]: The fully substituted argument list.

        Raises:
            DockingError: If the template references a field that was not
                supplied.
        """
        centre = self.box_center or (0.0, 0.0, 0.0)
        fields = {
            "binary": self.binary,
            "receptor": self.receptor,
            "ligand": ligand_path,
            "out": out_path,
            "log": log_path,
            "cx": centre[0], "cy": centre[1], "cz": centre[2],
            "sx": self.box_size[0], "sy": self.box_size[1],
            "sz": self.box_size[2],
            "exhaustiveness": self.exhaustiveness,
            "num_modes": self.num_modes,
            "seed": self.seed,
            "cpu": self.cpu,
        }
        try:
            return [str(part).format(**fields)
                    for part in self.command_template]
        except KeyError as exc:
            raise DockingError(
                f"The command template references an unknown field {exc}. "
                f"Available fields: {sorted(fields)}."
            )

    def check_ready(self) -> None:
        """
        Verifies that the binary and the receptor exist before a batch runs.

        Raises:
            DockingError: If the binary cannot be resolved or the receptor file
                is missing, with the install hint attached in the first case.
        """
        resolved = shutil.which(self.binary) or (
            self.binary if os.path.isfile(self.binary) else None)
        if resolved is None:
            raise DockingError(
                f"Docking binary {self.binary!r} was not found on PATH and is "
                f"not an existing file.\n{DOCKING_INSTALL_HINT}"
            )
        if self.receptor and not os.path.isfile(self.receptor):
            raise DockingError(
                f"Receptor file {self.receptor!r} does not exist. Prepare the "
                "receptor (protonated, with a search box or reference ligand) "
                "before docking."
            )

    def score(self, smiles: str, ensemble: ConformerEnsemble) -> float:
        """
        Docks one molecule by running the configured binary.

        Args:
            smiles (str): The molecule's SMILES, used only for messages.
            ensemble (ConformerEnsemble): Its conformers. An empty ensemble is
                an error here, not a zero: a docking program needs 3D input and
                this backend will not invent any.

        Returns:
            float: The parsed score, in :attr:`score_units`.

        Raises:
            DockingError: If the ensemble is empty, the binary is missing, the
                run fails or times out, or the output cannot be parsed.
        """
        if not ensemble:
            raise DockingError(
                f"No conformer could be generated for {smiles!r}, so there is "
                "nothing to dock. This is an ordinary outcome for a strained "
                "structure; treat the molecule as unscorable rather than as "
                "scoring zero."
            )
        self.check_ready()

        temp_dir = None
        if self.workdir:
            os.makedirs(self.workdir, exist_ok=True)
            directory = self.workdir
        else:
            temp_dir = tempfile.mkdtemp(prefix="pepflex_dock_")
            directory = temp_dir
        try:
            ligand_path = os.path.join(directory, "ligand.sdf")
            out_path = os.path.join(directory, "poses.sdf")
            log_path = os.path.join(directory, "dock.log")
            self.ligand_writer(ensemble.mol, ensemble.conf_ids, ligand_path)
            command = self.build_command(ligand_path, out_path, log_path)
            try:
                completed = subprocess.run(
                    command, capture_output=True, text=True,
                    timeout=self.timeout, cwd=directory, check=False)
            except subprocess.TimeoutExpired:
                raise DockingError(
                    f"Docking {smiles!r} timed out after {self.timeout:g} s. "
                    "Lower exhaustiveness or raise the timeout."
                )
            except OSError as exc:
                raise DockingError(f"Could not run {self.binary!r}: {exc}")
            if completed.returncode != 0:
                raise DockingError(
                    f"{self.binary!r} exited with code "
                    f"{completed.returncode} on {smiles!r}. stderr:\n"
                    f"{(completed.stderr or '')[:400]}"
                )
            return float(self.parser(completed.stdout or ""))
        finally:
            if temp_dir is not None and not self.keep_poses:
                shutil.rmtree(temp_dir, ignore_errors=True)
