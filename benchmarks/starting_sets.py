# -*- coding: utf-8 -*-

"""
Where a benchmark run's initial population comes from, and why it matters.

**This is the largest single caveat on every number this package produces, so
it is documented before the code rather than after it.**

The published Graph-GA goal-directed results draw their initial population from
a sample of **ChEMBL** -- the same ~1.6 M-molecule set GuacaMol distributes as
its training file. That starting pool is not a detail. On a rediscovery or
similarity task the GA's job is to walk from wherever it starts to a specific
target, so the expected distance from the starting pool to the target is a
first-order determinant of the score. A method seeded with 1,000 ChEMBL
molecules begins, on average, measurably closer to a marketed drug than a method
seeded with anything else, because the target *is* a marketed drug and ChEMBL is
a medicinal-chemistry database.

This workspace cannot download ChEMBL -- the network reaches package registries
only -- so the published starting pool is unavailable. The alternatives were:

1. Hand-write a few dozen drug SMILES. Rejected: a 40-molecule pool is too
   small to seed a population-based search honestly, and curating it by hand
   invites the exact failure this benchmark exists to catch -- choosing starting
   structures that flatter the operators.
2. Use something already installed. **Chosen.** RDKit ships
   ``rdkit/Data/NCI/first_5K.smi``, the first 5,000 entries of the NCI Open
   Database, under RDKit's own BSD-3 licence. After parsing, discarding
   multi-fragment entries (salts and mixtures) and applying the module's heavy-
   atom window, it yields **4,422 distinct canonical structures** -- a real
   screening library, on disk, with no download and no licence question.

What the substitution costs, stated plainly:

* The NCI Open set is **not** ChEMBL and is not drug-like in the same way. It is
  an older, broader screening collection, noticeably richer in nitroaromatics,
  quinones, polyhalogenated aromatics and other motifs a medicinal-chemistry
  database under-represents. Its median usable entry here has 15 heavy atoms,
  smaller than a typical ChEMBL drug.
* On the **rediscovery** and **similarity** tasks this is a real handicap of
  unknown size, in the unfavourable direction: the starting pool is further from
  the marketed-drug targets than ChEMBL would be.
* On the **isomer** tasks it is close to neutral -- the target is a molecular
  formula, not a structure.
* On the **MPO** tasks it is somewhere in between, since those combine a
  similarity term with property terms.

Therefore **a score from this package is not directly comparable to the
published Graph-GA column**, and the gap is not attributable to the operators
alone. Any such comparison must carry this caveat; the result record written by
the harness carries the starting-set name and digest so it cannot be lost.

The honest way to remove this caveat is for a user with network access to pass
``starting_smiles`` read from GuacaMol's own ChEMBL training file, which
:func:`load_starting_set` supports through the ``"file"`` source.

References:
    National Cancer Institute Open Database, as redistributed in RDKit's
    ``Data/NCI`` directory (RDKit, BSD-3).

    Brown, N. et al. GuacaMol: Benchmarking Models for De Novo Molecular
    Design. *J. Chem. Inf. Model.* 2019, 59, 1096 -- the ChEMBL training set the
    published runs are seeded from.
"""

import hashlib
import logging
import os
from typing import List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

__all__ = [
    "STARTING_SET_SOURCES",
    "DEFAULT_STARTING_SET",
    "FALLBACK_DRUG_SMILES",
    "load_starting_set",
    "starting_set_digest",
]

#: The sources :func:`load_starting_set` understands.
STARTING_SET_SOURCES: Tuple[str, ...] = ("nci_5k", "fallback_drugs", "file")

#: What a benchmark uses when nothing else is said.
DEFAULT_STARTING_SET = "nci_5k"

#: A last-resort pool of 24 marketed drugs, used only when RDKit's NCI data file
#: is absent from the installation.
#:
#: It is deliberately **too small to benchmark with**: a run seeded from it is
#: reported with its starting-set name, and a reader who sees
#: ``fallback_drugs`` should read the result as a smoke test and nothing more.
#: Hand-curating a starting pool is exactly the lever that could be used to
#: flatter an operator set, so this one stays small, obvious and named.
FALLBACK_DRUG_SMILES: Tuple[str, ...] = (
    "CC(=O)Oc1ccccc1C(=O)O",                      # aspirin
    "CC(=O)Nc1ccc(O)cc1",                         # paracetamol
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",                 # ibuprofen
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",               # caffeine
    "CC(C)NCC(O)COc1cccc2ccccc12",                # propranolol
    "CN1CCC[C@H]1c1cccnc1",                       # nicotine
    "Cn1cnc2c1c(=O)[nH]c(=O)n2C",                 # theophylline
    "OC(=O)c1ccccc1O",                            # salicylic acid
    "Cc1ccccc1NC(=O)c1ccccc1",                    # a simple anilide
    "c1ccc(-c2ccccc2)cc1",                        # biphenyl
    "c1ccc2ccccc2c1",                             # naphthalene
    "C1CCNCC1",                                   # piperidine
    "c1ccncc1",                                   # pyridine
    "O=C(N)c1ccncc1",                             # isonicotinamide
    "CCOC(=O)c1ccccc1N",                          # benzocaine
    "NS(=O)(=O)c1ccccc1",                         # benzenesulfonamide
    "O=C1CCCN1c1ccccc1",                          # a phenylpyrrolidinone
    "COc1ccc(CCN)cc1",                            # a methoxyphenethylamine
    "Clc1ccc(C(c2ccccc2)N2CCNCC2)cc1",            # a benzhydrylpiperazine
    "CC(=O)Nc1ccc(S(N)(=O)=O)cc1",                # a sulfanilamide
    "O=C(O)c1ccc(N)cc1",                          # 4-aminobenzoic acid
    "CN(C)CCCN1c2ccccc2Sc2ccccc21",               # promazine
    "CC1=C(C(=O)Nc2ccccc2)SC(=N1)N",              # an aminothiazole amide
    "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O",  # glucose
)


def _nci_path() -> Optional[str]:
    """
    Locates RDKit's bundled NCI SMILES file.

    Returns:
        Optional[str]: Absolute path to ``first_5K.smi``, or None when RDKit is
            absent or was installed without its data directory.
    """
    try:
        from rdkit import RDConfig
    except ImportError:  # pragma: no cover - RDKit is a hard dependency
        return None
    candidate = os.path.join(RDConfig.RDDataDir, "NCI", "first_5K.smi")
    return candidate if os.path.exists(candidate) else None


def _read_smiles_column(path: str) -> List[str]:
    """
    Reads the first whitespace-separated field of every non-blank line.

    Handles both RDKit's NCI file (``SMILES<tab>index``) and a bare one-per-line
    SMILES file, which is also GuacaMol's ChEMBL training-file format.

    Args:
        path (str): The file to read.

    Returns:
        List[str]: The raw SMILES strings, unparsed and unfiltered.
    """
    raw: List[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            raw.append(line.split()[0])
    return raw


def _clean(raw: Sequence[str], min_heavy_atoms: int, max_heavy_atoms: int,
           limit: Optional[int]) -> List[str]:
    """
    Parses, canonicalises and filters a raw SMILES list.

    Applied in this order and for these reasons: parse (an unparseable entry
    cannot seed anything), reject multi-fragment entries (a salt or mixture is
    not one individual and PepFlex's own validity filter would drop it in round
    one anyway), apply the heavy-atom window (so the starting pool obeys the
    same bounds as the run's filter pipeline), then deduplicate on the canonical
    string.

    Deduplication is last so that the kept representative of a duplicate pair is
    the earlier one in file order, which keeps the result independent of how
    many entries were filtered out.

    Args:
        raw (Sequence[str]): Unparsed SMILES.
        min_heavy_atoms (int): Lower bound, inclusive.
        max_heavy_atoms (int): Upper bound, inclusive.
        limit (Optional[int]): Keep at most this many, in file order. None keeps
            everything.

    Returns:
        List[str]: Distinct canonical SMILES, in file order.
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    try:
        seen = set()
        kept: List[str] = []
        for entry in raw:
            mol = Chem.MolFromSmiles(entry)
            if mol is None:
                continue
            canonical = Chem.MolToSmiles(mol)
            if "." in canonical:
                continue
            if not min_heavy_atoms <= mol.GetNumHeavyAtoms() <= max_heavy_atoms:
                continue
            if canonical in seen:
                continue
            seen.add(canonical)
            kept.append(canonical)
            if limit is not None and len(kept) >= limit:
                break
        return kept
    finally:
        RDLogger.EnableLog("rdApp.*")


def load_starting_set(source: str = DEFAULT_STARTING_SET,
                      min_heavy_atoms: int = 8,
                      max_heavy_atoms: int = 40,
                      limit: Optional[int] = None,
                      path: Optional[str] = None) -> List[str]:
    """
    Loads and cleans a starting pool of canonical SMILES.

    Args:
        source (str): One of :data:`STARTING_SET_SOURCES`. ``"nci_5k"`` reads
            RDKit's bundled NCI file and falls back to
            :data:`FALLBACK_DRUG_SMILES` with a warning if it is missing;
            ``"fallback_drugs"`` asks for that small pool explicitly; ``"file"``
            reads ``path``, which is how a user supplies GuacaMol's ChEMBL
            training file.
        min_heavy_atoms (int): Lower heavy-atom bound. Defaults to 8, matching
            :data:`pepflex.molecule.filters.DEFAULT_MIN_HEAVY_ATOMS`.
        max_heavy_atoms (int): Upper bound. Defaults to 40, matching
            :data:`pepflex.molecule.filters.DEFAULT_MAX_HEAVY_ATOMS`.
        limit (Optional[int]): Keep at most this many entries, in file order.
        path (Optional[str]): Required when ``source == "file"``.

    Returns:
        List[str]: Distinct canonical SMILES, never empty.

    Raises:
        ValueError: If ``source`` is unknown, if ``source == "file"`` without a
            ``path``, or if the cleaned pool came out empty.
        FileNotFoundError: If ``path`` does not exist.
    """
    if source not in STARTING_SET_SOURCES:
        raise ValueError(
            f"unknown starting set source {source!r}; expected one of "
            f"{list(STARTING_SET_SOURCES)}.")

    if source == "file":
        if not path:
            raise ValueError("source='file' requires path=.")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        raw: Sequence[str] = _read_smiles_column(path)
    elif source == "fallback_drugs":
        raw = FALLBACK_DRUG_SMILES
    else:
        nci = _nci_path()
        if nci is None:
            logger.warning(
                "benchmarks: RDKit's NCI data file is not installed, so the "
                "starting pool falls back to the %d hand-written drugs in "
                "FALLBACK_DRUG_SMILES. A run seeded from it is a smoke test, "
                "not a benchmark.", len(FALLBACK_DRUG_SMILES))
            raw = FALLBACK_DRUG_SMILES
        else:
            raw = _read_smiles_column(nci)

    cleaned = _clean(raw, min_heavy_atoms, max_heavy_atoms, limit)
    if not cleaned:
        raise ValueError(
            f"starting set {source!r} cleaned down to zero molecules with "
            f"heavy-atom bounds [{min_heavy_atoms}, {max_heavy_atoms}].")
    logger.info("benchmarks: starting set %r -> %d distinct structures.",
                source, len(cleaned))
    return cleaned


def starting_set_digest(smiles: Sequence[str]) -> str:
    """
    Returns a reproducible digest of a starting pool.

    Written into the result record so that two runs claiming the same starting
    set can be shown to have actually used the same molecules. ``hashlib``, not
    Python's ``hash``, for the reason the evaluator learned the hard way:
    ``hash`` is salted per process.

    Args:
        smiles (Sequence[str]): The pool, in order.

    Returns:
        str: The first 16 hex characters of the SHA-256 of the newline-joined
            pool.
    """
    joined = "\n".join(smiles).encode("utf-8")
    return hashlib.sha256(joined).hexdigest()[:16]
