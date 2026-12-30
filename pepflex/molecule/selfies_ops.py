# -*- coding: utf-8 -*-

"""
STONED operators: mutation and interpolation over the SELFIES string.

SELFIES is a molecular string representation whose grammar is *semantically
robust*: every syntactically well-formed SELFIES string decodes to a valid
molecule. The consequence for a genetic algorithm is the whole point of this
module -- **a random change to a SELFIES string still decodes to a valid
molecule, so mutation is free and no validity check is needed**. Where
``graph_ops`` expects a 30-60% sanitization failure rate, these operators have
none.

That is also their limitation, and it is worth stating plainly:

    **SELFIES mutations guarantee validity, not chemical reasonableness.**

A single token change can turn a benzamide into something with a strained
bridgehead, a peroxide chain or a cumulated diene -- parseable, sanitizable,
and not a molecule any chemist would order. The recommended companion is
therefore :mod:`pepflex.molecule.filters`: run
:func:`~pepflex.molecule.filters.default_filter_pipeline` (SA score and
structural alerts in particular) over everything these operators produce. The
STONED paper itself relies on an external filtering/selection stage for the
same reason.

The interpolation operator is the more valuable of the two. Walking token by
token from one molecule's SELFIES to another's traces a chemical path between
them, and every point on that path is a valid molecule sharing features of both
parents -- which is exactly what a crossover is supposed to deliver, obtained
without any graph surgery at all.

Dependency: ``selfies`` is an **optional extra** (``pip install
pepflex[selfies]``). It is imported lazily inside the operators, never at module
import, so ``import pepflex.molecule.selfies_ops`` succeeds on an installation
without it and fails only -- with an actionable message -- when an operator is
actually called.

References:
    Nigam, A.; Pollice, R.; Krenn, M.; dos Passos Gomes, G.; Aspuru-Guzik, A.
    Beyond generative models: superfast traversal, optimization, novelty,
    exploration and discovery (STONED) algorithm for molecules using SELFIES.
    *Chem. Sci.* 2021, 12, 7079-7090. DOI: 10.1039/D1SC00231G

    Krenn, M.; Hase, F.; Nigam, A.; Friederich, P.; Aspuru-Guzik, A.
    Self-referencing embedded strings (SELFIES): A 100% robust molecular string
    representation. *Mach. Learn.: Sci. Technol.* 2020, 1, 045024.
    DOI: 10.1088/2632-2153/aba947

    The ``selfies`` reference implementation (https://github.com/aspuru-guzik-group/selfies)
    is distributed under the Apache License 2.0; it is used here as an optional
    dependency and is attributed as that license requires. No SELFIES code is
    vendored into PepFlex.
"""

import logging
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from ..core.operators import OPERATOR_REGISTRY, Crossover, Mutator
from .molecule import Molecule, canonical_smiles

logger = logging.getLogger(__name__)

__all__ = [
    "SELFIES_INSTALL_HINT",
    "require_selfies",
    "selfies_available",
    "smiles_to_selfies_tokens",
    "tokens_to_smiles",
    "selfies_alphabet",
    "selfies_point_mutation",
    "selfies_interpolate",
    "SelfiesPointMutator",
    "SelfiesInterpolationCrossover",
]

#: Message shown when the optional dependency is missing.
SELFIES_INSTALL_HINT = (
    "The 'selfies' package is required for the STONED operators in "
    "pepflex.molecule.selfies_ops but is not installed. Install it with:\n"
    "    pip install pepflex[selfies]\n"
    "or directly:\n"
    "    pip install selfies\n"
    "(selfies is Apache-2.0 licensed; see Krenn et al., Mach. Learn.: Sci. "
    "Technol. 2020, 1, 045024.)"
)

#: Mutation kinds supported by :func:`selfies_point_mutation`.
MUTATION_KINDS: Tuple[str, ...] = ("replace", "insert", "delete")

#: The SELFIES no-op token, used as padding when interpolating between strings
#: of different length. It decodes to nothing at all.
NOP_TOKEN = "[nop]"

_SELFIES: Any = None
_ALPHABET: Optional[Tuple[str, ...]] = None


def require_selfies() -> Any:
    """
    Imports and returns the ``selfies`` module, raising an actionable error.

    The import is performed here rather than at module import time, so that the
    package remains importable without the optional dependency.

    Returns:
        Any: The imported ``selfies`` module.

    Raises:
        ImportError: If ``selfies`` is not installed, with installation
            instructions naming the ``pepflex[selfies]`` extra.
    """
    global _SELFIES
    if _SELFIES is None:
        try:
            import selfies  # type: ignore
        except ImportError as exc:
            raise ImportError(SELFIES_INSTALL_HINT) from exc
        _SELFIES = selfies
    return _SELFIES


def selfies_available() -> bool:
    """
    Reports whether the optional ``selfies`` dependency is installed.

    Intended for ``pytest.mark.skipif`` and for user-facing capability checks;
    it never raises.

    Returns:
        bool: True if ``selfies`` can be imported.
    """
    try:
        require_selfies()
    except ImportError:
        return False
    return True


def selfies_alphabet(extra_tokens: Sequence[str] = ()) -> Tuple[str, ...]:
    """
    Returns the semantically robust SELFIES alphabet used for mutations.

    Drawing replacement tokens from ``get_semantic_robust_alphabet`` is what
    keeps the validity guarantee: these are the tokens whose decoding is
    constrained to respect standard valences.

    Args:
        extra_tokens (Sequence[str]): Additional tokens to make drawable, for
            example to bias a run toward particular heteroatoms.

    Returns:
        Tuple[str, ...]: The sorted alphabet, cached between calls.

    Raises:
        ImportError: If ``selfies`` is not installed.
    """
    global _ALPHABET
    selfies = require_selfies()
    if _ALPHABET is None:
        _ALPHABET = tuple(sorted(selfies.get_semantic_robust_alphabet()))
    if extra_tokens:
        return tuple(sorted(set(_ALPHABET) | set(extra_tokens)))
    return _ALPHABET


def smiles_to_selfies_tokens(smiles: str) -> List[str]:
    """
    Encodes a SMILES string into a list of SELFIES tokens.

    Args:
        smiles (str): The SMILES string to encode.

    Returns:
        List[str]: One entry per SELFIES token, for example
            ``['[C]', '[C]', '[=Branch1]', ...]``. Empty if the SMILES cannot be
            encoded, which happens for structures outside the SELFIES grammar's
            supported subset (some exotic charges and isotopes).

    Raises:
        ImportError: If ``selfies`` is not installed.
    """
    selfies = require_selfies()
    if not smiles:
        return []
    try:
        encoded = selfies.encoder(smiles)
    except Exception as exc:
        logger.debug("SELFIES encoding failed for %r: %s", smiles, exc)
        return []
    if not encoded:
        return []
    return list(selfies.split_selfies(encoded))


def tokens_to_smiles(tokens: Sequence[str]) -> str:
    """
    Decodes a list of SELFIES tokens back into a canonical SMILES string.

    Args:
        tokens (Sequence[str]): SELFIES tokens.

    Returns:
        str: The canonical SMILES, or an empty string if the token list decodes
            to nothing (an all-``[nop]`` string, for instance).

    Raises:
        ImportError: If ``selfies`` is not installed.
    """
    selfies = require_selfies()
    if not tokens:
        return ""
    try:
        smiles = selfies.decoder("".join(tokens))
    except Exception as exc:  # pragma: no cover - grammar guarantees this is rare
        logger.debug("SELFIES decoding failed for %r: %s", tokens, exc)
        return ""
    return canonical_smiles(smiles) if smiles else ""


def selfies_point_mutation(smiles: str,
                           rng: np.random.Generator,
                           n_children: int = 1,
                           kinds: Sequence[str] = MUTATION_KINDS,
                           max_attempts_per_child: int = 20,
                           allow_parent: bool = False,
                           extra_tokens: Sequence[str] = (),
                           **params) -> List[str]:
    """
    Mutates one SELFIES token: replacement, insertion or deletion.

    This is the STONED mutation operator. Because the SELFIES grammar is
    semantically robust, the product always decodes to a chemically valid
    molecule, so unlike a graph mutation this never fails for chemical reasons.
    It can still return fewer children than asked when the mutation decodes
    back to the parent or to an empty molecule, which is why the return type is
    a list.

    Args:
        smiles (str): SMILES of the parent molecule.
        rng (numpy.random.Generator): The generator every random choice is
            drawn from, so a run is reproducible from one seed.
        n_children (int): How many distinct children to attempt. Defaults to 1.
        kinds (Sequence[str]): Which mutation kinds to draw from; any subset of
            ``("replace", "insert", "delete")``.
        max_attempts_per_child (int): How many token draws to make per child
            before giving up on finding a new structure. Defaults to 20.
        allow_parent (bool): If False (the default) a child identical to the
            parent is discarded, since re-evaluating the parent wastes oracle
            budget.
        extra_tokens (Sequence[str]): Extra SELFIES tokens added to the
            drawable alphabet.
        **params: Ignored, accepted so a configuration dictionary shared with
            other operators can be forwarded verbatim.

    Returns:
        List[str]: Canonical SMILES of the children, possibly empty. Children
            are distinct from each other and, unless ``allow_parent``, from the
            parent.

    Raises:
        ImportError: If ``selfies`` is not installed.
        ValueError: If ``kinds`` contains an unknown mutation kind or is empty,
            or if ``n_children`` is negative.
    """
    require_selfies()
    if n_children < 0:
        raise ValueError(f"n_children must be >= 0, got {n_children}.")
    kinds = tuple(kinds)
    if not kinds:
        raise ValueError("At least one mutation kind must be given.")
    unknown = set(kinds) - set(MUTATION_KINDS)
    if unknown:
        raise ValueError(
            f"Unknown SELFIES mutation kind(s) {sorted(unknown)}; "
            f"supported: {list(MUTATION_KINDS)}."
        )

    parent_tokens = smiles_to_selfies_tokens(smiles)
    if not parent_tokens:
        logger.debug("SELFIES point mutation: parent %r is not encodable.", smiles)
        return []

    parent_canonical = canonical_smiles(smiles)
    alphabet = selfies_alphabet(extra_tokens)
    children: List[str] = []
    seen = set() if allow_parent else {parent_canonical}

    for _ in range(n_children):
        for _attempt in range(max_attempts_per_child):
            tokens = list(parent_tokens)
            kind = str(rng.choice(kinds))
            if kind == "delete" and len(tokens) <= 1:
                kind = "replace"
            if kind == "replace":
                index = int(rng.integers(0, len(tokens)))
                tokens[index] = str(rng.choice(alphabet))
            elif kind == "insert":
                index = int(rng.integers(0, len(tokens) + 1))
                tokens.insert(index, str(rng.choice(alphabet)))
            else:  # delete
                index = int(rng.integers(0, len(tokens)))
                del tokens[index]

            child = tokens_to_smiles(tokens)
            if not child or child in seen:
                continue
            seen.add(child)
            children.append(child)
            break

    logger.debug("SELFIES point mutation on %r produced %d/%d children.",
                 smiles, len(children), n_children)
    return children


def selfies_interpolate(smiles_a: str,
                        smiles_b: str,
                        rng: np.random.Generator,
                        n_children: Optional[int] = None,
                        include_endpoints: bool = False,
                        **params) -> List[str]:
    """
    Walks a chemical path from one molecule to another through SELFIES space.

    The STONED construction: encode both parents, pad the shorter token list
    with ``[nop]`` so they align, then rewrite the positions where they differ
    one at a time, in a random order, decoding after each step. Every
    intermediate decodes to a valid molecule and progressively exchanges
    features of A for features of B, which makes this an unusually effective
    crossover -- at a fraction of the complexity of graph recombination.

    Args:
        smiles_a (str): SMILES of the first parent, the start of the path.
        smiles_b (str): SMILES of the second parent, the end of the path.
        rng (numpy.random.Generator): Generator for the order in which
            differing positions are rewritten.
        n_children (Optional[int]): How many points of the path to return. If
            None, the whole path is returned. If fewer points exist than asked
            for, the shorter path is returned -- not padded.
        include_endpoints (bool): If True the parents themselves may appear in
            the result. Defaults to False, since re-evaluating a parent wastes
            oracle budget.
        **params: Ignored, accepted for configuration-dictionary compatibility.

    Returns:
        List[str]: Canonical SMILES along the path, ordered from near-A to
            near-B, deduplicated. Empty if either parent cannot be encoded.

    Raises:
        ImportError: If ``selfies`` is not installed.
        ValueError: If ``n_children`` is given and is not positive.
    """
    require_selfies()
    if n_children is not None and n_children <= 0:
        raise ValueError(f"n_children must be positive when given, got {n_children}.")

    tokens_a = smiles_to_selfies_tokens(smiles_a)
    tokens_b = smiles_to_selfies_tokens(smiles_b)
    if not tokens_a or not tokens_b:
        logger.debug("SELFIES interpolation: a parent is not encodable (%r, %r).",
                     smiles_a, smiles_b)
        return []

    length = max(len(tokens_a), len(tokens_b))
    tokens_a = tokens_a + [NOP_TOKEN] * (length - len(tokens_a))
    tokens_b = tokens_b + [NOP_TOKEN] * (length - len(tokens_b))

    differing = [i for i in range(length) if tokens_a[i] != tokens_b[i]]
    if not differing:
        return []
    rng.shuffle(differing)

    endpoints = set()
    if not include_endpoints:
        endpoints = {canonical_smiles(smiles_a), canonical_smiles(smiles_b)}

    path: List[str] = []
    seen = set(endpoints)
    current = list(tokens_a)
    for index in differing:
        current[index] = tokens_b[index]
        child = tokens_to_smiles(current)
        if not child or child in seen:
            continue
        seen.add(child)
        path.append(child)
        if n_children is not None and len(path) >= n_children:
            break

    logger.debug("SELFIES interpolation between %r and %r produced %d points.",
                 smiles_a, smiles_b, len(path))
    return path


# --------------------------------------------------------------------------
# Framework operator wrappers
# --------------------------------------------------------------------------

def _child_molecule(smiles: str, parent: Molecule, operator_name: str,
                    params: dict, extra_parents: Sequence[Molecule] = ()
                    ) -> Molecule:
    """
    Wraps a child SMILES in a ``Molecule`` carrying its lineage.

    Args:
        smiles (str): The child's canonical SMILES.
        parent (Molecule): The first parent, whose identifier is recorded.
        operator_name (str): The operator name written into the history.
        params (dict): The operator parameters, recorded for traceability.
        extra_parents (Sequence[Molecule]): Further parents, for a crossover.

    Returns:
        Molecule: The child, with a history entry already appended.
    """
    parent_ids = [parent.individual_id] + [p.individual_id for p in extra_parents]
    child = Molecule(
        smiles,
        canonicalize=False,
        source_generation_params={"operator": operator_name,
                                  "parents": parent_ids,
                                  "params": dict(params)},
    )
    child.add_history_entry(
        "mutation" if not extra_parents else "crossover",
        {"operator": operator_name,
         "parents": parent_ids,
         "parent_smiles": [parent.smiles] + [p.smiles for p in extra_parents]},
    )
    return child


class SelfiesPointMutator(Mutator):
    """
    ``Mutator`` wrapper around :func:`selfies_point_mutation`.

    Registered as ``"selfies_point_mutation"`` in
    :data:`~pepflex.core.operators.OPERATOR_REGISTRY`.
    """

    name = "selfies_point_mutation"
    #: Lets the inherited apply_mutations() adapter rebuild a parent molecule.
    individual_cls = Molecule

    def __call__(self, individual: Molecule, rng: np.random.Generator,
                 **params) -> List[Molecule]:
        """
        Applies one SELFIES point mutation to a molecule.

        Args:
            individual (Molecule): The parent, treated as read-only.
            rng (numpy.random.Generator): The generator for every random draw.
            **params: Forwarded to :func:`selfies_point_mutation`.

        Returns:
            List[Molecule]: The children, possibly empty.

        Raises:
            ImportError: If ``selfies`` is not installed.
        """
        smiles_list = selfies_point_mutation(individual.get_state(), rng, **params)
        return [_child_molecule(s, individual, self.name, params) for s in smiles_list]


class SelfiesInterpolationCrossover(Crossover):
    """
    ``Crossover`` wrapper around :func:`selfies_interpolate`.

    Registered as ``"selfies_interpolate"`` in
    :data:`~pepflex.core.operators.OPERATOR_REGISTRY`.
    """

    name = "selfies_interpolate"

    def __call__(self, parent_a: Molecule, parent_b: Molecule,
                 rng: np.random.Generator, **params) -> List[Molecule]:
        """
        Returns points along the SELFIES path between two molecules.

        Args:
            parent_a (Molecule): The first parent, read-only.
            parent_b (Molecule): The second parent, read-only.
            rng (numpy.random.Generator): The generator for every random draw.
            **params: Forwarded to :func:`selfies_interpolate`.

        Returns:
            List[Molecule]: The children, possibly empty.

        Raises:
            ImportError: If ``selfies`` is not installed.
        """
        smiles_list = selfies_interpolate(parent_a.get_state(), parent_b.get_state(),
                                          rng, **params)
        return [_child_molecule(s, parent_a, self.name, params, (parent_b,))
                for s in smiles_list]


def _register(operator) -> None:
    """
    Registers an operator instance, tolerating a repeated module import.

    A repeated import re-registers an equivalent operator and is a no-op; a
    genuine clash with a *different* operator under the same key raises, so a
    duplicate registry key cannot be resolved silently.

    Args:
        operator (Operator): The operator instance to register under its name.

    Raises:
        KeyError: If the name is already taken by a different operator.
    """
    OPERATOR_REGISTRY.register_idempotent(operator.name, operator)


_register(SelfiesPointMutator())
_register(SelfiesInterpolationCrossover())
