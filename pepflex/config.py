# -*- coding: utf-8 -*-

"""
The declarative configuration layer.

A PepFlex run is thirty-odd lines of imperative wiring: build a mutator, add
five pipeline steps with their keyword arguments, assemble an ``Evaluator``,
set a generation function, loop. That is a fine library API and a poor
*experimental record*: every study becomes a bespoke script, and a reviewer
cannot diff two scripts the way they can diff two configuration files.

This module turns that wiring into data. A :class:`RunConfig` is the complete
description of a run -- starting population, round pipeline, evaluation
pipeline and ranker, replenishment, truncation, seed, stopping condition --
loaded from YAML (or JSON, which is a subset of YAML) and built into the very
same objects the imperative examples construct by hand.

What a configuration may express
--------------------------------

Everything the round processor is *configured* with, and nothing that is
*code*:

* **operators** by their :data:`~pepflex.core.operators.OPERATOR_REGISTRY` key,
  which is what :meth:`~pepflex.core.operators.OperatorRegistry.resolve` was
  built for;
* **filters** as the parameters of
  :func:`~pepflex.molecule.filters.default_filter_steps`, or as an explicit
  ordered list of its individual steps;
* **scoring** by the name of a function in :data:`SCORER_REGISTRY`;
* **ranking** as a scalar top-N rank or as a Pareto front over named
  descriptors, including its ``nan_policy`` -- the key that decides what
  happens to a row whose objective could not be computed or measured;
* **truncation**, including the ``diversity_quota`` that caps how many
  survivors may share one scaffold. Its ``diversity_key`` is a *callable*, so
  it is named rather than imported: the vocabulary is the closed set
  :data:`DIVERSITY_KEYS`, and an import path is rejected there exactly as it is
  everywhere else here;
* numbers, probabilities, sizes, the seed and the stopping condition.

What it may **not** express is an arbitrary callable. A scoring function is
Python -- a docking wrapper, a trained model -- and a configuration file cannot
contain Python. The model chosen here is therefore **config plus, at most, one
module named on the command line**:

.. code-block:: console

   pepflex run study.yaml --plugin my_oracle.py

That module calls :func:`register_scorer` at import time, and the configuration
then names the scorer like any built-in one.

Why not a dotted import path in the file
----------------------------------------

The obvious alternative -- ``function: my_package.oracles:dock`` resolved with
``importlib`` -- was rejected deliberately. A configuration file is meant to be
*shared*: attached to a paper, pasted into an issue, committed next to the
results. If loading one could import an arbitrary module, then reading
somebody's configuration would execute their code, and the file would silently
become a trust boundary. Arbitrary-code execution is also not a theoretical
concern for YAML: :func:`load_config` uses ``yaml.safe_load`` precisely so that
``!!python/object`` tags cannot instantiate anything.

So a dotted path is not merely unsupported, it is **rejected with an explicit
message** (see :func:`_reject_dotted_name`): the import a run performs is named
on the command line, by the person running it, never inside the data. The cost
is one extra command-line flag; the gain is that ``pepflex validate`` on a
stranger's configuration is safe by construction.

Provenance
----------

:meth:`RunConfig.to_dict` always emits a ``provenance`` block -- PepFlex
version, RDKit version, Python version, the resolved seed and a timestamp.
A configuration without them cannot reproduce anything, so the serializer
refuses to omit them. Provenance is informational on load: a configuration
recorded under another RDKit version loads with a warning, not an error,
because that is a fact to report rather than a reason to stop.

Round-tripping
--------------

``RunConfig.from_dict(cfg.to_dict()) == cfg`` for every configuration this
module accepts: :meth:`to_dict` writes the *normalized* form, with every
default made explicit, which is also what ``pepflex run`` saves next to its
results as the run's record.
"""

import copy
import difflib
import importlib
import importlib.util
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .core.diversity import BACKFILL_MODES as _BACKFILL_MODES
from .core.diversity import state_key as _core_state_key
from .core.evaluator import Evaluator
from .core.operators import OPERATOR_REGISTRY, Crossover, Mutator
from .core.pareto import NAN_POLICIES
from .core.pool import PoolManager
from .core.round import RoundProcessor
from .molecule import diversity_keys as _diversity_keys
from .molecule import filters as _filters
from .molecule import objectives as _objectives
from .molecule.molecule import Molecule

logger = logging.getLogger(__name__)

__all__ = [
    "SCHEMA_VERSION",
    "DIVERSITY_KEYS",
    "DIVERSITY_BACKFILL_MODES",
    "ConfigError",
    "SCORER_REGISTRY",
    "register_scorer",
    "scorer_names",
    "load_plugin",
    "RunConfig",
    "RunPlan",
    "RoundResult",
    "load_config",
    "loads_config",
    "dump_config",
    "validate_config",
    "build_run",
    "execute_run",
    "operator_catalogue",
]

#: The configuration schema version this module reads and writes. A
#: configuration declaring a higher version is rejected rather than guessed at.
SCHEMA_VERSION = 1

#: Step types the round pipeline accepts, in the order a sane run uses them.
STEP_TYPES: Tuple[str, ...] = (
    "mutation", "crossover", "evaluation", "replenishment", "truncation",
)

#: Individual families a configuration may evolve. Only molecules are
#: expressible today: a peptide run additionally needs a residue generator and
#: a sequence-level mutation rule table, neither of which has a declarative
#: form yet. Naming ``peptide`` fails with that explanation rather than with a
#: ``KeyError``.
INDIVIDUAL_KINDS: Tuple[str, ...] = ("molecule",)

#: The filter steps namable individually in ``evaluation.filters.steps``,
#: mapped to the factory in :mod:`pepflex.molecule.filters` that builds them.
FILTER_STEPS: Dict[str, Callable[..., Callable]] = {
    "validity": _filters.validity_step,
    "heavy_atoms": _filters.heavy_atom_step,
    "properties": _filters.property_step,
    "sa_score": _filters.sa_score_step,
    "structural_alerts": _filters.structural_alert_step,
    "uniqueness": _filters.uniqueness_step,
}

#: Named physicochemical profiles usable as ``filters.profile``.
FILTER_PROFILES: Dict[str, "_filters.PropertyProfile"] = {
    "default": _filters.DEFAULT_PROFILE,
    "fragment": _filters.FRAGMENT_PROFILE,
    "lead_like": _filters.LEAD_LIKE_PROFILE,
}

#: Ranker kinds. ``top_n`` is a scalar sort on one column; ``pareto`` is the
#: non-dominated-front ranker over named descriptors.
RANKER_KINDS: Tuple[str, ...] = ("top_n", "pareto")

#: Diversity keys a truncation step may name, as ``diversity_key``.
#:
#: ``diversity_quota`` needs a callable ``individual -> hashable``, and a
#: configuration file may not contain a callable -- the same trust boundary
#: that makes a dotted import path a ``ConfigError`` everywhere else in this
#: module (see :func:`_reject_dotted_name`). The vocabulary is therefore a
#: closed set of **names**, and it is
#: :data:`pepflex.molecule.diversity_keys.MOLECULE_DIVERSITY_KEYS` plus
#: ``"state"``, the chemistry-free default from
#: :func:`pepflex.core.diversity.state_key`, which is what ``core`` falls back
#: to and what a non-molecular individual gets.
DIVERSITY_KEYS: Dict[str, Callable[[Any], Any]] = dict(
    _diversity_keys.MOLECULE_DIVERSITY_KEYS, state=_core_state_key)

#: ``diversity_backfill`` values, from :data:`pepflex.core.diversity.BACKFILL_MODES`.
DIVERSITY_BACKFILL_MODES: Tuple[str, ...] = tuple(_BACKFILL_MODES)


class ConfigError(ValueError):
    """
    Raised when a configuration is malformed, with an actionable message.

    Every message names the offending key by its full dotted path within the
    document and, where the key is drawn from a closed set, lists the valid
    options. It derives from ``ValueError`` so that callers who merely want to
    know "is this file usable" need not import this module.
    """


# --------------------------------------------------------------------------
# Scoring registry: the only place a configuration may name a Python callable
# --------------------------------------------------------------------------

#: Scoring functions a configuration may name, keyed by the string written in
#: ``evaluation.scoring[].function``. Each is ``(smiles: str) -> Optional[float]``;
#: a None or an exception becomes the configured ``on_error`` value, because an
#: unscorable molecule is an ordinary outcome in a population full of mutants.
SCORER_REGISTRY: Dict[str, Callable[[str], Optional[float]]] = {}


def register_scorer(name: str, function: Callable[[str], Optional[float]],
                    overwrite: bool = False) -> Callable[[str], Optional[float]]:
    """
    Registers a scoring function under a name a configuration may use.

    This is the extension point for the "config plus one module" model: a
    plugin module calls this at import time, the command line names the module,
    and the configuration names the scorer.

    Args:
        name (str): The key to register under. Must be a plain identifier-ish
            string: a dotted or colon-separated name is refused, because it
            would look like the import path this layer deliberately does not
            support.
        function (Callable[[str], Optional[float]]): A callable taking one
            SMILES string and returning a float, or None when the molecule
            cannot be scored.
        overwrite (bool): Whether an existing entry may be replaced. Defaults
            to False.

    Returns:
        Callable[[str], Optional[float]]: ``function``, so this can be used as
            a decorator factory.

    Raises:
        TypeError: If ``function`` is not callable.
        ValueError: If ``name`` looks like an import path, or is already taken
            and ``overwrite`` is False.
    """
    if not callable(function):
        raise TypeError(f"Scorer '{name}' must be callable.")
    if "." in name or ":" in name or "/" in name:
        raise ValueError(
            f"Scorer name '{name}' looks like an import path. Scorer names are "
            "plain keys; the module providing them is named on the command "
            "line with --plugin, never inside a configuration file."
        )
    if name in SCORER_REGISTRY and not overwrite:
        raise ValueError(
            f"Scorer '{name}' is already registered. Pass overwrite=True to "
            "replace it."
        )
    SCORER_REGISTRY[name] = function
    logger.debug("Registered scorer '%s'.", name)
    return function


def scorer_names() -> List[str]:
    """
    Lists the registered scoring function names.

    Returns:
        List[str]: The sorted names, including any added by a plugin.
    """
    return sorted(SCORER_REGISTRY)


def _descriptor_scorer(descriptor: str) -> Callable[[str], Optional[float]]:
    """
    Builds a scorer reading one molecular descriptor.

    Args:
        descriptor (str): A name from
            :data:`pepflex.molecule.objectives.DESCRIPTOR_NAMES`.

    Returns:
        Callable[[str], Optional[float]]: The scorer.
    """
    def score(smiles: str) -> Optional[float]:
        values = _objectives.compute_objective_values(smiles, (descriptor,))
        value = values.get(descriptor)
        # compute_objective_values returns nan for an uncomputable descriptor,
        # so that its table stays rectangular. A scorer's "I could not score
        # this" is None, which is what becomes the configured on_error value; a
        # nan leaking into the score column would poison every comparison.
        if value is None or (isinstance(value, float) and value != value):
            return None
        return float(value)

    score.__name__ = f"score_{descriptor}"
    score.__doc__ = f"Scores a SMILES string by its '{descriptor}' descriptor."
    return score


for _descriptor in _objectives.DESCRIPTOR_NAMES:
    register_scorer(_descriptor, _descriptor_scorer(_descriptor))
del _descriptor


def _constant_scorer(smiles: str) -> Optional[float]:
    """
    Scores every molecule 1.0, for smoke tests and dry runs.

    Args:
        smiles (str): Ignored.

    Returns:
        Optional[float]: Always 1.0.
    """
    return 1.0


register_scorer("constant", _constant_scorer)


def load_plugin(target: str) -> Any:
    """
    Imports a user module so that it can register scorers.

    This is the *only* import a run performs on the user's behalf, and it is
    driven by a command-line argument rather than by the configuration file.
    See this module's docstring for why that distinction is the whole security
    model.

    Args:
        target (str): Either an importable module name (``my_pkg.oracles``) or
            a path to a ``.py`` file, which is loaded under a private module
            name.

    Returns:
        Any: The imported module object.

    Raises:
        ConfigError: If the file does not exist or the module cannot be
            imported, with the underlying error attached.
    """
    if target.endswith(".py") or os.sep in target:
        path = os.path.abspath(target)
        if not os.path.isfile(path):
            raise ConfigError(f"Plugin file not found: {target}")
        module_name = "pepflex_plugin_" + os.path.splitext(os.path.basename(path))[0]
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ConfigError(f"Cannot load plugin file: {target}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            raise ConfigError(f"Plugin '{target}' raised on import: {exc}") from exc
        logger.info("Loaded plugin from file '%s'.", path)
        return module
    try:
        module = importlib.import_module(target)
    except Exception as exc:
        raise ConfigError(f"Cannot import plugin module '{target}': {exc}") from exc
    logger.info("Loaded plugin module '%s'.", target)
    return module


# --------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------

def _reject_dotted_name(value: str, where: str, kind: str, options: Sequence[str]) -> None:
    """
    Refuses a name that looks like an import path, explaining the trust model.

    Args:
        value (str): The name written in the configuration.
        where (str): The dotted path of the offending key, for the message.
        kind (str): What is being named, e.g. ``"scoring function"``.
        options (Sequence[str]): The valid names, listed in the message.

    Raises:
        ConfigError: Always, when ``value`` contains ``.``, ``:`` or a path
            separator.
    """
    if not isinstance(value, str):
        return
    if not any(ch in value for ch in (".", ":", "/", "\\")):
        return
    raise ConfigError(
        f"{where}: '{value}' looks like a dotted import path, and a PepFlex "
        f"configuration may not name one. Importing a module named in a shared "
        f"configuration file would make reading somebody's config execute their "
        f"code, so a config names only registered keys. To use your own "
        f"{kind}, put it in a module that calls "
        f"pepflex.config.register_scorer(), and name that module on the "
        f"command line: pepflex run CONFIG --plugin my_module.py. "
        f"Registered {kind}s: {sorted(options)}."
    )


def _suggest(value: Any, options: Sequence[str]) -> str:
    """
    Builds the "did you mean" tail of an error message.

    Args:
        value (Any): The offending value.
        options (Sequence[str]): The valid options.

    Returns:
        str: ``" Did you mean 'x'?"``, or an empty string when nothing is close.
    """
    if not isinstance(value, str):
        return ""
    close = difflib.get_close_matches(value, list(options), n=1, cutoff=0.6)
    return f" Did you mean '{close[0]}'?" if close else ""


def _require_mapping(value: Any, where: str) -> Dict[str, Any]:
    """
    Asserts a value is a mapping.

    Args:
        value (Any): The value read from the document.
        where (str): The dotted path of the key, for the message.

    Returns:
        Dict[str, Any]: ``value``.

    Raises:
        ConfigError: If ``value`` is not a mapping.
    """
    if not isinstance(value, dict):
        raise ConfigError(
            f"{where}: expected a mapping of keys, got "
            f"{type(value).__name__}."
        )
    return value


def _check_keys(mapping: Dict[str, Any], allowed: Sequence[str], where: str) -> None:
    """
    Rejects unknown keys, naming them and listing the valid ones.

    Strictness is deliberate: a silently ignored ``probabilty`` typo means a
    run that does something other than what its record says it did, which is
    precisely the failure this layer exists to prevent.

    Args:
        mapping (Dict[str, Any]): The mapping to check.
        allowed (Sequence[str]): The accepted keys.
        where (str): The dotted path of the mapping, for the message.

    Raises:
        ConfigError: If any key is not in ``allowed``.
    """
    unknown = [key for key in mapping if key not in allowed]
    if unknown:
        key = unknown[0]
        raise ConfigError(
            f"{where}: unknown key '{key}'.{_suggest(key, allowed)} "
            f"Valid keys: {sorted(allowed)}."
        )


def _choice(mapping: Dict[str, Any], key: str, options: Sequence[str],
            where: str, default: Optional[str] = None) -> str:
    """
    Reads a key constrained to a closed set of strings.

    Args:
        mapping (Dict[str, Any]): The mapping to read from.
        key (str): The key to read.
        options (Sequence[str]): The valid values.
        where (str): The dotted path of the mapping, for the message.
        default (Optional[str]): The value used when the key is absent. None
            makes the key required.

    Returns:
        str: The chosen value.

    Raises:
        ConfigError: If the key is missing with no default, or its value is not
            in ``options``.
    """
    if key not in mapping:
        if default is None:
            raise ConfigError(
                f"{where}.{key} is required. Valid values: {sorted(options)}."
            )
        return default
    value = mapping[key]
    if value not in options:
        raise ConfigError(
            f"{where}.{key}: '{value}' is not valid.{_suggest(value, options)} "
            f"Valid values: {sorted(options)}."
        )
    return value


def _number(mapping: Dict[str, Any], key: str, where: str,
            default: Any = None, minimum: Optional[float] = None,
            maximum: Optional[float] = None, integer: bool = False) -> Any:
    """
    Reads a numeric key, bounds-checked.

    Args:
        mapping (Dict[str, Any]): The mapping to read from.
        key (str): The key to read.
        where (str): The dotted path of the mapping, for the message.
        default (Any): Value used when absent. The sentinel ``...`` makes the
            key required.
        minimum (Optional[float]): Inclusive lower bound, if any.
        maximum (Optional[float]): Inclusive upper bound, if any.
        integer (bool): Whether the value must be an integer.

    Returns:
        Any: The value, as ``int`` when ``integer`` is True.

    Raises:
        ConfigError: If the key is required and missing, is not a number of the
            right kind, or falls outside the bounds.
    """
    if key not in mapping or mapping[key] is None:
        if default is ...:
            raise ConfigError(f"{where}.{key} is required.")
        return default
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(
            f"{where}.{key}: expected a number, got {type(value).__name__} "
            f"({value!r})."
        )
    if integer and not float(value).is_integer():
        raise ConfigError(f"{where}.{key}: expected an integer, got {value!r}.")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{where}.{key}: must be >= {minimum}, got {value!r}.")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{where}.{key}: must be <= {maximum}, got {value!r}.")
    return int(value) if integer else value


def _resolve_operator(key: Any, where: str, expect: str):
    """
    Resolves a registry key, listing the real keys when it is wrong.

    This is the call the whole layer was built around:
    :meth:`~pepflex.core.operators.OperatorRegistry.resolve` has always
    accepted a string, and nothing used it until now.

    Args:
        key (Any): The operator key from the configuration.
        where (str): The dotted path of the key, for the message.
        expect (str): Either ``"mutation"`` or ``"crossover"``, the operator
            family required by the step.

    Returns:
        The resolved operator object from
        :data:`~pepflex.core.operators.OPERATOR_REGISTRY`.

    Raises:
        ConfigError: If the key is not a string, is not registered, or names an
            operator of the wrong family.
    """
    names = OPERATOR_REGISTRY.names()
    if not isinstance(key, str):
        raise ConfigError(
            f"{where}: expected an operator name (a string), got "
            f"{type(key).__name__}. Registered operators: {names}."
        )
    _reject_dotted_name(key, where, "operator", names)
    try:
        operator = OPERATOR_REGISTRY.resolve(key)
    except KeyError:
        raise ConfigError(
            f"{where}: unknown operator '{key}'.{_suggest(key, names)} "
            f"Registered operators: {names}."
        ) from None
    if expect == "mutation" and not isinstance(operator, Mutator):
        mutators = [n for n in names if isinstance(OPERATOR_REGISTRY.get(n), Mutator)]
        raise ConfigError(
            f"{where}: operator '{key}' is a crossover, not a mutation "
            f"operator. Mutation operators: {mutators}."
        )
    if expect == "crossover" and not isinstance(operator, Crossover):
        crossovers = [n for n in names if isinstance(OPERATOR_REGISTRY.get(n), Crossover)]
        raise ConfigError(
            f"{where}: operator '{key}' is a mutation operator, not a "
            f"crossover. Crossover operators: {crossovers}."
        )
    return operator


def operator_catalogue() -> Dict[str, List[Dict[str, Any]]]:
    """
    Describes the operator registry grouped by family, for ``list-operators``.

    The registry is a flat ``name -> object`` mapping with no notion of family
    or of optional dependency, so this reconstructs both from the module each
    operator's class comes from and from the extras declared by
    :mod:`pepflex.molecule`.

    Returns:
        Dict[str, List[Dict[str, Any]]]: Family label to a list of entries,
            each with ``name``, ``kind`` (``mutation`` or ``crossover``),
            ``extra`` (the pip extra required, or None) and ``available``
            (whether that extra is importable right now).
    """
    from . import molecule as _molecule

    families: Dict[str, Tuple[Tuple[str, ...], Optional[str], Callable[[], bool]]] = {
        "graph (Graph-GA)": (_molecule.GRAPH_OPERATOR_NAMES, None, lambda: True),
        "scaffold (scaffold hopping)": (
            tuple(_molecule.SCAFFOLD_OPERATOR_NAMES), None, lambda: True),
        "selfies (STONED)": (
            _molecule.SELFIES_OPERATOR_NAMES, "selfies", _molecule.selfies_available),
        "crem (CReM)": (
            _molecule.CREM_OPERATOR_NAMES, "crem", _molecule.crem_available),
        # Needs no extra: the 3D layer is RDKit-only (ETKDG, O3A, shape Tanimoto).
        # It is slow per call, which the operator's own docstring states.
        "shape (3D topology hopping)": (
            tuple(_molecule.SHAPE_OPERATOR_NAMES), None, lambda: True),
        "reaction (synthesis-aware)": (
            tuple(_molecule.REACTION_OPERATOR_NAMES), None, lambda: True),
    }

    catalogue: Dict[str, List[Dict[str, Any]]] = {}
    for label, (keys, extra, available) in families.items():
        entries: List[Dict[str, Any]] = []
        is_available = bool(available()) if extra else True
        for key in sorted(keys):
            if key not in OPERATOR_REGISTRY:
                continue
            operator = OPERATOR_REGISTRY.get(key)
            entries.append({
                "name": key,
                "kind": "crossover" if isinstance(operator, Crossover) else "mutation",
                "extra": extra,
                "available": is_available,
            })
        catalogue[label] = entries

    known = {entry["name"] for entries in catalogue.values() for entry in entries}
    other = [key for key in OPERATOR_REGISTRY.names() if key not in known]
    if other:
        catalogue["other (registered at runtime)"] = [{
            "name": key,
            "kind": ("crossover" if isinstance(OPERATOR_REGISTRY.get(key), Crossover)
                     else "mutation"),
            "extra": None,
            "available": True,
        } for key in sorted(other)]
    return catalogue


# --------------------------------------------------------------------------
# The schema, as dataclasses
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Provenance:
    """
    What a configuration must record to be reproducible.

    Attributes:
        pepflex_version (str): The PepFlex version that wrote or ran it.
        rdkit_version (str): The RDKit version, which decides SMILES
            canonicalization and every descriptor value.
        python_version (str): ``major.minor.micro``.
        created (str): An ISO-8601 UTC timestamp.
    """

    pepflex_version: str = ""
    rdkit_version: str = ""
    python_version: str = ""
    created: str = ""

    @staticmethod
    def current() -> "Provenance":
        """
        Captures the running environment.

        Returns:
            Provenance: The versions of this interpreter, PepFlex and RDKit.
        """
        from . import __version__ as pepflex_version
        try:
            import rdkit
            rdkit_version = getattr(rdkit, "__version__", "unknown")
        except Exception:                                   # pragma: no cover
            rdkit_version = "unavailable"
        return Provenance(
            pepflex_version=pepflex_version,
            rdkit_version=rdkit_version,
            python_version="{}.{}.{}".format(*sys.version_info[:3]),
            created=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        )

    def to_dict(self) -> Dict[str, str]:
        """
        Serializes the provenance block.

        Returns:
            Dict[str, str]: The four recorded fields.
        """
        return {
            "pepflex_version": self.pepflex_version,
            "rdkit_version": self.rdkit_version,
            "python_version": self.python_version,
            "created": self.created,
        }

    @staticmethod
    def from_dict(data: Any, where: str = "provenance") -> "Provenance":
        """
        Reads a provenance block.

        Args:
            data (Any): The mapping read from the document, or None.
            where (str): The dotted path, for error messages.

        Returns:
            Provenance: The parsed block, empty when absent.

        Raises:
            ConfigError: If the block is not a mapping or has unknown keys.
        """
        if data is None:
            return Provenance()
        mapping = _require_mapping(data, where)
        allowed = ("pepflex_version", "rdkit_version", "python_version", "created")
        _check_keys(mapping, allowed, where)
        return Provenance(**{key: str(mapping.get(key, "")) for key in allowed})


@dataclass(frozen=True)
class PopulationConfig:
    """
    The starting population.

    Exactly one source must be given: an inline list of SMILES, or a path to a
    newline-delimited SMILES file resolved relative to the configuration file.

    Attributes:
        smiles (Tuple[str, ...]): Inline starting structures.
        smiles_file (Optional[str]): Path to a ``.smi``-style file, one SMILES
            per line, ``#`` comments and blank lines ignored, an optional name
            after whitespace ignored too.
    """

    smiles: Tuple[str, ...] = ()
    smiles_file: Optional[str] = None

    def resolve_smiles(self, base_dir: Optional[str] = None) -> List[str]:
        """
        Returns the starting SMILES, reading the file when one is configured.

        Args:
            base_dir (Optional[str]): Directory the ``smiles_file`` path is
                resolved against, normally that of the configuration file.

        Returns:
            List[str]: The starting structures, in file or list order.

        Raises:
            ConfigError: If the file is missing or contains no usable line.
        """
        if self.smiles_file is None:
            return list(self.smiles)
        path = self.smiles_file
        if base_dir and not os.path.isabs(path):
            path = os.path.join(base_dir, path)
        if not os.path.isfile(path):
            raise ConfigError(
                f"population.smiles_file: no such file '{self.smiles_file}' "
                f"(resolved to '{path}')."
            )
        entries: List[str] = []
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                entries.append(line.split()[0])
        if not entries:
            raise ConfigError(
                f"population.smiles_file: '{self.smiles_file}' contains no "
                "SMILES (blank lines and '#' comments are ignored)."
            )
        return entries

    def to_dict(self) -> Dict[str, Any]:
        """
        Serializes the population block.

        Returns:
            Dict[str, Any]: Whichever of the two sources is configured.
        """
        if self.smiles_file is not None:
            return {"smiles_file": self.smiles_file}
        return {"smiles": list(self.smiles)}

    @staticmethod
    def from_dict(data: Any, where: str = "population") -> "PopulationConfig":
        """
        Reads a population block.

        Args:
            data (Any): The mapping read from the document.
            where (str): The dotted path, for error messages.

        Returns:
            PopulationConfig: The parsed block.

        Raises:
            ConfigError: If neither or both sources are given, or the inline
                list is empty or holds a non-string.
        """
        mapping = _require_mapping(data, where)
        _check_keys(mapping, ("smiles", "smiles_file"), where)
        has_list = mapping.get("smiles") is not None
        has_file = mapping.get("smiles_file") is not None
        if has_list and has_file:
            raise ConfigError(
                f"{where}: give either 'smiles' or 'smiles_file', not both."
            )
        if not has_list and not has_file:
            raise ConfigError(
                f"{where}: a starting population is required; set 'smiles' to "
                "a list of SMILES or 'smiles_file' to a file of them."
            )
        if has_file:
            if not isinstance(mapping["smiles_file"], str):
                raise ConfigError(
                    f"{where}.smiles_file: expected a path, got "
                    f"{type(mapping['smiles_file']).__name__}."
                )
            return PopulationConfig(smiles_file=mapping["smiles_file"])
        value = mapping["smiles"]
        if not isinstance(value, (list, tuple)) or not value:
            raise ConfigError(
                f"{where}.smiles: expected a non-empty list of SMILES strings, "
                f"got {type(value).__name__}."
            )
        for index, item in enumerate(value):
            if not isinstance(item, str) or not item.strip():
                raise ConfigError(
                    f"{where}.smiles[{index}]: expected a non-empty SMILES "
                    f"string, got {item!r}."
                )
        return PopulationConfig(smiles=tuple(value))


@dataclass(frozen=True)
class StepConfig:
    """
    One step of the round pipeline.

    The accepted parameters depend on ``type``; see :meth:`from_dict`, which is
    where each type's keys are validated.

    Attributes:
        type (str): One of :data:`STEP_TYPES`.
        name (str): The label written into the round log.
        params (Dict[str, Any]): The validated, normalized parameters.
    """

    type: str
    name: str
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Serializes the step.

        Returns:
            Dict[str, Any]: ``type``, ``name`` and the normalized parameters,
                flattened into the same mapping.
        """
        out: Dict[str, Any] = {"type": self.type, "name": self.name}
        out.update(copy.deepcopy(self.params))
        return out

    @staticmethod
    def from_dict(data: Any, where: str) -> "StepConfig":
        """
        Reads and validates one pipeline step.

        Args:
            data (Any): The mapping read from the document.
            where (str): The dotted path, for error messages.

        Returns:
            StepConfig: The parsed, normalized step.

        Raises:
            ConfigError: On an unknown type, an unknown key for that type, a
                missing required parameter or an out-of-range value.
        """
        mapping = _require_mapping(data, where)
        step_type = _choice(mapping, "type", STEP_TYPES, where)
        params: Dict[str, Any] = {}

        if step_type == "mutation":
            allowed = ("type", "name", "operator", "probability", "elitist",
                       "operator_params")
            _check_keys(mapping, allowed, where)
            if "operator" not in mapping:
                raise ConfigError(
                    f"{where}.operator is required for a mutation step. "
                    f"Registered operators: {OPERATOR_REGISTRY.names()}."
                )
            _resolve_operator(mapping["operator"], f"{where}.operator", "mutation")
            params["operator"] = mapping["operator"]
            params["probability"] = _number(mapping, "probability", where,
                                            default=1.0, minimum=0.0, maximum=1.0)
            elitist = mapping.get("elitist", True)
            if not isinstance(elitist, bool):
                raise ConfigError(
                    f"{where}.elitist: expected true or false, got "
                    f"{elitist!r}."
                )
            params["elitist"] = elitist
            operator_params = mapping.get("operator_params") or {}
            params["operator_params"] = dict(
                _require_mapping(operator_params, f"{where}.operator_params"))

        elif step_type == "crossover":
            allowed = ("type", "name", "operator", "num_crossovers",
                       "probability_per_pair", "operator_params")
            _check_keys(mapping, allowed, where)
            if "operator" not in mapping:
                raise ConfigError(
                    f"{where}.operator is required for a crossover step. "
                    f"Registered operators: {OPERATOR_REGISTRY.names()}."
                )
            _resolve_operator(mapping["operator"], f"{where}.operator", "crossover")
            params["operator"] = mapping["operator"]
            params["num_crossovers"] = _number(mapping, "num_crossovers", where,
                                               default=..., minimum=0, integer=True)
            params["probability_per_pair"] = _number(
                mapping, "probability_per_pair", where,
                default=1.0, minimum=0.0, maximum=1.0)
            # Symmetrical with the mutation step. A crossover operator can need
            # a parameter too: ``crem_link`` requires a ``db_name``, and without
            # this its registry key would be unreachable from a configuration.
            crossover_params = mapping.get("operator_params") or {}
            params["operator_params"] = dict(
                _require_mapping(crossover_params, f"{where}.operator_params"))

        elif step_type == "evaluation":
            _check_keys(mapping, ("type", "name"), where)

        elif step_type == "replenishment":
            _check_keys(mapping, ("type", "name", "target_size"), where)
            params["target_size"] = _number(mapping, "target_size", where,
                                            default=..., minimum=0, integer=True)

        elif step_type == "truncation":
            _check_keys(mapping, ("type", "name", "max_size", "elite_size",
                                  "diversity_quota", "diversity_key",
                                  "diversity_backfill"), where)
            params["max_size"] = _number(mapping, "max_size", where,
                                         default=..., minimum=1, integer=True)
            params["elite_size"] = _number(mapping, "elite_size", where,
                                           default=0, minimum=0, integer=True)
            params["diversity_quota"] = _number(mapping, "diversity_quota", where,
                                                default=0, minimum=0, integer=True)
            params["diversity_key"] = _choice(
                mapping, "diversity_key", tuple(DIVERSITY_KEYS), where,
                default="scaffold")
            params["diversity_backfill"] = _choice(
                mapping, "diversity_backfill", DIVERSITY_BACKFILL_MODES, where,
                default="score")

        name = mapping.get("name", step_type.capitalize())
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(
                f"{where}.name: expected a non-empty string, got {name!r}.")
        return StepConfig(type=step_type, name=name, params=params)


@dataclass(frozen=True)
class FiltersConfig:
    """
    The guard-rail steps that open the evaluation pipeline.

    Two forms are accepted. The *preset* form passes its parameters straight to
    :func:`~pepflex.molecule.filters.default_filter_steps`, which is what the
    README's examples use. The *explicit* form names the steps and their order,
    for a run that wants, say, uniqueness before properties.

    Attributes:
        enabled (bool): False drops the guard rails entirely, which is only
            sensible for a smoke test.
        profile (str): A key of :data:`FILTER_PROFILES`.
        min_heavy_atoms (int): Inclusive lower bound.
        max_heavy_atoms (int): Inclusive upper bound.
        max_sa_score (Optional[float]): SA-score ceiling, or None to skip it.
        alert_catalogs (Tuple[str, ...]): RDKit alert catalogs, possibly empty.
        unique (bool): Whether InChIKey deduplication is appended.
        smiles_column (str): The column the steps read.
        steps (Optional[Tuple[str, ...]]): The explicit step order, or None for
            the preset order.
    """

    enabled: bool = True
    profile: str = "default"
    min_heavy_atoms: int = _filters.DEFAULT_MIN_HEAVY_ATOMS
    max_heavy_atoms: int = _filters.DEFAULT_MAX_HEAVY_ATOMS
    max_sa_score: Optional[float] = _filters.DEFAULT_MAX_SA_SCORE
    alert_catalogs: Tuple[str, ...] = ("PAINS",)
    unique: bool = True
    smiles_column: str = _filters.DEFAULT_SMILES_COLUMN
    steps: Optional[Tuple[str, ...]] = None

    def to_dict(self) -> Dict[str, Any]:
        """
        Serializes the filter block.

        Returns:
            Dict[str, Any]: Every field, defaults included, so the written
                configuration is self-describing.
        """
        out: Dict[str, Any] = {
            "enabled": self.enabled,
            "profile": self.profile,
            "min_heavy_atoms": self.min_heavy_atoms,
            "max_heavy_atoms": self.max_heavy_atoms,
            "max_sa_score": self.max_sa_score,
            "alert_catalogs": list(self.alert_catalogs),
            "unique": self.unique,
            "smiles_column": self.smiles_column,
        }
        if self.steps is not None:
            out["steps"] = list(self.steps)
        return out

    @staticmethod
    def from_dict(data: Any, where: str = "evaluation.filters") -> "FiltersConfig":
        """
        Reads a filter block.

        Args:
            data (Any): The mapping read from the document, or None for the
                defaults.
            where (str): The dotted path, for error messages.

        Returns:
            FiltersConfig: The parsed block.

        Raises:
            ConfigError: On an unknown key, an unknown profile, an unknown step
                name or an inverted heavy-atom window.
        """
        if data is None:
            return FiltersConfig()
        mapping = _require_mapping(data, where)
        allowed = ("enabled", "profile", "min_heavy_atoms", "max_heavy_atoms",
                   "max_sa_score", "alert_catalogs", "unique", "smiles_column",
                   "steps")
        _check_keys(mapping, allowed, where)

        enabled = mapping.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ConfigError(f"{where}.enabled: expected true or false, got {enabled!r}.")
        unique = mapping.get("unique", True)
        if not isinstance(unique, bool):
            raise ConfigError(f"{where}.unique: expected true or false, got {unique!r}.")

        profile = _choice(mapping, "profile", tuple(FILTER_PROFILES), where,
                          default="default")
        min_heavy = _number(mapping, "min_heavy_atoms", where,
                            default=_filters.DEFAULT_MIN_HEAVY_ATOMS,
                            minimum=1, integer=True)
        max_heavy = _number(mapping, "max_heavy_atoms", where,
                            default=_filters.DEFAULT_MAX_HEAVY_ATOMS,
                            minimum=1, integer=True)
        if min_heavy > max_heavy:
            raise ConfigError(
                f"{where}: min_heavy_atoms ({min_heavy}) is greater than "
                f"max_heavy_atoms ({max_heavy}); no molecule can pass."
            )
        max_sa = _number(mapping, "max_sa_score", where,
                         default=(None if "max_sa_score" in mapping
                                  else _filters.DEFAULT_MAX_SA_SCORE),
                         minimum=1.0, maximum=10.0)

        catalogs = mapping.get("alert_catalogs", ("PAINS",))
        if isinstance(catalogs, str):
            raise ConfigError(
                f"{where}.alert_catalogs: expected a list of catalog names, got "
                f"the string {catalogs!r}. Write it as a list: ['{catalogs}']."
            )
        if not isinstance(catalogs, (list, tuple)):
            raise ConfigError(
                f"{where}.alert_catalogs: expected a list, got "
                f"{type(catalogs).__name__}."
            )
        for index, item in enumerate(catalogs):
            if not isinstance(item, str):
                raise ConfigError(
                    f"{where}.alert_catalogs[{index}]: expected a catalog name, "
                    f"got {item!r}."
                )

        smiles_column = mapping.get("smiles_column", _filters.DEFAULT_SMILES_COLUMN)
        if not isinstance(smiles_column, str) or not smiles_column:
            raise ConfigError(
                f"{where}.smiles_column: expected a column name, got "
                f"{smiles_column!r}."
            )

        steps = mapping.get("steps")
        if steps is not None:
            if not isinstance(steps, (list, tuple)):
                raise ConfigError(
                    f"{where}.steps: expected a list of filter step names, got "
                    f"{type(steps).__name__}. Valid steps: {sorted(FILTER_STEPS)}."
                )
            for index, item in enumerate(steps):
                if item not in FILTER_STEPS:
                    raise ConfigError(
                        f"{where}.steps[{index}]: unknown filter step "
                        f"'{item}'.{_suggest(item, tuple(FILTER_STEPS))} "
                        f"Valid steps: {sorted(FILTER_STEPS)}."
                    )
            steps = tuple(steps)

        return FiltersConfig(
            enabled=enabled, profile=profile, min_heavy_atoms=min_heavy,
            max_heavy_atoms=max_heavy, max_sa_score=max_sa,
            alert_catalogs=tuple(catalogs), unique=unique,
            smiles_column=smiles_column, steps=steps,
        )

    def build(self) -> List[Callable[[pd.DataFrame], pd.DataFrame]]:
        """
        Builds the ordered filter steps.

        Returns:
            List[Callable[[pandas.DataFrame], pandas.DataFrame]]: The steps,
                empty when the block is disabled.
        """
        if not self.enabled:
            return []
        profile = FILTER_PROFILES[self.profile]
        if self.steps is None:
            return list(_filters.default_filter_steps(
                profile=profile,
                min_heavy_atoms=self.min_heavy_atoms,
                max_heavy_atoms=self.max_heavy_atoms,
                max_sa_score=self.max_sa_score,
                alert_catalogs=tuple(self.alert_catalogs),
                unique=self.unique,
                smiles_column=self.smiles_column,
            ))
        arguments: Dict[str, Dict[str, Any]] = {
            "validity": {"smiles_column": self.smiles_column},
            "heavy_atoms": {"min_heavy_atoms": self.min_heavy_atoms,
                            "max_heavy_atoms": self.max_heavy_atoms,
                            "smiles_column": self.smiles_column},
            "properties": {"profile": profile, "smiles_column": self.smiles_column},
            "sa_score": {"max_sa_score": (self.max_sa_score
                                          if self.max_sa_score is not None
                                          else _filters.DEFAULT_MAX_SA_SCORE),
                         "smiles_column": self.smiles_column},
            "structural_alerts": {"catalogs": tuple(self.alert_catalogs) or ("PAINS",),
                                  "smiles_column": self.smiles_column},
            "uniqueness": {"smiles_column": self.smiles_column},
        }
        return [FILTER_STEPS[name](**arguments[name]) for name in self.steps]


@dataclass(frozen=True)
class ScoringConfig:
    """
    One scoring column added to the evaluation frame.

    Attributes:
        function (str): A key of :data:`SCORER_REGISTRY`.
        column (str): The column the value is written to. Defaults to
            ``function``.
        on_error (float): The value used when the scorer returns None or
            raises. Defaults to 0.0, which ranks an unscorable molecule last
            under a maximizing ranker.
    """

    function: str
    column: str = ""
    on_error: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """
        Serializes the scoring entry.

        Returns:
            Dict[str, Any]: The function key, the resolved column and
                ``on_error``.
        """
        return {"function": self.function,
                "column": self.column or self.function,
                "on_error": self.on_error}

    @staticmethod
    def from_dict(data: Any, where: str) -> "ScoringConfig":
        """
        Reads one scoring entry.

        Args:
            data (Any): The mapping read from the document.
            where (str): The dotted path, for error messages.

        Returns:
            ScoringConfig: The parsed entry, with ``column`` resolved.

        Raises:
            ConfigError: If the function is missing, dotted, or not registered.
        """
        mapping = _require_mapping(data, where)
        _check_keys(mapping, ("function", "column", "on_error"), where)
        function = mapping.get("function")
        if not isinstance(function, str):
            raise ConfigError(
                f"{where}.function is required and must be a registered scorer "
                f"name. Registered scorers: {scorer_names()}."
            )
        _reject_dotted_name(function, f"{where}.function", "scoring function",
                            scorer_names())
        if function not in SCORER_REGISTRY:
            raise ConfigError(
                f"{where}.function: unknown scoring function "
                f"'{function}'.{_suggest(function, scorer_names())} "
                f"Registered scorers: {scorer_names()}. To add your own, call "
                "pepflex.config.register_scorer() in a module and pass it with "
                "--plugin."
            )
        column = mapping.get("column", function)
        if not isinstance(column, str) or not column:
            raise ConfigError(
                f"{where}.column: expected a column name, got {column!r}.")
        on_error = _number(mapping, "on_error", where, default=0.0)
        return ScoringConfig(function=function, column=column, on_error=float(on_error))

    def build(self, smiles_column: str) -> Callable[[pd.DataFrame], pd.DataFrame]:
        """
        Builds the ``DataFrame -> DataFrame`` step adding this column.

        Args:
            smiles_column (str): The column the scorer reads.

        Returns:
            Callable[[pandas.DataFrame], pandas.DataFrame]: The step.
        """
        scorer = SCORER_REGISTRY[self.function]
        column = self.column or self.function
        on_error = self.on_error

        def score_step(df: pd.DataFrame) -> pd.DataFrame:
            if df is None or df.empty:
                return df
            if smiles_column not in df.columns:
                raise KeyError(
                    f"Scoring step '{column}' needs column '{smiles_column}'; "
                    f"frame has {list(df.columns)}."
                )
            values = []
            for smiles in df[smiles_column]:
                try:
                    value = scorer(smiles)
                except Exception as exc:                    # pragma: no cover
                    logger.debug("Scorer '%s' failed on %r: %s",
                                 self.function, smiles, exc)
                    value = None
                values.append(on_error if value is None else float(value))
            df = df.copy()
            df[column] = values
            return df

        score_step.__name__ = f"score_{column}"
        score_step.__doc__ = (
            f"Evaluator step: writes scorer '{self.function}' into column "
            f"'{column}', reading '{smiles_column}'."
        )
        return score_step


@dataclass(frozen=True)
class RankerConfig:
    """
    The final ranking of the evaluation frame.

    Attributes:
        kind (str): ``top_n`` or ``pareto``.
        column (str): For ``top_n``, the column sorted on.
        direction (str): For ``top_n``, ``maximize`` or ``minimize``.
        n_to_keep (Optional[int]): How many individuals the ranker returns.
            None returns all and leaves culling to the truncation step.
        maximize (Tuple[str, ...]): For ``pareto``, descriptors to maximize.
        minimize (Tuple[str, ...]): For ``pareto``, descriptors to minimize.
        score_mode (str): For ``pareto``, the scalar projection handed to the
            truncation step.
        nan_policy (str): For ``pareto``, how a row carrying a NaN objective is
            treated -- one of :data:`pepflex.core.pareto.NAN_POLICIES`. A
            descriptor that could not be computed, and a 3D similarity that
            could not be measured, both arrive as NaN; this is the key that
            says what happens to them, and ``"worst"`` -- rank them behind every
            finite row -- is the default for the same reason it is the default
            in :func:`pepflex.molecule.objectives.molecular_pareto_ranker`.
    """

    kind: str = "top_n"
    column: str = "score"
    direction: str = "maximize"
    n_to_keep: Optional[int] = None
    maximize: Tuple[str, ...] = ()
    minimize: Tuple[str, ...] = ()
    score_mode: str = "fitness"
    nan_policy: str = "worst"

    def to_dict(self) -> Dict[str, Any]:
        """
        Serializes the ranker block.

        Returns:
            Dict[str, Any]: Only the keys that matter for this ``kind``.
        """
        if self.kind == "pareto":
            return {"kind": "pareto",
                    "maximize": list(self.maximize),
                    "minimize": list(self.minimize),
                    "n_to_keep": self.n_to_keep,
                    "score_mode": self.score_mode,
                    "nan_policy": self.nan_policy}
        return {"kind": "top_n", "column": self.column,
                "direction": self.direction, "n_to_keep": self.n_to_keep}

    @staticmethod
    def from_dict(data: Any, where: str = "evaluation.ranker") -> "RankerConfig":
        """
        Reads a ranker block.

        Args:
            data (Any): The mapping read from the document, or None.
            where (str): The dotted path, for error messages.

        Returns:
            RankerConfig: The parsed block.

        Raises:
            ConfigError: On an unknown kind or key, a Pareto block naming no
                objective, or an unknown descriptor.
        """
        if data is None:
            return RankerConfig()
        mapping = _require_mapping(data, where)
        kind = _choice(mapping, "kind", RANKER_KINDS, where, default="top_n")
        if kind == "pareto":
            _check_keys(mapping, ("kind", "maximize", "minimize", "n_to_keep",
                                  "score_mode", "nan_policy"), where)
            maximize = mapping.get("maximize") or []
            minimize = mapping.get("minimize") or []
            for label, names in (("maximize", maximize), ("minimize", minimize)):
                if not isinstance(names, (list, tuple)):
                    raise ConfigError(
                        f"{where}.{label}: expected a list of descriptor names, "
                        f"got {type(names).__name__}."
                    )
                for index, name in enumerate(names):
                    if name not in _objectives.DESCRIPTOR_NAMES:
                        raise ConfigError(
                            f"{where}.{label}[{index}]: unknown descriptor "
                            f"'{name}'.{_suggest(name, _objectives.DESCRIPTOR_NAMES)} "
                            f"Valid descriptors: {list(_objectives.DESCRIPTOR_NAMES)}."
                        )
            if not maximize and not minimize:
                raise ConfigError(
                    f"{where}: a pareto ranker needs at least one objective; "
                    f"set 'maximize' or 'minimize' to descriptor names from "
                    f"{list(_objectives.DESCRIPTOR_NAMES)}."
                )
            clash = sorted(set(maximize) & set(minimize))
            if clash:
                raise ConfigError(
                    f"{where}: descriptor(s) {clash} are listed in both "
                    "'maximize' and 'minimize'."
                )
            score_mode = mapping.get("score_mode", "fitness")
            if not isinstance(score_mode, str):
                raise ConfigError(
                    f"{where}.score_mode: expected a string, got {score_mode!r}.")
            nan_policy = _choice(mapping, "nan_policy", NAN_POLICIES, where,
                                 default="worst")
            return RankerConfig(
                kind="pareto", maximize=tuple(maximize), minimize=tuple(minimize),
                n_to_keep=_number(mapping, "n_to_keep", where, default=None,
                                  minimum=1, integer=True),
                score_mode=score_mode, nan_policy=nan_policy,
            )

        _check_keys(mapping, ("kind", "column", "direction", "n_to_keep"), where)
        column = mapping.get("column", "score")
        if not isinstance(column, str) or not column:
            raise ConfigError(
                f"{where}.column: expected a column name, got {column!r}.")
        direction = _choice(mapping, "direction", ("maximize", "minimize"), where,
                            default="maximize")
        return RankerConfig(
            kind="top_n", column=column, direction=direction,
            n_to_keep=_number(mapping, "n_to_keep", where, default=None,
                              minimum=1, integer=True),
        )

    def build(self) -> Callable[[pd.DataFrame], Tuple[List[Molecule], Optional[List[float]]]]:
        """
        Builds the ranker callable an ``Evaluator`` takes.

        Returns:
            Callable: ``DataFrame -> (ranked individuals, scores)``.
        """
        if self.kind == "pareto":
            return _objectives.molecular_pareto_ranker(
                maximize=self.maximize, minimize=self.minimize,
                n_to_keep=self.n_to_keep, score_mode=self.score_mode,
                nan_policy=self.nan_policy,
            )

        column = self.column
        ascending = self.direction == "minimize"
        n_to_keep = self.n_to_keep

        def rank_by_column(df: pd.DataFrame):
            if df is None or df.empty:
                return [], None
            if column not in df.columns:
                raise KeyError(
                    f"Ranker needs column '{column}'; frame has "
                    f"{list(df.columns)}. Add a scoring entry writing it, or "
                    "point evaluation.ranker.column at an existing column."
                )
            # mergesort keeps the sort stable, so two molecules with equal
            # scores keep their incoming order and the run stays reproducible.
            ordered = df.sort_values(column, ascending=ascending, kind="mergesort")
            if n_to_keep is not None:
                ordered = ordered.head(n_to_keep)
            individuals = [Molecule.from_dict(row.to_dict())
                           for _, row in ordered.iterrows()]
            scores = [float(value) for value in ordered[column].tolist()]
            if ascending:
                # The truncation step keeps the *highest* scores, so a
                # minimizing run must hand it negated values.
                scores = [-value for value in scores]
            return individuals, scores

        rank_by_column.__name__ = f"rank_by_{column}"
        return rank_by_column


@dataclass(frozen=True)
class EvaluationConfig:
    """
    The whole evaluation pipeline: filters, scoring columns, ranker.

    Attributes:
        filters (FiltersConfig): The guard rails, run first.
        scoring (Tuple[ScoringConfig, ...]): The scoring columns, in order.
        ranker (RankerConfig): The final ranking.
        save_intermediate (bool): Whether the evaluator writes every
            intermediate frame to disk.
    """

    filters: FiltersConfig = field(default_factory=FiltersConfig)
    scoring: Tuple[ScoringConfig, ...] = ()
    ranker: RankerConfig = field(default_factory=RankerConfig)
    save_intermediate: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """
        Serializes the evaluation block.

        Returns:
            Dict[str, Any]: The normalized block.
        """
        return {
            "filters": self.filters.to_dict(),
            "scoring": [entry.to_dict() for entry in self.scoring],
            "ranker": self.ranker.to_dict(),
            "save_intermediate": self.save_intermediate,
        }

    @staticmethod
    def from_dict(data: Any, where: str = "evaluation") -> "EvaluationConfig":
        """
        Reads an evaluation block.

        Args:
            data (Any): The mapping read from the document.
            where (str): The dotted path, for error messages.

        Returns:
            EvaluationConfig: The parsed block.

        Raises:
            ConfigError: On an unknown key, a malformed scoring list, or a
                ``top_n`` ranker pointing at a column nothing produces.
        """
        mapping = _require_mapping(data if data is not None else {}, where)
        _check_keys(mapping, ("filters", "scoring", "ranker", "save_intermediate"),
                    where)
        filters = FiltersConfig.from_dict(mapping.get("filters"), f"{where}.filters")

        raw_scoring = mapping.get("scoring") or []
        if isinstance(raw_scoring, dict):
            raw_scoring = [raw_scoring]
        if not isinstance(raw_scoring, (list, tuple)):
            raise ConfigError(
                f"{where}.scoring: expected a list of scoring entries, got "
                f"{type(raw_scoring).__name__}."
            )
        scoring = tuple(ScoringConfig.from_dict(entry, f"{where}.scoring[{index}]")
                        for index, entry in enumerate(raw_scoring))

        ranker = RankerConfig.from_dict(mapping.get("ranker"), f"{where}.ranker")
        if ranker.kind == "top_n":
            produced = {entry.column or entry.function for entry in scoring}
            if ranker.column not in produced:
                raise ConfigError(
                    f"{where}.ranker.column: '{ranker.column}' is not produced "
                    f"by any scoring entry. Columns written by "
                    f"{where}.scoring: {sorted(produced) or '(none)'}. Add a "
                    "scoring entry writing it, or use a pareto ranker."
                )

        save_intermediate = mapping.get("save_intermediate", False)
        if not isinstance(save_intermediate, bool):
            raise ConfigError(
                f"{where}.save_intermediate: expected true or false, got "
                f"{save_intermediate!r}."
            )
        return EvaluationConfig(filters=filters, scoring=scoring, ranker=ranker,
                                save_intermediate=save_intermediate)

    def build(self, output_dir: Optional[str] = None) -> Evaluator:
        """
        Builds the configured :class:`~pepflex.core.evaluator.Evaluator`.

        Args:
            output_dir (Optional[str]): Where intermediate frames go when
                ``save_intermediate`` is set.

        Returns:
            Evaluator: Filters first, scoring columns next, then the ranker --
                the order the README's examples wire by hand, because the
                filters are cheap and the oracle is not.
        """
        pipeline = self.filters.build()
        pipeline += [entry.build(self.filters.smiles_column) for entry in self.scoring]
        if self.ranker.kind == "pareto":
            pipeline.append(_objectives.descriptor_step(
                names=tuple(self.ranker.maximize) + tuple(self.ranker.minimize),
                smiles_column=self.filters.smiles_column,
            ))
        return Evaluator(
            evaluation_pipeline=pipeline,
            ranker_function=self.ranker.build(),
            save_intermediate=self.save_intermediate,
            output_dir=output_dir,
        )


@dataclass(frozen=True)
class StoppingConfig:
    """
    When the run stops.

    Attributes:
        max_rounds (int): The hard cap on rounds. Always required: a run must
            be guaranteed to terminate.
        target_score (Optional[float]): Stop as soon as the best individual
            reaches this score. None never stops early.
        patience (Optional[int]): Stop after this many consecutive rounds with
            no improvement of the best score. None disables it.
    """

    max_rounds: int = 1
    target_score: Optional[float] = None
    patience: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        """
        Serializes the stopping block.

        Returns:
            Dict[str, Any]: The three fields.
        """
        return {"max_rounds": self.max_rounds,
                "target_score": self.target_score,
                "patience": self.patience}

    @staticmethod
    def from_dict(data: Any, where: str = "stopping") -> "StoppingConfig":
        """
        Reads a stopping block.

        Args:
            data (Any): The mapping read from the document.
            where (str): The dotted path, for error messages.

        Returns:
            StoppingConfig: The parsed block.

        Raises:
            ConfigError: If the block is absent or ``max_rounds`` is missing.
        """
        mapping = _require_mapping(data if data is not None else {}, where)
        _check_keys(mapping, ("max_rounds", "target_score", "patience"), where)
        return StoppingConfig(
            max_rounds=_number(mapping, "max_rounds", where, default=...,
                               minimum=1, integer=True),
            target_score=_number(mapping, "target_score", where, default=None),
            patience=_number(mapping, "patience", where, default=None,
                             minimum=1, integer=True),
        )


@dataclass(frozen=True)
class RunConfig:
    """
    A complete, validated description of a PepFlex run.

    Build one with :func:`load_config` or :meth:`from_dict`, turn it into live
    objects with :meth:`build`, and write it back out with :meth:`to_dict`.
    Round-tripping is exact: ``RunConfig.from_dict(cfg.to_dict()) == cfg``.

    Attributes:
        schema_version (int): The schema this document follows.
        name (str): A label for the run, used in round names and in the output.
        seed (int): The single seed every stochastic choice derives from.
        individual (str): The individual family; see :data:`INDIVIDUAL_KINDS`.
        population (PopulationConfig): The starting structures.
        steps (Tuple[StepConfig, ...]): The round pipeline, in order.
        evaluation (EvaluationConfig): Filters, scoring and ranking.
        stopping (StoppingConfig): The stopping condition.
        provenance (Provenance): The recorded environment.
        base_dir (Optional[str]): Directory relative paths resolve against,
            normally that of the configuration file. Excluded from equality
            and from the serialized form, since it is where the file *is*
            rather than what it *says*.
    """

    schema_version: int = SCHEMA_VERSION
    name: str = "pepflex-run"
    seed: int = 0
    individual: str = "molecule"
    population: PopulationConfig = field(default_factory=PopulationConfig)
    steps: Tuple[StepConfig, ...] = ()
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    stopping: StoppingConfig = field(default_factory=StoppingConfig)
    provenance: Provenance = field(default_factory=Provenance)
    base_dir: Optional[str] = field(default=None, compare=False)

    # -- serialization ---------------------------------------------------

    def to_dict(self, refresh_provenance: bool = False) -> Dict[str, Any]:
        """
        Serializes this configuration to a plain, YAML-safe mapping.

        The output is *normalized*: every default is written explicitly, so the
        file saved beside a run's results states the whole experiment rather
        than the subset the author happened to type.

        Args:
            refresh_provenance (bool): Replace the provenance block with the
                current environment. ``pepflex run`` does this when saving its
                record; a plain round trip does not, so that the original
                environment is preserved.

        Returns:
            Dict[str, Any]: The configuration as data.
        """
        provenance = Provenance.current() if refresh_provenance else self.provenance
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "seed": self.seed,
            "individual": self.individual,
            "population": self.population.to_dict(),
            "round": {"steps": [step.to_dict() for step in self.steps]},
            "evaluation": self.evaluation.to_dict(),
            "stopping": self.stopping.to_dict(),
            "provenance": provenance.to_dict(),
        }

    @staticmethod
    def from_dict(data: Any, base_dir: Optional[str] = None) -> "RunConfig":
        """
        Validates a mapping and returns the configuration it describes.

        Validation is eager and total: every key is checked before anything is
        built, so ``pepflex validate`` sees the same errors a run would.

        Args:
            data (Any): The parsed document.
            base_dir (Optional[str]): Directory relative paths resolve against.

        Returns:
            RunConfig: The validated configuration.

        Raises:
            ConfigError: On any schema violation, with the offending key named.
        """
        mapping = _require_mapping(data, "(root)")
        allowed = ("schema_version", "name", "seed", "individual", "population",
                   "round", "evaluation", "stopping", "provenance")
        _check_keys(mapping, allowed, "(root)")

        schema_version = _number(mapping, "schema_version", "(root)",
                                 default=SCHEMA_VERSION, minimum=1, integer=True)
        if schema_version > SCHEMA_VERSION:
            raise ConfigError(
                f"(root).schema_version: this configuration declares version "
                f"{schema_version}, but this PepFlex reads up to "
                f"{SCHEMA_VERSION}. Upgrade PepFlex rather than guessing at the "
                "newer schema."
            )

        name = mapping.get("name", "pepflex-run")
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(
                f"(root).name: expected a non-empty string, got {name!r}.")

        if "seed" not in mapping or mapping["seed"] is None:
            raise ConfigError(
                "(root).seed is required. A run without a recorded seed cannot "
                "be reproduced, which is the entire point of a configuration "
                "file; set it to any integer."
            )
        seed = _number(mapping, "seed", "(root)", default=..., minimum=0, integer=True)

        individual = _choice(mapping, "individual", INDIVIDUAL_KINDS, "(root)",
                             default="molecule")

        population = PopulationConfig.from_dict(mapping.get("population"), "population")

        round_block = _require_mapping(mapping.get("round") or {}, "round")
        _check_keys(round_block, ("steps",), "round")
        raw_steps = round_block.get("steps")
        if not isinstance(raw_steps, (list, tuple)) or not raw_steps:
            raise ConfigError(
                "round.steps: expected a non-empty list of pipeline steps. "
                f"Each step is a mapping with a 'type' among {sorted(STEP_TYPES)}."
            )
        steps = tuple(StepConfig.from_dict(step, f"round.steps[{index}]")
                      for index, step in enumerate(raw_steps))

        evaluation = EvaluationConfig.from_dict(mapping.get("evaluation"), "evaluation")
        stopping = StoppingConfig.from_dict(mapping.get("stopping"), "stopping")
        provenance = Provenance.from_dict(mapping.get("provenance"), "provenance")

        config = RunConfig(
            schema_version=schema_version, name=name, seed=seed,
            individual=individual, population=population, steps=steps,
            evaluation=evaluation, stopping=stopping, provenance=provenance,
            base_dir=base_dir,
        )
        config._check_coherence()
        return config

    def _check_coherence(self) -> None:
        """
        Checks the cross-key invariants a per-key check cannot see.

        Raises:
            ConfigError: If an elitist mutation or a crossover step grows the
                pool with no truncation step after it, or if a truncation step
                would act on no scores at all.
        """
        types = [step.type for step in self.steps]
        grows = any(
            step.type == "crossover"
            or (step.type == "mutation" and step.params.get("elitist", True))
            for step in self.steps
        )
        if grows and "truncation" not in types:
            raise ConfigError(
                "round.steps: this pipeline grows the pool (an elitist "
                "mutation step or a crossover step appends children) but has no "
                "'truncation' step, so the pool would grow without bound from "
                "round to round. Add a step of type 'truncation' with a "
                "'max_size', or set elitist: false on the mutation step."
            )
        if "truncation" in types and "evaluation" not in types:
            raise ConfigError(
                "round.steps: a 'truncation' step with no 'evaluation' step "
                "before it has no scores to keep the best by, so it would cull "
                "the pool at random. Add a step of type 'evaluation'."
            )
        if "truncation" in types and "evaluation" in types:
            if types.index("evaluation") > types.index("truncation"):
                raise ConfigError(
                    "round.steps: the 'evaluation' step comes after the "
                    "'truncation' step, so truncation runs with stale or "
                    "missing scores. Put the evaluation step first."
                )
        if "replenishment" in types and "evaluation" in types:
            if types.index("replenishment") < types.index("evaluation"):
                logger.warning(
                    "round.steps: replenishment runs before evaluation, so the "
                    "freshly generated individuals are scored this round. That "
                    "is legal but unusual.")

    # -- building --------------------------------------------------------

    def build(self, output_dir: Optional[str] = None) -> "RunPlan":
        """
        Turns this configuration into the live objects of a run.

        Args:
            output_dir (Optional[str]): Where the evaluator writes intermediate
                frames, when it is configured to.

        Returns:
            RunPlan: The pool, processor, evaluator and generator, wired and
                ready for :func:`execute_run`.

        Raises:
            ConfigError: If a starting SMILES cannot be parsed by RDKit, which
                is a configuration error rather than a chemistry failure.
        """
        rng = np.random.default_rng(self.seed)
        smiles_list = self.population.resolve_smiles(self.base_dir)

        pool = PoolManager(individual_cls=Molecule)
        for index, smiles in enumerate(smiles_list):
            individual = Molecule(smiles, source_generation_params={
                "type": "initial", "index": index})
            if not individual.is_valid:
                raise ConfigError(
                    f"population.smiles[{index}]: RDKit cannot parse "
                    f"'{smiles}'."
                )
            pool.add_individual(individual)

        evaluator = self.evaluation.build(output_dir)
        processor = RoundProcessor(rng=rng)

        starting = list(smiles_list)

        def generate(count: int) -> List[Molecule]:
            """
            Replenishes the pool by resampling the starting structures.

            Args:
                count (int): How many individuals to create.

            Returns:
                List[Molecule]: ``count`` molecules drawn from the starting
                    population with the run's generator.
            """
            return [Molecule(starting[int(rng.integers(len(starting)))],
                             source_generation_params={"type": "replenishment"})
                    for _ in range(count)]

        processor.set_generation_function(generate)

        for step in self.steps:
            self._add_step(processor, step, evaluator, rng)

        return RunPlan(config=self, pool=pool, processor=processor,
                       evaluator=evaluator, rng=rng)

    def _add_step(self, processor: RoundProcessor, step: StepConfig,
                  evaluator: Evaluator, rng: np.random.Generator) -> None:
        """
        Adds one configured step to the processor's pipeline.

        Args:
            processor (RoundProcessor): The processor being configured.
            step (StepConfig): The step to add.
            evaluator (Evaluator): The evaluator an evaluation step runs.
            rng (numpy.random.Generator): The run's generator, shared with
                every operator so that the whole run derives from one seed.
        """
        if step.type == "mutation":
            operator = _configure_mutator(step.params["operator"], rng,
                                          step.params.get("operator_params") or {})
            function = (processor._execute_elitist_mutation_step
                        if step.params.get("elitist", True)
                        else processor._execute_mutation_step)
            processor.add_pipeline_step(
                "mutation", function, step.name, mutator=operator,
                probability_of_application=step.params["probability"])

        elif step.type == "crossover":
            processor.add_pipeline_step(
                "crossover", processor._execute_crossover_step, step.name,
                num_crossovers=step.params["num_crossovers"],
                crossover_probability_per_pair=step.params["probability_per_pair"],
                crossover_function=_state_crossover(
                    step.params["operator"],
                    step.params.get("operator_params") or {}))

        elif step.type == "evaluation":
            processor.add_pipeline_step(
                "evaluation", processor._execute_evaluation_step, step.name,
                evaluator_instance=evaluator)

        elif step.type == "replenishment":
            processor.add_pipeline_step(
                "replenishment", processor._execute_replenishment_step, step.name,
                target_size=step.params["target_size"])

        elif step.type == "truncation":
            quota = int(step.params.get("diversity_quota", 0) or 0)
            processor.add_pipeline_step(
                "truncation", processor._execute_truncation_step, step.name,
                max_size=step.params["max_size"],
                elite_size=step.params["elite_size"],
                diversity_quota=quota,
                # With the quota off the key is never consulted, and passing
                # None keeps the built step byte-identical to the one the
                # imperative examples build, which is what the faithfulness
                # test compares.
                diversity_key=(DIVERSITY_KEYS[step.params["diversity_key"]]
                               if quota else None),
                diversity_backfill=step.params["diversity_backfill"])


def _configure_mutator(key: str, rng: np.random.Generator,
                       operator_params: Dict[str, Any]):
    """
    Produces a round-pipeline mutator from a registry key.

    The registry holds *shared singletons*, registered at import time, so this
    copies the entry before touching it: setting ``rng`` on the registered
    object itself would leak one run's generator into every other user of that
    key in the process.

    With no extra parameters the copy is byte-for-byte the object the
    imperative examples construct -- ``GraphMutator(graph_mutate, rng=rng)`` --
    which is what makes a config-driven run identical to the hand-wired one
    from the same seed. With parameters, a thin adapter forwards them through
    ``__call__``, because ``apply_mutations`` takes no parameters of its own.

    Args:
        key (str): The registry key, already validated.
        rng (numpy.random.Generator): The run's generator.
        operator_params (Dict[str, Any]): Parameters forwarded to the operator.

    Returns:
        An object exposing ``apply_mutations(state) -> state``.
    """
    operator = copy.copy(OPERATOR_REGISTRY.resolve(key))
    operator.rng = rng
    if not operator_params:
        return operator
    return _ParameterizedMutator(operator, dict(operator_params))


class _ParameterizedMutator:
    """
    Adapts an operator plus fixed parameters to the mutation-step contract.

    ``Mutator.apply_mutations`` forwards no parameters, so an operator needing
    ``n_products`` or ``rule_names`` cannot be driven through it directly. This
    wrapper calls the operator itself, with the configured parameters merged
    in, and keeps the state-in/state-out contract the round processor relies
    on: an operator that produced nothing returns the input state unchanged.

    Attributes:
        operator: The wrapped operator.
        params (Dict[str, Any]): Parameters passed on every call.
        rng (numpy.random.Generator): The generator used for every call.
    """

    def __init__(self, operator, params: Dict[str, Any]):
        """
        Initializes the wrapper.

        Args:
            operator: An operator whose ``__call__`` takes
                ``(individual, rng, **params)``.
            params (Dict[str, Any]): The parameters to forward.
        """
        self.operator = operator
        self.params = params
        self.rng = operator.rng

    def apply_mutations(self, state):
        """
        Mutates one state with the configured parameters.

        Args:
            state: The parent's state, a SMILES string.

        Returns:
            The first child's state, or ``state`` unchanged when the operator
            yielded nothing.
        """
        individual_cls = self.operator.individual_cls or Molecule
        parent = individual_cls.from_state(state)
        children = self.operator(parent, self.rng, **self.params)
        if not children:
            return state
        return children[0].get_state()

    def __repr__(self) -> str:
        return f"_ParameterizedMutator({self.operator!r}, {self.params!r})"


def _state_crossover(key: str, operator_params: Optional[Dict[str, Any]] = None
                     ) -> Callable:
    """
    Lifts a registered crossover operator to the state-level signature.

    ``RoundProcessor._execute_crossover_step`` calls its ``crossover_function``
    with two *states* and expects states back, whereas a registered
    ``Crossover`` takes and returns ``Individual`` objects. This adapter sits
    between the two without either side changing.

    Args:
        key (str): The registry key, already validated.
        operator_params (Optional[Dict[str, Any]]): Parameters forwarded to the
            operator on every call, such as ``crem_link``'s required
            ``db_name``. With none, the call is made exactly as it was before
            this argument existed, which is what keeps a config-driven run
            byte-identical to the hand-wired one.

    Returns:
        Callable: ``(state_a, state_b, rng) -> List[state]``.
    """
    operator = OPERATOR_REGISTRY.resolve(key)
    extra = dict(operator_params or {})

    def crossover(state_a, state_b, rng):
        parent_a = Molecule.from_state(state_a)
        parent_b = Molecule.from_state(state_b)
        children = (operator(parent_a, parent_b, rng, **extra) if extra
                    else operator(parent_a, parent_b, rng))
        return [child.get_state() for child in children]

    crossover.__name__ = f"crossover_{key}"
    crossover.__doc__ = (
        f"State-level adapter around the registered crossover '{key}'.")
    # So that a crossover child records the operator rather than this closure:
    # see pepflex.core.round._crossover_operator_name.
    crossover.operator_name = key
    return crossover


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------

@dataclass
class RoundResult:
    """
    What one round produced, for progress reporting and for the run record.

    Attributes:
        index (int): The 1-based round number.
        pool_size (int): The pool size after the round.
        best_score (Optional[float]): The best score in the pool, by the
            configuration's primary scoring column, or None when the run has no
            scoring entry.
        logs (pandas.DataFrame): The round's own log frame.
    """

    index: int
    pool_size: int
    best_score: Optional[float]
    logs: pd.DataFrame


@dataclass
class RunPlan:
    """
    The live objects a :class:`RunConfig` builds, ready to run.

    Keeping these together, rather than returning a tuple, is what lets
    :func:`execute_run` evaluate the stopping condition and report progress
    without reaching into the processor's private state.

    Attributes:
        config (RunConfig): The configuration these objects came from.
        pool (PoolManager): The starting pool.
        processor (RoundProcessor): The configured round processor.
        evaluator (Evaluator): The configured evaluator.
        rng (numpy.random.Generator): The run's single generator.
    """

    config: RunConfig
    pool: PoolManager
    processor: RoundProcessor
    evaluator: Evaluator
    rng: np.random.Generator

    def best_score(self, pool: Optional[PoolManager] = None) -> Optional[float]:
        """
        Scores the pool by the primary scoring column and returns the best.

        This recomputes the score from the pool rather than reading the
        processor's last selection scores, so it stays on the public API and
        cannot disagree with the configured direction.

        Args:
            pool (Optional[PoolManager]): The pool to score. Defaults to this
                plan's current pool.

        Returns:
            Optional[float]: The best score, or None when the configuration
                declares no scoring entry.
        """
        scoring = self.config.evaluation.scoring
        if not scoring:
            return None
        primary = scoring[0]
        scorer = SCORER_REGISTRY[primary.function]
        individuals = (pool or self.pool).get_all_individuals()
        values: List[float] = []
        for individual in individuals:
            try:
                value = scorer(individual.get_state())
            except Exception:                               # pragma: no cover
                value = None
            if value is not None:
                values.append(float(value))
        if not values:
            return None
        minimizing = (self.config.evaluation.ranker.kind == "top_n"
                      and self.config.evaluation.ranker.direction == "minimize")
        return min(values) if minimizing else max(values)


def execute_run(plan: RunPlan,
                on_round: Optional[Callable[[RoundResult], None]] = None
                ) -> Tuple[PoolManager, pd.DataFrame, List[RoundResult]]:
    """
    Runs the configured rounds until the stopping condition fires.

    Args:
        plan (RunPlan): The built run.
        on_round (Optional[Callable[[RoundResult], None]]): Called after each
            round, for progress reporting. The CLI passes a printer here; the
            library default is to report nothing.

    Returns:
        Tuple[PoolManager, pandas.DataFrame, List[RoundResult]]: The final
            pool, every round's logs concatenated, and the per-round results.
    """
    stopping = plan.config.stopping
    pool = plan.pool
    results: List[RoundResult] = []
    all_logs: List[pd.DataFrame] = []
    best_so_far: Optional[float] = None
    stale_rounds = 0
    minimizing = (plan.config.evaluation.ranker.kind == "top_n"
                  and plan.config.evaluation.ranker.direction == "minimize")

    for index in range(1, stopping.max_rounds + 1):
        pool, logs = plan.processor.run_round(
            pool, round_name=f"{plan.config.name}_round_{index}")
        all_logs.append(logs)
        best = plan.best_score(pool)
        result = RoundResult(index=index, pool_size=pool.get_pool_size(),
                             best_score=best, logs=logs)
        results.append(result)
        # Publish this round's population before the callback runs. Without this
        # an on_round callback reads the *starting* pool (plan.pool is otherwise
        # only assigned after the loop) and records generation 1 every time.
        plan.pool = pool
        if on_round is not None:
            on_round(result)

        if best is not None:
            improved = (best_so_far is None
                        or (best < best_so_far if minimizing else best > best_so_far))
            if improved:
                best_so_far = best
                stale_rounds = 0
            else:
                stale_rounds += 1

            if stopping.target_score is not None:
                reached = (best <= stopping.target_score if minimizing
                           else best >= stopping.target_score)
                if reached:
                    logger.info("Stopping after round %d: target score %.4f "
                                "reached (best %.4f).", index,
                                stopping.target_score, best)
                    break
            if stopping.patience is not None and stale_rounds >= stopping.patience:
                logger.info("Stopping after round %d: no improvement for %d "
                            "rounds.", index, stale_rounds)
                break

    plan.pool = pool
    combined = (pd.concat(all_logs, ignore_index=True) if all_logs
                else pd.DataFrame())
    return pool, combined, results


# --------------------------------------------------------------------------
# Document I/O
# --------------------------------------------------------------------------

def _require_yaml():
    """
    Imports PyYAML, with a message naming the install when it is absent.

    Returns:
        The ``yaml`` module.

    Raises:
        ConfigError: If PyYAML is not installed.
    """
    try:
        import yaml
    except ImportError as exc:                              # pragma: no cover
        raise ConfigError(
            "Reading a PepFlex configuration needs PyYAML, which is missing. "
            "Install it with: pip install pepflex[cli]  (or pip install PyYAML)."
        ) from exc
    return yaml


def loads_config(text: str, base_dir: Optional[str] = None) -> RunConfig:
    """
    Parses and validates a configuration from a string.

    Args:
        text (str): The YAML (or JSON) document.
        base_dir (Optional[str]): Directory relative paths resolve against.

    Returns:
        RunConfig: The validated configuration.

    Raises:
        ConfigError: If the document is not valid YAML, is not a mapping, or
            violates the schema.
    """
    yaml = _require_yaml()
    try:
        # safe_load, never load: a configuration file must not be able to
        # construct Python objects through !!python/object tags.
        data = yaml.safe_load(text)
    except Exception as exc:
        raise ConfigError(f"Configuration is not valid YAML: {exc}") from exc
    if data is None:
        raise ConfigError("Configuration is empty.")
    return RunConfig.from_dict(data, base_dir=base_dir)


def load_config(path: str) -> RunConfig:
    """
    Loads and validates a configuration file.

    JSON is accepted without special handling because it is a subset of YAML.

    Args:
        path (str): Path to the ``.yaml``, ``.yml`` or ``.json`` file.

    Returns:
        RunConfig: The validated configuration, with ``base_dir`` set to the
            file's directory so that ``smiles_file`` resolves beside it.

    Raises:
        ConfigError: If the file is missing, unreadable, or invalid.
    """
    if not os.path.isfile(path):
        raise ConfigError(f"Configuration file not found: {path}")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
    except OSError as exc:
        raise ConfigError(f"Cannot read configuration '{path}': {exc}") from exc
    config = loads_config(text, base_dir=os.path.dirname(os.path.abspath(path)))
    _warn_on_provenance_drift(config, path)
    return config


def _warn_on_provenance_drift(config: RunConfig, path: str) -> None:
    """
    Logs a warning when the recorded environment is not the current one.

    A mismatch is a fact worth reporting, not a reason to refuse: RDKit decides
    canonical SMILES and every descriptor value, so a configuration recorded
    under another version may not reproduce bit for bit.

    Args:
        config (RunConfig): The loaded configuration.
        path (str): The file it came from, for the message.
    """
    current = Provenance.current()
    recorded = config.provenance
    for label, recorded_value, current_value in (
            ("PepFlex", recorded.pepflex_version, current.pepflex_version),
            ("RDKit", recorded.rdkit_version, current.rdkit_version)):
        if recorded_value and recorded_value != current_value:
            logger.warning(
                "%s: recorded %s version %s differs from the running %s. "
                "Results may not reproduce exactly.",
                path, label, recorded_value, current_value)


def dump_config(config: RunConfig, path: Optional[str] = None,
                refresh_provenance: bool = True) -> str:
    """
    Serializes a configuration back to YAML, optionally writing it.

    Args:
        config (RunConfig): The configuration to write.
        path (Optional[str]): Where to write it. None returns the text only.
        refresh_provenance (bool): Record the current environment rather than
            the one the configuration carries. True by default, because the
            common caller is ``pepflex run`` saving the record of *this* run.

    Returns:
        str: The YAML text.
    """
    yaml = _require_yaml()
    data = config.to_dict(refresh_provenance=refresh_provenance)
    text = yaml.safe_dump(data, sort_keys=False, default_flow_style=False,
                          allow_unicode=True)
    if path:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        logger.info("Configuration written to %s", path)
    return text


def validate_config(path: str) -> RunConfig:
    """
    Validates a configuration file without running anything.

    Building the plan is part of validation: it is what catches an unparseable
    starting SMILES or a missing ``smiles_file``, which no amount of key
    checking would find.

    Args:
        path (str): Path to the configuration file.

    Returns:
        RunConfig: The validated configuration.

    Raises:
        ConfigError: On any problem, with the offending key named.
    """
    config = load_config(path)
    config.build()
    return config


def build_run(path: str, output_dir: Optional[str] = None) -> RunPlan:
    """
    Loads a configuration file and builds its run.

    Args:
        path (str): Path to the configuration file.
        output_dir (Optional[str]): Where the evaluator writes intermediate
            frames, when configured to.

    Returns:
        RunPlan: The built run.

    Raises:
        ConfigError: On any configuration problem.
    """
    return load_config(path).build(output_dir=output_dir)


def _json_default(obj: Any) -> Any:                         # pragma: no cover
    """
    Serializes the few non-JSON types a configuration can hold.

    Args:
        obj (Any): The value json could not encode.

    Returns:
        Any: A JSON-encodable stand-in.
    """
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return str(obj)


def dump_config_json(config: RunConfig, refresh_provenance: bool = True) -> str:
    """
    Serializes a configuration as JSON, which is valid YAML too.

    Args:
        config (RunConfig): The configuration to write.
        refresh_provenance (bool): As in :func:`dump_config`.

    Returns:
        str: The JSON text, two-space indented.
    """
    return json.dumps(config.to_dict(refresh_provenance=refresh_provenance),
                      indent=2, default=_json_default)


__all__.append("dump_config_json")
__all__.append("Provenance")
__all__.append("PopulationConfig")
__all__.append("StepConfig")
__all__.append("FiltersConfig")
__all__.append("ScoringConfig")
__all__.append("RankerConfig")
__all__.append("EvaluationConfig")
__all__.append("StoppingConfig")
