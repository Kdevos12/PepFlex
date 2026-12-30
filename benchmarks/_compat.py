# -*- coding: utf-8 -*-

"""
Making the reference GuacaMol package importable on a modern scientific stack.

**Read this before trusting any number this package produces.**

The GuacaMol goal-directed benchmarks (Brown et al., *J. Chem. Inf. Model.*
2019, 59, 1096) are the reference implementation, they are MIT licensed, and
their goal-directed scoring functions are pure RDKit descriptor and fingerprint
arithmetic -- they need **no ChEMBL dataset and no trained model**. Only the
*distribution-learning* half of GuacaMol needs the training set and the FCD
network. So the goal-directed suite ought to run offline, and it does.

What stops it is one line. Every released ``guacamol`` (checked up to 0.5.5,
the latest on PyPI) opens ``guacamol/utils/chemistry.py`` with::

    from scipy import histogram

``scipy.histogram`` was a deprecated alias for ``numpy.histogram`` and was
**removed in SciPy 1.3** (2019). On any SciPy newer than that -- i.e. on every
environment anyone would install today -- importing *anything* from
``guacamol.standard_benchmarks`` raises ``ImportError`` before a single
scoring function is built. The failure has nothing to do with the dataset: the
package is simply unmaintained against its own dependency floor.

Two further packaging facts, recorded because they decide what this project may
depend on:

* ``guacamol==0.5.5`` requires ``rdkit-pypi``, a distribution that was retired
  in favour of ``rdkit`` and publishes no wheel for Python 3.11+. It therefore
  cannot be resolved at all on a current interpreter; it installs only with
  ``--no-deps``.
* ``guacamol==0.5.2`` resolves, but drags in ``FCD`` and therefore
  **TensorFlow** (~635 MB), which only the distribution-learning benchmarks use.

Hence ``guacamol`` is an *optional* extra of this benchmark package and never a
dependency of ``pepflex`` itself.

What this module does
---------------------

:func:`ensure_guacamol_importable` restores the ``scipy.histogram`` alias --
rebinding it to ``numpy.histogram``, which is exactly what SciPy's alias was --
*before* ``guacamol`` is first imported. It is a three-line compatibility shim,
and it is deliberately narrow:

* It **adds** an attribute to the ``scipy`` namespace; it never removes or
  changes one, and it does nothing at all if SciPy already has the attribute.
* It does not patch, rewrite or vendor any GuacaMol source file. The scoring
  code that produces every number in this package is GuacaMol's own, unmodified.
* ``histogram`` is used by GuacaMol only in distribution-learning helpers
  (KL-divergence over descriptor histograms). **No goal-directed scoring
  function in this package reaches that code path**, so the shim cannot
  influence a reported score -- it only lets the module import.

The honest summary for a reader of the results: *the oracles are the reference
implementation, unmodified, made importable by restoring one alias that SciPy
deleted.* That is a materially different claim from "we reimplemented the
oracles", and it is the reason the numbers in this package may be compared --
with the other caveats stated in the report -- to the published table.
"""

import importlib
import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

__all__ = [
    "GUACAMOL_INSTALL_HINT",
    "ensure_guacamol_importable",
    "guacamol_available",
    "guacamol_unavailable_reason",
]

#: What to tell a user who wants the reference oracles and has not got them.
#: ``--no-deps`` is not optional advice: see the module docstring.
GUACAMOL_INSTALL_HINT = (
    "The reference GuacaMol oracles need the 'guacamol' package: "
    "pip install --no-deps 'guacamol>=0.5.2' "
    "(--no-deps is required: 0.5.5 pins the retired rdkit-pypi, and 0.5.2 "
    "pulls TensorFlow via FCD, which no goal-directed benchmark uses)."
)

_SHIM_APPLIED = False


def ensure_guacamol_importable() -> bool:
    """
    Restores the ``scipy.histogram`` alias GuacaMol still imports.

    Idempotent, and a no-op on a SciPy old enough to still define the alias.
    Safe to call before every import of :mod:`guacamol`; the module-level
    helpers here already do.

    Returns:
        bool: True if this call (or an earlier one) installed the alias, False
            if SciPy provides ``histogram`` itself and nothing was needed.
    """
    global _SHIM_APPLIED
    try:
        import numpy
        import scipy
    except ImportError:  # pragma: no cover - numpy/scipy are hard dependencies
        return False

    if hasattr(scipy, "histogram"):
        return _SHIM_APPLIED

    scipy.histogram = numpy.histogram  # type: ignore[attr-defined]
    if not _SHIM_APPLIED:
        logger.debug(
            "benchmarks: restored the scipy.histogram alias (removed in SciPy "
            "1.3) so that guacamol can be imported. This affects only "
            "guacamol's distribution-learning helpers, which no goal-directed "
            "oracle in this package calls.")
    _SHIM_APPLIED = True
    return True


def _probe() -> Tuple[bool, Optional[str]]:
    """
    Tries to import the GuacaMol goal-directed benchmark builders.

    Returns:
        Tuple[bool, Optional[str]]: ``(available, reason_if_not)``.
    """
    ensure_guacamol_importable()
    try:
        importlib.import_module("guacamol.standard_benchmarks")
    except ImportError as exc:
        return False, f"{exc}. {GUACAMOL_INSTALL_HINT}"
    except Exception as exc:  # pragma: no cover - defensive
        return False, f"guacamol imported but is unusable: {exc!r}"
    return True, None


_AVAILABLE: Optional[bool] = None
_REASON: Optional[str] = None


def guacamol_available() -> bool:
    """
    Reports whether the reference GuacaMol oracles can be built here.

    The probe is performed once and cached, because importing
    ``guacamol.standard_benchmarks`` costs several seconds (it reaches
    TensorFlow through ``FCD`` on 0.5.2).

    Returns:
        bool: True when :mod:`guacamol.standard_benchmarks` imports.
    """
    global _AVAILABLE, _REASON
    if _AVAILABLE is None:
        _AVAILABLE, _REASON = _probe()
    return _AVAILABLE


def guacamol_unavailable_reason() -> Optional[str]:
    """
    Explains why the reference oracles are not available, for a skip reason.

    Returns:
        Optional[str]: The import error plus the install hint, or None when
            GuacaMol is in fact available.
    """
    guacamol_available()
    return _REASON
