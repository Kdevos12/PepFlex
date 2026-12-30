# -*- coding: utf-8 -*-

"""
Example plugin: a scoring function a configuration may then name.

This is the second half of PepFlex's "config plus one module" model. A
configuration file may only name *registered* scoring functions, and it can
never name a dotted import path -- so the way to score with your own code is to
put it in a module like this one and name the module on the command line::

    pepflex run examples/plugin_scorer.yaml --plugin examples/custom_scorer.py

The import that makes ``ring_density`` available is therefore an act of the
person running the command, not a side effect of reading somebody's YAML. That
is the whole point: ``pepflex validate`` on a configuration you were sent never
executes anything it contains.

Replace the body below with a docking wrapper, a trained model, or whatever the
campaign actually optimizes. The contract is one function,
``(smiles: str) -> Optional[float]``, returning None when the molecule cannot
be scored.
"""

from typing import Optional

from rdkit import Chem

from pepflex.config import register_scorer


def ring_density(smiles: str) -> Optional[float]:
    """
    Scores a molecule by its fraction of ring atoms.

    A deliberately trivial stand-in for a real oracle: it is deterministic,
    needs nothing but RDKit, and rewards fused, compact structures.

    Args:
        smiles (str): The SMILES string to score.

    Returns:
        Optional[float]: Ring atoms divided by heavy atoms, in [0, 1], or None
            when RDKit cannot parse the structure or it has no heavy atom.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    heavy_atoms = mol.GetNumHeavyAtoms()
    if heavy_atoms == 0:
        return None
    ring_atoms = sum(1 for atom in mol.GetAtoms() if atom.IsInRing())
    return ring_atoms / heavy_atoms


register_scorer("ring_density", ring_density, overwrite=True)
