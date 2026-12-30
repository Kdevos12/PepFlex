# -*- coding: utf-8 -*-

"""
Peptide assembly.

Turns a sequence of free amino acids into a single molecule by forming peptide
bonds with an RDKit SMARTS reaction.
"""

import logging
from typing import List, Optional, Union

from .residues import AllChem, Chem, get_smiles_from_3L

logger = logging.getLogger(__name__)

__all__ = ["assemble_peptide", "PEPTIDE_BOND_SMARTS", "BACKBONE_PEPTIDE_BOND_SMARTS"]

#: Condensation of a free carboxylic acid with a free amine into an amide bond.
#:
#: .. deprecated::
#:
#:    **Legacy, chemically unsound; no longer the default.** This pattern is
#:    *not regiospecific*: it matches *any* free acid against *any* free amine,
#:    so a residue list containing aspartate, glutamate or lysine can condense
#:    through a side chain instead of the alpha-carboxyl/alpha-amine pair,
#:    giving a *branched* isomer with the right molecular formula and the right
#:    amide count -- a silent mis-assembly.
#:    ``assemble_peptide("Ala-Glu-Ala-Ala-Ala", input_type=1)`` reproduced it.
#:    Whether it misfires depends on RDKit atom ordering, so it is sequence- and
#:    length-dependent. It is reachable only through
#:    ``assemble_peptide(..., backbone_only=False)``, which exists so that a
#:    result produced before the default changed can be reproduced exactly. It is
#:    almost certainly not what any caller wants.
PEPTIDE_BOND_SMARTS = '[C:1](=O)[OH].[N:2]>>[C:1](=O)[N:2]'

#: The same condensation, restricted to the peptide backbone.
#:
#: The acid must be an alpha-carboxyl -- its carbon bonded to an sp3 carbon that
#: itself carries a nitrogen, which an Asp/Glu side-chain acid is not -- and the
#: amine must be a non-amide, non-guanidine alpha-amine of a residue that still
#: has a free carboxyl, which a Lys side-chain amine is not. Both constraints are
#: written as recursive SMARTS so that no atom outside the reacting pair appears
#: in the reactant template, and therefore none is deleted from the product.
BACKBONE_PEPTIDE_BOND_SMARTS = (
    '[CX3;$([CX3]([OX2H1])(=[OX1])[CX4][NX3]):1](=[OX1])[OX2H1]'
    '.[NX3;H1,H2;!$([NX3][CX3]=[OX1]);!$([NX3]C=N);'
    '$([NX3][CX4][CX3](=[OX1])[OX2H1]):2]'
    '>>[C:1](=O)[N:2]'
)


def assemble_peptide(residue_list: Union[List[str], str], input_type: int = 0,
                     backbone_only: bool = True) -> Optional["Chem.Mol"]:
    """
    Assembles a peptide from amino acids given N to C.

    Each residue SMILES must have free N and C termini, e.g. ``N[C@@H](R)C(=O)O``.

    Args:
        residue_list (Union[List[str], str]): A list of SMILES strings, or a
            string of 3-letter codes separated by hyphens (e.g. "Ala-Glu-Asp-Gly").
        input_type (int): 0 for a SMILES list (default), 1 for a 3-letter code
            string.
        backbone_only (bool): If True (the default), condense with
            :data:`BACKBONE_PEPTIDE_BOND_SMARTS`, which can only form
            alpha-amine/alpha-carboxyl bonds, so the product is always the
            linear peptide of the requested sequence. Each coupling step is
            checked to have exactly one possible product; if it ever had more,
            a :exc:`RuntimeError` is raised rather than the first one guessed.
            If False, use the legacy :data:`PEPTIDE_BOND_SMARTS`, which is
            **not regiospecific**: it may condense through an Asp/Glu
            side-chain carboxyl or a Lys side-chain amine and return a
            *branched* isomer -- same formula, same amide count, wrong
            molecule -- picking the first of several products without saying
            so. It is kept only to reproduce output generated before this
            default changed, and is almost certainly not what you want.

    Returns:
        Optional[Chem.Mol]: An RDKit Mol of the assembled peptide, or None if the
            input was empty.

    Raises:
        ValueError: If RDKit is not installed, a SMILES cannot be parsed, the
            3-letter code is unknown, or ``input_type`` is invalid.
        TypeError: If the input does not match ``input_type``.
        RuntimeError: If peptide bond formation fails, or if a backbone-only
            coupling step is ambiguous (more than one distinct product).
    """
    if Chem is None:
        raise ValueError("RDKit is not installed. Cannot assemble peptide.")
    if not residue_list:
        return None

    if input_type == 1:
        if not isinstance(residue_list, str):
            raise TypeError("For input_type=1, residue_list must be a string of 3-letter codes.")
        three_letter_codes = residue_list.split("-")
        residue_smiles_list = [get_smiles_from_3L(aa_code) for aa_code in three_letter_codes]
    elif input_type == 0:
        if not isinstance(residue_list, list):
            raise TypeError("For input_type=0, residue_list must be a list of SMILES strings.")
        residue_smiles_list = residue_list
    else:
        raise ValueError("Invalid input_type. Must be 0 (SMILES list) or 1 (3-letter code string).")

    peptide_bond_reaction = AllChem.ReactionFromSmarts(
        BACKBONE_PEPTIDE_BOND_SMARTS if backbone_only else PEPTIDE_BOND_SMARTS)

    mols = []
    for i, smi in enumerate(residue_smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Could not parse SMILES for residue {i+1}: {smi}")
        Chem.SanitizeMol(mol)
        mols.append(mol)

    peptide_mol = mols[0]

    for i in range(1, len(mols)):
        current_amino_acid = mols[i]
        products = peptide_bond_reaction.RunReactants((peptide_mol, current_amino_acid))

        if not products or not products[0]:
            raise RuntimeError(
                f"Peptide bond formation failed between residue {i} (0-indexed) and {i+1}. "
                f"SMILES of peptide_mol: {Chem.MolToSmiles(peptide_mol)} "
                f"SMILES of current_amino_acid: {Chem.MolToSmiles(current_amino_acid)}"
            )
        if backbone_only:
            # The backbone pattern must identify a unique acid/amine pair at
            # every step: the growing chain has exactly one free alpha-carboxyl
            # and the incoming residue exactly one free alpha-amine. If that
            # ever stops holding, taking products[0][0] would be a silent guess,
            # so fail loudly instead.
            distinct = {}
            for product_set in products:
                candidate = product_set[0]
                try:
                    Chem.SanitizeMol(candidate)
                except Exception:  # pragma: no cover - malformed product
                    continue
                distinct.setdefault(Chem.MolToSmiles(candidate), candidate)
            if len(distinct) != 1:
                raise RuntimeError(
                    f"Ambiguous backbone coupling between residue {i} (0-indexed) and "
                    f"{i+1}: {len(distinct)} distinct products "
                    f"{sorted(distinct)}. Refusing to guess which one is the peptide."
                )
            new_peptide_mol = next(iter(distinct.values()))
        else:
            new_peptide_mol = products[0][0]
            Chem.SanitizeMol(new_peptide_mol)
        peptide_mol = new_peptide_mol

    Chem.SanitizeMol(peptide_mol)
    return peptide_mol
