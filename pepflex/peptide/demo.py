# -*- coding: utf-8 -*-

"""
Demonstration helpers.

These functions are not part of the framework proper: they are the worked
examples used by the documentation and the test suite to show how a custom
mutation rule, an evaluator step and a ranker are written. They are kept
because the public API has always exported them.
"""

import logging
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from .peptide import Peptide
from .residues import get_3L_from_smiles

logger = logging.getLogger(__name__)

__all__ = ["custom_reverse_segment", "add_length_feature", "add_dummy_score_feature",
           "filter_by_length_in_df", "rank_by_dummy_score_and_reconstruct"]


def custom_reverse_segment(smiles_list: List[str], start_idx: int = 0,
                           end_idx: Optional[int] = None) -> List[str]:
    """
    Custom mutation rule: reverses a segment of the peptide.

    Illustrates how a user defines their own mutation logic: the function takes a
    list of SMILES plus parameters and returns a new list of SMILES.

    Args:
        smiles_list (List[str]): The SMILES sequence of the peptide.
        start_idx (int): The starting index of the segment to reverse.
        end_idx (Optional[int]): The ending index, exclusive. Defaults to the end
            of the list.

    Returns:
        List[str]: The sequence with the specified segment reversed, or unchanged
            if the sequence is empty or the segment is invalid.
    """
    if not smiles_list:
        logger.warning("Custom mutation: empty sequence, no inversion.")
        return smiles_list

    if end_idx is None:
        end_idx = len(smiles_list)

    start_idx = max(0, start_idx)
    end_idx = min(len(smiles_list), end_idx)
    if start_idx >= end_idx:
        logger.warning("Custom mutation: invalid segment for inversion (start >= end).")
        return smiles_list

    segment_to_reverse = smiles_list[start_idx:end_idx]
    reversed_segment = segment_to_reverse[::-1]

    mutated_list = list(smiles_list)
    mutated_list[start_idx:end_idx] = reversed_segment

    try:
        original_segment_3L = '-'.join([get_3L_from_smiles(s) for s in segment_to_reverse])
        reversed_segment_3L = '-'.join([get_3L_from_smiles(s) for s in reversed_segment])
        logger.debug("Custom mutation 'reverse_segment': '%s' inverted to '%s' (indices %d-%d).",
                     original_segment_3L, reversed_segment_3L, start_idx, end_idx - 1)
    except ValueError:
        logger.debug("Custom mutation 'reverse_segment': unrecognized segment "
                     "(indices %d-%d) inverted.", start_idx, end_idx - 1)

    return mutated_list


def add_length_feature(df: pd.DataFrame) -> pd.DataFrame:
    """
    Evaluator pipeline step: adds a 'length' column from the sequence length.

    Args:
        df (pd.DataFrame): The input DataFrame.

    Returns:
        pd.DataFrame: The DataFrame with the 'length' column added.
    """
    df['length'] = df['smiles_sequence'].apply(len)
    logger.debug("Evaluator step: added 'length' feature.")
    return df


def add_dummy_score_feature(df: pd.DataFrame,
                            rng: Optional[np.random.Generator] = None) -> pd.DataFrame:
    """
    Evaluator pipeline step: adds a random 'dummy_score' column for demonstration.

    Simulates scoring from peptide properties or an external model.

    .. warning::

       **Seed this step, or your run is not reproducible.** With ``rng`` left at
       None this function draws from the *global* ``numpy.random`` state, which
       no amount of seeding elsewhere controls: a user who passes a seeded
       generator to ``RoundProcessor``, to ``PeptideMutator`` and to every
       operator, and then copies this step out of the README, still gets a
       different ranking on every run, because the scores this step invents are
       what the ranker sorts on. Pass a generator::

           rng = np.random.default_rng(20261226)
           pipeline = [add_length_feature,
                       lambda df: add_dummy_score_feature(df, rng=rng)]

       The default is kept as the global state only so that existing code and
       the published examples keep working unchanged.

    Args:
        df (pd.DataFrame): The input DataFrame.
        rng (Optional[numpy.random.Generator]): The generator the scores are
            drawn from. Defaults to None, which uses the global
            ``numpy.random`` state and is therefore not reproducible.

    Returns:
        pd.DataFrame: The DataFrame with the 'dummy_score' column added. An
            existing 'dummy_score' column is left untouched.
    """
    if 'dummy_score' not in df.columns:
        if rng is None:
            df['dummy_score'] = np.random.rand(len(df))
        else:
            df['dummy_score'] = rng.random(len(df))
    logger.debug("Evaluator step: added 'dummy_score' feature.")
    return df


def filter_by_length_in_df(df: pd.DataFrame, min_len: int = 7) -> pd.DataFrame:
    """
    Evaluator pipeline step: keeps only peptides at or above a minimum length.

    Args:
        df (pd.DataFrame): The input DataFrame.
        min_len (int): The minimum length to keep. Defaults to 7.

    Returns:
        pd.DataFrame: The filtered DataFrame.
    """
    initial_count = len(df)
    filtered_df = df[df['length'] >= min_len].copy()
    logger.debug("Evaluator step: filtered by length (min %d). Kept %d/%d peptides.",
                 min_len, len(filtered_df), initial_count)
    return filtered_df


def rank_by_dummy_score_and_reconstruct(df: pd.DataFrame, n_to_keep: int = 20
                                        ) -> Tuple[List[Peptide], Optional[List[float]]]:
    """
    Ranker function: ranks peptides by 'dummy_score' and rebuilds Peptide objects.

    Args:
        df (pd.DataFrame): The final processed DataFrame from the pipeline.
        n_to_keep (int): The number of top peptides to return. Defaults to 20.

    Returns:
        Tuple[List[Peptide], Optional[List[float]]]: The peptides ranked by score
            and their scores, or every peptide with no scores if the
            'dummy_score' column is missing.
    """
    if 'dummy_score' not in df.columns:
        logger.warning("Ranker: 'dummy_score' column not found. Cannot rank. "
                       "Returning all peptides with no scores.")
        reconstructed_peptides = [Peptide.from_dict(row.to_dict()) for _, row in df.iterrows()]
        return reconstructed_peptides, None

    df_sorted = df.sort_values(by='dummy_score', ascending=False)
    df_top_n = df_sorted.head(n_to_keep)

    ranked_peptides = [Peptide.from_dict(row.to_dict()) for _, row in df_top_n.iterrows()]
    scores = df_top_n['dummy_score'].tolist()

    logger.debug("Ranker: ranked by dummy score. Returning top %d peptides.",
                 len(ranked_peptides))
    return ranked_peptides, scores
