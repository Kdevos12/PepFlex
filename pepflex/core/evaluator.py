# -*- coding: utf-8 -*-

"""
The evaluation pipeline.

``Evaluator`` is entirely agnostic to the kind of individual it evaluates: it
converts a list of individuals into a DataFrame (step E0), applies an ordered
list of ``DataFrame -> DataFrame`` steps, then hands the final frame to a ranker
which returns the ranked individuals and their scores.

Writing the intermediate frames to disk is opt-in: by default the evaluator
writes nothing at all. So is the oracle cache: pass ``cache=`` a
:class:`~pepflex.core.cache.ScoreCache` and the evaluator takes care of its
lifecycle -- per-round statistics in the log, and an optional flush to disk --
while the actual lookups happen inside the scoring step built by
:func:`pepflex.core.scoring.scoring_step`. With no cache argument the evaluator
behaves exactly as it always did, down to the bytes it writes.
"""

import hashlib
import logging
import os
from typing import Callable, List, Optional, Tuple

import pandas as pd

from .cache import ScoreCache
from .individual import Individual

logger = logging.getLogger(__name__)

__all__ = ["Evaluator"]


class Evaluator:
    """
    Manages the evaluation pipeline for a population of individuals.

    It converts individuals to a DataFrame, applies user-defined processing
    steps (En), and ranks them using a specified ranker function. Intermediate
    DataFrames can optionally be saved for logging and debugging.

    Attributes:
        evaluation_pipeline (List[Callable]): The ordered En steps.
        ranker_function (Callable): The final ranking function.
        save_intermediate (bool): Whether intermediate frames are written to disk.
        output_dir (Optional[str]): Directory the frames are written to.
        cache (Optional[ScoreCache]): The oracle cache whose lifecycle this
            evaluator manages, or None (the default) for no caching.
        cache_autosave (bool): Whether the cache is flushed to its file after
            every ``evaluate`` call.
    """

    def __init__(self, evaluation_pipeline: List[Callable[[pd.DataFrame], pd.DataFrame]],
                 ranker_function: Callable[[pd.DataFrame], Tuple[List[Individual], Optional[List[float]]]],
                 save_intermediate: bool = False,
                 output_dir: Optional[str] = None,
                 cache: Optional[ScoreCache] = None,
                 cache_autosave: bool = False):
        """
        Initializes the Evaluator with a pipeline of evaluation steps and a ranker.

        Args:
            evaluation_pipeline (List[Callable[[pd.DataFrame], pd.DataFrame]]):
                A list of functions (En steps). Each function takes a DataFrame
                and returns a DataFrame. These functions define the sequence of
                data processing and feature generation.
            ranker_function (Callable[[pd.DataFrame], Tuple[List[Individual], Optional[List[float]]]]):
                A function that takes the final processed DataFrame and returns a
                tuple: (list of ranked individuals, optional list of their
                scores). This function is responsible for the final
                selection/ordering of individuals.
            save_intermediate (bool): If True, every intermediate DataFrame is
                written as a CSV file. Defaults to False, which writes nothing
                to disk at all.
            output_dir (Optional[str]): Directory the CSV files are written to
                when ``save_intermediate`` is True. Created if it does not
                exist. Defaults to the current working directory.
            cache (Optional[ScoreCache]): An oracle cache to own. Defaults to
                None, which is the historical behaviour exactly: no caching, no
                extra log lines, nothing written.

                The evaluator does not perform lookups itself -- the scoring
                step does, having been given the same cache object. What the
                evaluator adds is the lifecycle the step cannot provide: it logs
                the hit rate once per round, so the log answers "is this cache
                earning its keep?" without any extra instrumentation, and it
                flushes the cache to disk when asked. Pass the *same* instance
                to :func:`pepflex.core.scoring.scoring_step` and to this
                constructor::

                    cache = ScoreCache(key_function=attribute_key("inchikey"),
                                       oracle_id=oracle_fingerprint(dock),
                                       path="dock_cache.json")
                    evaluator = Evaluator(
                        evaluation_pipeline=[scoring_step(dock, "smiles",
                                                          key_column="inchikey",
                                                          cache=cache)],
                        ranker_function=rank,
                        cache=cache, cache_autosave=True)

            cache_autosave (bool): Flush the cache to its ``path`` after every
                ``evaluate`` call. Defaults to False. True costs one JSON write
                per round and is what makes an interrupted overnight run keep
                the docking scores it already paid for. Ignored, with a warning,
                if the cache has no path.
        """
        self.evaluation_pipeline = evaluation_pipeline
        self.ranker_function = ranker_function
        self.save_intermediate = save_intermediate
        self.output_dir = output_dir
        self.cache = cache
        self.cache_autosave = bool(cache_autosave)
        if self.cache_autosave and (cache is None or not cache.path):
            logger.warning(
                "Evaluator: cache_autosave=True but the cache %s, so nothing "
                "will be written. Pass path= to the ScoreCache.",
                "is None" if cache is None else "has no path")

    def _e0_to_dataframe(self, individuals: List[Individual]) -> pd.DataFrame:
        """
        Converts a list of individuals into the initial DataFrame (E0 step).

        Each row represents one individual, with its full serialized data.

        Args:
            individuals (List[Individual]): The individuals to convert.

        Returns:
            pd.DataFrame: The initial DataFrame for evaluation.
        """
        return pd.DataFrame([i.to_dict() for i in individuals])

    def _save_dataframe(self, df: pd.DataFrame, step_name: str,
                        round_identifier: Optional[str] = None) -> Optional[str]:
        """
        Saves an intermediate DataFrame to a CSV file, if enabled.

        The filename includes the individual count, the feature count, the round
        identifier, the step name and a short content digest. The digest is a
        truncated SHA-256 of the frame's head, so that it is reproducible across
        processes, unlike Python's builtin ``hash``.

        Args:
            df (pd.DataFrame): The DataFrame to save.
            step_name (str): The name of the evaluation step, used in the filename.
            round_identifier (Optional[str]): An identifier for the current round,
                used in the filename.

        Returns:
            Optional[str]: The path written, or None if saving is disabled or failed.
        """
        if not self.save_intermediate:
            return None

        digest = hashlib.sha256(df.head().to_string().encode("utf-8")).hexdigest()[:10]

        filename_parts = [
            "eval_log",
            f"pep_count_{len(df)}",
            f"feat_count_{len(df.columns)}",
        ]
        if round_identifier:
            filename_parts.append(f"round_{round_identifier}")
        filename_parts.append(f"step_{step_name.replace(' ', '_')}")
        filename_parts.append(f"hash_{digest}")
        filename = "_".join(filename_parts) + ".csv"

        try:
            if self.output_dir:
                os.makedirs(self.output_dir, exist_ok=True)
                filename = os.path.join(self.output_dir, filename)
            df_to_save = df.copy()
            if 'smiles_sequence' in df_to_save.columns:
                df_to_save['smiles_sequence'] = df_to_save['smiles_sequence'].apply(str)
            df_to_save.to_csv(filename, index=False)
            logger.debug("Evaluator: DataFrame for step '%s' saved to '%s'", step_name, filename)
            return filename
        except Exception as e:
            logger.error("Evaluator: Error saving DataFrame for step '%s': %s", step_name, e)
            return None

    def evaluate(self, individuals: List[Individual],
                 round_identifier: Optional[str] = None
                 ) -> Tuple[List[Individual], Optional[List[float]]]:
        """
        Executes the evaluation pipeline and returns the ranked individuals.

        Args:
            individuals (List[Individual]): The individuals to evaluate.
            round_identifier (Optional[str]): An identifier for the current round,
                used for logging.

        Returns:
            Tuple[List[Individual], Optional[List[float]]]:
                A tuple containing a list of individuals ranked according to the
                ranker function, and an optional list of scores corresponding to
                the ranked individuals (used for truncation).
        """
        logger.info("Starting Evaluator pipeline on %d individuals.", len(individuals))
        current_df = self._e0_to_dataframe(individuals)
        self._save_dataframe(current_df, "E0_Initial_Conversion", round_identifier)

        for i, step_func in enumerate(self.evaluation_pipeline):
            step_name = getattr(step_func, '__name__', f"En_Step_{i+1}")
            logger.debug("Evaluator: executing evaluation step '%s'.", step_name)
            try:
                current_df = step_func(current_df)
                self._save_dataframe(current_df, step_name, round_identifier)
            except Exception as e:
                logger.error("Evaluator: error in step '%s': %s. Returning empty results.",
                             step_name, e)
                return [], None

        logger.debug("Evaluator: executing ranker function.")
        ranked_individuals, scores = self.ranker_function(current_df)
        logger.info("Evaluator pipeline finished; ranker returned %d individuals.",
                    len(ranked_individuals))
        self._report_cache(round_identifier)
        return ranked_individuals, scores

    # --- Cache lifecycle -----------------------------------------------------

    @property
    def cache_stats(self):
        """
        Returns the owned cache's statistics, or None when there is no cache.

        Returns:
            Optional[CacheStats]: The live counters, so a run script can report
                the hit rate it actually achieved rather than the one it hoped
                for.
        """
        return self.cache.stats if self.cache is not None else None

    def _report_cache(self, round_identifier: Optional[str]) -> None:
        """
        Logs the cache statistics and flushes it, if a cache is owned.

        Args:
            round_identifier (Optional[str]): Identifier used as the log prefix.
        """
        if self.cache is None:
            return
        self.cache.log_stats(context=round_identifier or "Evaluator")
        if self.cache_autosave and self.cache.path:
            try:
                self.cache.flush()
            except Exception as exc:
                # A cache that cannot be written must not take the run down with
                # it: the scores are still in memory and still correct.
                logger.error("Evaluator: could not flush the score cache to "
                             "'%s': %s. The run continues with the in-memory "
                             "cache.", self.cache.path, exc)
