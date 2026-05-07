"""
Data preparation for balanced sampling by dialect or language.

Authors
 * Haroun Elleuch, 2025
"""

import json
import logging
from os import makedirs, path
from typing import Literal

from pandas import DataFrame, notna

logger = logging.getLogger(__name__)


def compute_dataset_ratios(
    dataset: DataFrame,
    dialect_ratios_file: str,
    alpha: float = 0.05,
    csv_with_ratios: bool = True,
    mode: Literal["samples", "duration"] = "samples",
) -> DataFrame:
    """
    Compute dialect balancing ratios for a dataset.

    The method implements the ratio calculation described in:
    https://arxiv.org/abs/2205.08180

    Steps:
        1. Validate presence of a `dialect` column.
        2. Report missing dialect values and list all unique dialects.
        3. Depending on `mode`:
            - "samples": Count number of samples per dialect.
            - "duration": Sum the durations per dialect (requires a `duration` column).
        4. Compute ratios using alpha-smoothed weighting.
        5. Save the computed ratios to a JSON file.
        6. Optionally, add a `ratio` column to the dataset.

    Args:
        dataset (pd.DataFrame):
            Input dataset with at least a `dialect` column.
            If `mode="duration"`, a `duration` column is also required.
        dialect_ratios_file (str):
            Path to save the computed ratios as a JSON file.
        alpha (float, default=0.05):
            Exponent used in smoothing the probability distribution
            (smaller values reduce imbalance).
        csv_with_ratios (bool, default=True):
            If True, return the dataset with an extra `ratio` column
            mapping each sample’s dialect to its computed ratio.
        mode ({"samples", "duration"}, default="samples"):
            Determines whether balancing is based on the number of samples
            per dialect or the summed duration per dialect.

    Returns:
        pd.DataFrame:
            A copy of the dataset with a `ratio` column if `csv_with_ratios=True`.
    """
    # Work on a copy to avoid modifying the caller's DataFrame in-place
    dataset = dataset.copy()

    assert mode in ["samples", "duration"], f"Unsupported mode: {mode}. Please choose one of 'samples' or 'duration'."

    if "dialect" not in dataset.columns:
        raise ValueError("Input dataset must contain a 'dialect' column.")

    missing_count = dataset["dialect"].isna().sum()
    if missing_count > 0:
        logger.warning(f"Found {missing_count} rows without a dialect value!")

    unique_dialects = dataset["dialect"].dropna().unique().tolist()
    logger.info(f"Unique dialects found: {unique_dialects}")

    # Count dialect occurrences
    if mode == "duration":
        dialect_counts = dataset.groupby("dialect")["duration"].sum()
        total_samples = dataset["duration"].sum()

    elif mode == "samples":
        dialect_counts = dataset["dialect"].value_counts(dropna=False)
        total_samples = len(dataset)

    # Compute ratios
    ps = (dialect_counts / total_samples).to_dict()
    p_alphas = {d: p**alpha for d, p in ps.items() if notna(d)}
    p_alpha_sum = sum(p_alphas.values())
    ratio_map = {d: (1 / ps[d]) * (p_alphas[d] / p_alpha_sum) for d in p_alphas}

    save_json(content=ratio_map, filename=dialect_ratios_file)

    # --- Logs ---
    logger.info("*" * 40)
    logger.info(f"Total number of samples: {total_samples}")
    logger.info("Dialect statistics:")
    logger.info(f"{'Dialect':<15}{'Count':<10}{'Percent':<12}{'Ratio':<12}")
    logger.info("-" * 40)
    for dialect, count in dialect_counts.items():
        percent = ps.get(dialect, 0) * 100
        ratio = ratio_map.get(dialect, None)
        ratio_str = f"{ratio:.6f}" if ratio is not None else "N/A"
        logger.info(f"{str(dialect):<15}{count:<10}{percent:<11.2f}%{ratio_str:<12}")
    logger.info("*" * 40)

    if csv_with_ratios:
        logger.info("Adding ratios to dataset...")
        dataset["ratio"] = dataset["dialect"].map(ratio_map)

    return dataset


def save_json(content: dict | list | str, filename: str) -> None:
    """Save a data structure to a JSON file."""
    if isinstance(content, str):
        content = json.loads(content)
    create_directory(path.dirname(filename))
    with open(filename, "w") as f:
        json.dump(content, f, indent=2)


def create_directory(directory_path: str) -> str:
    """Creates a directory if it does not exist."""
    if not path.exists(directory_path):
        makedirs(directory_path)
        logger.debug(f"Directory '{directory_path}' created.")
    return directory_path
