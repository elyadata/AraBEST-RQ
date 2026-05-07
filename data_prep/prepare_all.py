"""
==============================================================================
Arabic SSL Dataset Preparation Pipeline

This script automates the preparation and combination of multiple Arabic speech
datasets for use in training ASR and SSL models. The pipeline processes datasets,
splits them into manageable segments, and creates CSV manifests, ready for model
training and evaluation.

Note: This pipeline may take several hours depending on the size of the datasets
and the hardware resources available.

To run this pipeline: run the following command in the parent directory:
`python -m data_prep.prepare_all data_prep/config.yaml`

Author:
-------
Haroun Elleuch, 2024
==============================================================================
"""

from glob import glob
from logging import getLogger
from os import PathLike
from os.path import join
from typing import Dict, List, Union

import pandas as pd
from hyperpyyaml import load_hyperpyyaml
from numpy import ceil
from pandas import DataFrame, Series, concat
from tqdm import tqdm

from data_prep import DEFAULT_SAMPLE_RATE
from data_prep.utils.parsing import convert_duration, data_frame_to_csv

logger = getLogger(__name__)


def load_config(config_file: Union[str, PathLike]) -> Dict:
    """
    Load the configuration from a YAML file and return it as a dictionary.

    Args:
        config_file (Union[str, PathLike]): The path to the YAML configuration file.

    Returns:
        Dict: A dictionary containing the configuration data loaded from the YAML file.
    """

    logger.info(f"Loading configuration from {config_file}...")

    with open(config_file, 'r') as file:
        return load_hyperpyyaml(file)


def prepare_all_datasets(config: Dict) -> None:
    """
    Dynamically prepare all datasets defined in the YAML configuration.

    Parameters:
        config (Dict): Config file contents loaded as a dict.
    """

    # Iterate over all datasets defined in the configuration
    datasets = config.get("datasets", {})

    for dataset_name, dataset_config in datasets.items():
        if dataset_config["skip"]:
            logger.info(f"Skipping dataset: {dataset_name}")
        else:
            logger.info(f"Preparing dataset: {dataset_name}")
            prepare_function = dataset_config["function"]
            params = dataset_config.get("params", {})
            logger.info(f"Calling function {prepare_function.__name__} with params: {params}")
            prepare_function(**params)

    logger.info("All dataset preparations completed!")


def process_segments(row: Series, max_segment_duration: float, sampling_rate: int, split_segments: bool) -> List[Dict]:
    """
    Split a long audio segment into smaller chunks of the desired duration or trim it to a specified maximum duration.

    If `split_segments` is True, the function will split the segment into multiple smaller parts based on the `max_segment_duration`.
    If `split_segments` is False, the function will trim the segment to the desired maximum duration.

    Args:
        row (Series): A row of the DataFrame representing a segment with at least 'duration', 'start', 'end', and 'ID' columns.
        max_segment_duration (float): The maximum duration (in seconds) for each split segment.
        sampling_rate (int): The sampling rate of the audio files in Hz, used to convert between time and samples.
        split_segments (bool): Whether to split the segment into multiple chunks or trim it to the maximum duration.

    Returns:
        List[Dict]: A list of records containing the new segments, either split or trimmed.
    """
    splits = []
    duration = row['duration']
    start = row['start']
    end = row['end']
    segment_id = row['ID']

    if split_segments:
        # Split into smaller segments if split_segments is True
        num_splits = int(ceil(duration / max_segment_duration))

        for i in range(num_splits):
            new_start = start + i * max_segment_duration * sampling_rate
            new_end = min(start + (i + 1) * max_segment_duration * sampling_rate, end)
            new_duration = (new_end - new_start) / sampling_rate

            new_segment = row.to_dict()
            new_segment['ID'] = f"{segment_id}_split_{i + 1}"
            new_segment['start'] = new_start
            new_segment['end'] = new_end
            new_segment['duration'] = new_duration

            splits.append(new_segment)
    else:
        # Trim to the max duration if split_segments is False
        new_start = start
        new_end = min(start + max_segment_duration * sampling_rate, end)
        new_duration = (new_end - new_start) / sampling_rate

        new_segment = row.to_dict()
        new_segment['ID'] = f"{segment_id}_trimmed"
        new_segment['start'] = new_start
        new_segment['end'] = new_end
        new_segment['duration'] = new_duration

        splits.append(new_segment)

    return splits


def get_manifest_differences(original_df: DataFrame, updated_df: DataFrame) -> None:
    """
    Print the differences in the manifest before and after processing.

    Args:
        original_df (pd.DataFrame): The original DataFrame before processing.
        updated_df (pd.DataFrame): The updated DataFrame after processing.
    """
    original_segment_count = len(original_df)
    updated_segment_count = len(updated_df)

    original_average_duration = original_df['duration'].mean()
    updated_average_duration = updated_df['duration'].mean()

    original_total_duration = convert_duration(original_df['duration'].sum())
    updated_total_duration = convert_duration(updated_df['duration'].sum())

    logger.info("Manifest Differences:")
    logger.info(f"Number of segments - Original: {original_segment_count}, Updated: {updated_segment_count}")
    logger.info(
        f"Average segment duration (seconds) - Original: {original_average_duration:.3f}, Updated: {updated_average_duration:.3f}")
    logger.info(
        f"Total duration - Original: {original_total_duration}, Updated: {updated_total_duration}")


def process_manifest(
        manifest_data: DataFrame,
        max_segment_duration: float,
        min_segment_duration: float,
        split_segments: bool,
        sampling_rate: int
) -> DataFrame:
    """
    Process the CSV manifest to split long audio segments and save the updated manifest.

    Args:
        manifest_data (DataFrame): Dataset loaded in a DataFrame to be processed.
        max_segment_duration (float): Maximum duration of segments before splitting.
        min_segment_duration (float): Minimum duration of segments after splitting.
        split_segments (bool): Whether to split the segment into multiple chunks or trim it to the maximum duration.
        sampling_rate (int): Sampling rate of the audio files.
    """
    long_segments = manifest_data[manifest_data['duration'] > max_segment_duration]

    tqdm.pandas(desc="Processing segments")

    split_segments = long_segments.progress_apply(
        process_segments,
        axis=1,
        max_segment_duration=max_segment_duration,
        split_segments=split_segments,
        sampling_rate=sampling_rate
    )

    split_segments_flat = [segment for sublist in split_segments for segment in sublist]
    split_df = DataFrame(split_segments_flat)

    df_filtered = manifest_data[manifest_data['duration'] <= max_segment_duration]
    df_final = concat([df_filtered, split_df], ignore_index=True)

    # Removing short segments
    df_final = df_final[df_final['duration'] >= min_segment_duration]

    # Some manifests might have some duplicate row introduced during preparation.
    df_final = df_final.drop_duplicates()

    get_manifest_differences(original_df=manifest_data, updated_df=df_final)

    return df_final


def combine_manifests(
        manifest_path: Union[str, PathLike],
        split: str,
        force_keep_dialects: bool,
        manifest_with_dialect_tag_path: Union[str, PathLike] = "",
        use_dialect_manifest: bool = False
) -> pd.DataFrame:
    """
    Combine multiple dataset manifests into a single DataFrame for a given split
    (e.g., "train", "dev", or "test"). Each row in the resulting DataFrame includes
    a `dataset` column to identify the source dataset.

    Behavior:
    - Reads all CSVs matching `*_{split}.csv` inside `manifest_path`.
    - Optionally replaces training manifests with dialect-tagged versions if
      `use_dialect_manifest=True` and a dialect-tagged CSV exists in
      `manifest_with_dialect_tag_path`.
    - Concatenates all CSVs into one DataFrame and removes columns that contain
      missing values, unless `force_keep_dialects=True` and the column is `dialect`.
    - If `force_keep_dialects=True`, the `dialect` column is preserved even if
      incomplete (a warning is logged with the number of missing values).
    - Saves a backup of the combined DataFrame as `<manifest_path>/<split>_raw.csv`.

    Parameters
    ----------
    manifest_path : str or PathLike
        Directory containing the prepared manifest CSVs.
    split : str
        Dataset split to combine ("train", "dev", or "test").
    force_keep_dialects : bool
        If True, keep the `dialect` column even if it contains missing values.
        Otherwise, columns with missing values are dropped.
    manifest_with_dialect_tag_path : str or PathLike, optional
        Directory containing dialect-tagged versions of the manifests. Used only if
        `use_dialect_manifest=True`.
    use_dialect_manifest : bool, optional
        If True and `split == "train"`, replaces manifests with dialect-tagged versions
        when available in `manifest_with_dialect_tag_path`.

    Returns
    -------
    pd.DataFrame
        Combined manifest DataFrame with a `dataset` column and cleaned columns.
    """

    csvs = glob(join(manifest_path, f"*_{split}.csv"))
    csvs_with_dialect_tag = glob(join(manifest_with_dialect_tag_path, "**", "manifest.csv"), recursive=True)

    if use_dialect_manifest and split == "train":
        dialect_map = {}
        for dialect_csv in csvs_with_dialect_tag:
            dataset_name = dialect_csv.split('/')[-2]
            dialect_map[dataset_name] = dialect_csv

        logger.info(f"List of datasets with automatically tagged manifests: {dialect_map}")
        replaced_csvs = []
        for csv_file in csvs:
            dataset_name = csv_file.split('/')[-1].replace(f"_{split}.csv", "")
            if dataset_name in dialect_map:
                logger.info(
                    f"Replacing {dataset_name} manifest with dialect-tagged version: {dialect_map[dataset_name]}"
                )
                replaced_csvs.append(dialect_map[dataset_name])
            else:
                replaced_csvs.append(csv_file)
        csvs = replaced_csvs

    if not csvs:
        logger.error(f"No CSV files found for split '{split}' in {manifest_path}.")
        raise FileNotFoundError(f"No CSV files found for split '{split}' in {manifest_path}.")

    df_list = []
    for csv_file in csvs:
        logger.info(f"Reading CSV file: {csv_file}")
        dataset_name = csv_file.split('/')[-1].replace(f"_{split}.csv", "")
        df = pd.read_csv(csv_file, dtype={"ID": str, "wav": str, "duration": float, "start": int, "end": int})
        df['dataset'] = dataset_name
        df_list.append(df)

    combined_df = pd.concat(df_list, ignore_index=True)

    columns_with_na = combined_df.columns[combined_df.isna().any()].tolist()

    if force_keep_dialects:
        logger.info("Keeping dialect column.")
        columns_with_na = [col for col in columns_with_na if col != "dialect"]
        na_count = combined_df["dialect"].isna().sum()
        if na_count > 0:
            logger.warning(f"The dialect column has {na_count} N/A values.")

            missing_counts = (
                combined_df[combined_df["dialect"].isna()]
                .groupby("dataset")
                .size()
                .to_dict()
            )

            logger.warning("Breakdown of missing dialect tags by dataset:")
            for ds, count in missing_counts.items():
                logger.warning(f"  - {ds}: {count} missing")

    if columns_with_na:
        for col in columns_with_na:
            na_count = combined_df[col].isna().sum()
            logger.info(f"Removing column '{col}' with {na_count} N/A values.")
        combined_df.drop(columns=columns_with_na, inplace=True)

    backup_path = join(manifest_path, f"{split}_raw.csv")
    logger.info(f"Saving a backup CSV manifest at {backup_path}")
    data_frame_to_csv(df=combined_df, manifest_path=backup_path)

    return combined_df


def main(config_file: Union[str, PathLike]):
    """
    Main function to prepare, combine, and process datasets based on a configuration file.

    This function performs the following steps:
    1. Loads the configuration settings from the provided YAML config file.
    2. Prepares all datasets by invoking the appropriate dataset preparation functions.
    3. Combines individual dataset manifests for "train", "dev", and "test" splits.
    4. Processes each manifest by cleaning the data and ensuring that segments meet the specified duration criteria.
    5. Saves the processed manifests as CSV files in the specified `manifest_path`.

    Args:
        config_file (Union[str, PathLike]): The path to the YAML configuration file containing dataset paths,
                                              manifest paths, and other processing parameters.

    Returns:
        None: This function does not return anything. It directly manipulates the dataset and writes output to disk.
    """
    config = load_config(config_file)
    manifest_path = config.get("manifest_path", "../manifests")
    force_keep_dialects = config.get("force_keep_dialects", False)
    use_dialect_manifest = config.get("use_dialect_manifest", False)

    logger.info("Preparing all datasets. This may take several hours...")
    prepare_all_datasets(config)

    for split in ["train", "dev", "test"]:
        logger.info(f"Combining all {split} manifests...")

        split_data = combine_manifests(
            manifest_path=manifest_path,
            split=split,
            force_keep_dialects=force_keep_dialects,
            manifest_with_dialect_tag_path=config.get("manifest_with_dialect_tag_path", ""),
            use_dialect_manifest=use_dialect_manifest
        )
        split_data = process_manifest(  # Clean data
            manifest_data=split_data,
            max_segment_duration=config["max_segment_duration"],
            min_segment_duration=config["min_segment_duration"],
            split_segments=config["split_segments"],
            sampling_rate=DEFAULT_SAMPLE_RATE
        )

        split_csv = join(manifest_path, f"{split}.csv")
        if split == "train" and use_dialect_manifest:
            split_csv = join(manifest_path, f"{split}_with_dialect_tags.csv")

            logger.info("Computing dialect ratios for Random Weighted Sampler balanced training...")
            from data_prep.utils.data_balancing import compute_dataset_ratios
            split_data = compute_dataset_ratios(
                dataset=split_data,
                dialect_ratios_file=join(manifest_path, "dialect_ratios.json"),
                mode="duration"
            )

        data_frame_to_csv(df=split_data, manifest_path=split_csv)
        logger.info(f"{split} CSV manifest saved at: {split_csv}")

    logger.info("Your combined dataset is ready !")


# TODO: Document and integrate the dialect identification step for the dataset:
# E.g.: Instead of dropping the dialect column, perform ADI for columns where the dialect is N/A or not country-level
# Note: This will need to implement a strategy to resume from raw checkpoint CSVs.
if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Prepare all datasets for Arabic SSL Project.")
    parser.add_argument(
        "config",
        type=str,
        help="Path to the YAML configuration file"
    )
    args = parser.parse_args()

    main(config_file=args.config)
