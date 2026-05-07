"""
MGB-5 Dataset Parsing Script
===================================================================

This script parses the MGB-5 (Multi-Genre Broadcast challenge 5) dataset annotations,
performs integrity checks on the audio files and generates manifests for this recipe.

Reference:
----------
For more details, refer to the paper: https://ieeexplore.ieee.org/document/9003960
The dataset is downloadable by following this link: https://arabicspeech.org/resources/mgb5

Important Notes:
----------------
- This script assumes that you have already downloaded the MGB-5 dataset.

Usage:
------
    python -m data_prep.datasets.mgb5 --dataset_path /path/to/dataset --manifest_path /path/to/manifest

Arguments:
----------
  --dataset_path   : Path to the dataset containing audio files
                     (default: mgb5)
  --manifest_path  : Directory to save the generated CSV manifest files
                     (default: ./manifests)
  --add_transcripts: Whether to add the transcrtipts. Use this option if training ASR models.
                     (default: False)

Author:
-------
Haroun Elleuch, 2024
"""

from logging import getLogger
from os import PathLike, makedirs
from os.path import exists, join
from typing import Union

from pandas import DataFrame, merge, read_csv

from data_prep import DEFAULT_SAMPLE_RATE, CountryDialect
from data_prep.utils.parsing import data_frame_to_csv, map_wav_file_and_verify
from data_prep.utils.text import clean_dataframe_text_column

logger = getLogger(__name__)
_DIALECT = CountryDialect.MOR


def parse_split_data(
        split_path: Union[str, PathLike],
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        add_transcripts: bool = False
) -> DataFrame:
    """
    Parses segment data from segments file, maps filenames to .wav paths,
    verifies file existence, and computes segment duration and start/end times.

    Args:
        split_path (str or PathLike): Path to the dataset directory containing subdirectories for each annotator.
        sample_rate (int): The sample rate to apply for converting start and end times to sample indices. Default is 16,000.
        add_transcripts (bool): Whether to add the transcrtipts. Use this option if training ASR models.

    Returns:
        DataFrame: A DataFrame containing columns 'ID', 'filename', 'start', 'end', 'duration', 'wav'
                      (where 'wav' is the full path to the corresponding audio file).

    Raises:
        FileNotFoundError: If any of the audio files (wav) do not exist.
    """
    # Read and combine CSV files from all annotators
    df = read_csv(
        join(split_path, f"{str(split_path).split('/')[-1]}.segments.utf8"),
        sep="\s+",  # There are some duplicated spaces in the files.
        header=None,
        names=["ID", "filename", "start", "end"],  # Define column names
        dtype={"ID": str, "filename": str, "start": float, "end": float}
    )

    df["duration"] = (df["end"] - df["start"]).astype(float)
    df["start"] = (df["start"] * sample_rate).astype(int)
    df["end"] = (df["end"] * sample_rate).astype(int)
    df["wav"] = df["filename"].apply(lambda x: map_wav_file_and_verify(filename=x, wav_path=join(split_path, "wav")))
    df["dialect"] = _DIALECT
    df = df.drop('filename', axis=1)
    
    if add_transcripts:
        transcripts = []
        with open(join(split_path, f"{str(split_path).split('/')[-1]}.txt.utf8"), encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(" ", 1)
                if len(parts) == 2:
                    transcripts.append({"ID": parts[0], "transcript": parts[1]})
                else:
                    logger.warning(f"Skipping malformed transcript line: {line.strip()}")

        text_df = DataFrame(transcripts)
        logger.info("Cleaning transcripts...")
        text_df = clean_dataframe_text_column(text_df)

        merged_df = merge(df, text_df, on="ID", how="outer", indicator=True)

        missing_text = merged_df[merged_df["_merge"] == "left_only"]
        missing_segments = merged_df[merged_df["_merge"] == "right_only"]

        if not missing_text.empty:
            logger.warning(f"{len(missing_text)} segments found without matching text:")
            logger.debug(missing_text[["ID"]].head())

        if not missing_segments.empty:
            logger.warning(f"{len(missing_segments)} text entries without matching segments:")
            logger.debug(missing_segments[["ID"]].head())

        df = merged_df[merged_df["_merge"] == "both"].drop(columns=["_merge"])
    
    return df


def prepare_mgb5(
    dataset_path: Union[str, PathLike],
    manifest_path: Union[str, PathLike],
    add_transcripts: bool = False
) -> None:
    """
    Prepares MGB-5 dataset manifests by processing the train, dev, and test splits and saving them as CSV files.

    Args:
        dataset_path (Union[str, PathLike]): Path to the root directory of the MGB-5 dataset.
        manifest_path (Union[str, PathLike]): Path to the directory where the generated manifests (CSV files) will be saved.
        add_transcripts (bool): Whether to add the transcrtipts. Use this option if training ASR models.

    Raises:
        FileNotFoundError: If the provided dataset path does not exist.
    """
    logger.info("Compiling MGB-5 manifests...")
    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"Manifest path: {manifest_path}")

    if not exists(dataset_path):
        logger.error(f"Dataset path {dataset_path} does not exist.")
        raise FileNotFoundError(f"Dataset path {dataset_path} does not exist.")

    makedirs(manifest_path, exist_ok=True)

    for split in ["train", "dev", "test"]:
        logger.info(f"Generating {split} manifest...")
        split_path = join(dataset_path, split)
        csv_file = join(manifest_path, f"mgb5_{split}.csv")
        split_data = parse_split_data(
            split_path=split_path,
            sample_rate=DEFAULT_SAMPLE_RATE,
            add_transcripts=add_transcripts
        )
        data_frame_to_csv(df=split_data, manifest_path=csv_file)

    logger.info("MGB-5 manifest creation complete.")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Process MGB-5 dataset.")
    parser.add_argument('--dataset_path', type=str,
                        default='mgb5', help='Path to the dataset')
    parser.add_argument('--manifest_path', type=str, default='./manifests', help='Path to save the manifest file')
    parser.add_argument('--add_transcripts', action='store_true',
                        help='If set, also extracts transcrtipts for ASR model training.')
    args = parser.parse_args()
    prepare_mgb5(dataset_path=args.dataset_path, manifest_path=args.manifest_path, add_transcripts=args.add_transcripts)
