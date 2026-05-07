"""
MGB-2 Dataset Parsing Script
===================================================================

This script parses the MGB-2 (Multi-Genre Broadcast challenge 2) dataset annotations (in XML format for train and dev) and text (for test),
associates them with corresponding WAV files, and generates a manifest for this recipe.

Reference:
----------
For more details, refer to the paper: https://arxiv.org/pdf/1609.05625v3
The dataset is downloadable by following this link: https://arabicspeech.org/resources/mgb2

Important Notes:
----------------
- This script assumes that you have already downloaded the MGB-2 dataset.

Usage:
------
    python -m data_prep.datasets.mgb2 --dataset_path /path/to/dataset --manifest_path /path/to/manifest

Arguments:
----------
  --dataset_path   : Path to the dataset containing audio files
                     (default: dataset/mgb-2)
  --manifest_path  : Directory to save the generated CSV manifest files
                     (default: ./manifests)
  --parse_train    : Whether to parse the train split annotations.
                     (default: False)
  --add_transcripts: Whether to add the transcrtipts. Use this option if training ASR models.
                     (default: False)


Author:
-------
Haroun Elleuch, 2024
"""

from glob import glob
from logging import getLogger
from os import PathLike, makedirs
from os.path import exists, join
from typing import Union

from pandas import DataFrame, merge, read_csv
from tqdm import tqdm

from data_prep import DEFAULT_SAMPLE_RATE
from data_prep.utils.parsing import (data_frame_to_csv, parse_xml,
                                     records_to_csv)
from data_prep.utils.text import clean_dataframe_text_column

logger = getLogger(__name__)


def parse_mgb2_test(
        manifest_file: str,
        wav_directory: str,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        transcripts_file: str | None = None
    ) -> DataFrame:
    """
    Parses an MGB-2 test manifest file into a DataFrame using pandas.

    Args:
        manifest_file (str): Path to the MGB-2 test manifest file.
        wav_directory (str): Path to the directory containing WAV files.
        sample_rate (int): Sampling rate to scale start and end times.
        transcripts_file (str, optional): Path to the transcripts file.


    Returns:
        DataFrame: A DataFrame with columns for segment ID, WAV path, start frame, end frame, duration, and optionally text.
    """
    df = read_csv(
        manifest_file,
        sep=" ",
        header=None,
        names=["ID", "wav", "start", "end"],
        dtype={"ID": str, "wav": str, "start": float, "end": float}
    )

    df["duration"] = df["end"] - df["start"]
    df["wav"] = df["wav"].apply(lambda x: join(wav_directory, f"{x}.wav"))
    df["start"] = (df["start"] * sample_rate).astype(int)
    df["end"] = (df["end"] * sample_rate).astype(int)

    if transcripts_file:
        transcripts = []
        with open(transcripts_file, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(" ", 1)
                if len(parts) == 2:
                    transcripts.append({"ID": parts[0], "transcript": parts[1]})
                else:
                    logger.warning(f"Skipping malformed transcript line: {line.strip()}")

        text_df = DataFrame(transcripts)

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
        logger.info("Cleaning test transcripts...")
        df = clean_dataframe_text_column(df) 
    return df


def prepare_mgb2(
        dataset_path: Union[str, PathLike],
        manifest_path: Union[str, PathLike],
        parse_train: bool = False,
        add_transcripts: bool = False,
) -> None:
    """
    Prepares the MGB-2 dataset by generating manifests for the test, dev, and optionally train splits.

    Args:
        dataset_path (Union[str, PathLike]): Path to the MGB-2 dataset directory.
            This should contain the split subdirectories ('test', 'dev', and optionally 'train').
        manifest_path (Union[str, PathLike]): Path to save the generated manifest files.
        parse_train (bool): Whether to parse the training split. Defaults to False.
            Note: The QASR dataset is a superset of MGB-2 training data, so parsing both may lead to redundancy.

    Raises:
        FileNotFoundError: If the `dataset_path` does not exist.

    Notes:
        - The function processes XML annotations for the 'dev' and 'train' splits and compiles them into CSV manifests.
        - For the 'test' split, a non-overlapping speech segment manifest is parsed.
        - Default sample rate is used for audio files unless explicitly modified in helper functions.
    """
    logger.info("Compiling MGB-2 manifests...")
    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"Manifest path: {manifest_path}")
    logger.info(f"Parse train split: {parse_train}")

    if not exists(dataset_path):
        logger.error(f"Dataset path {dataset_path} does not exist.")
        raise FileNotFoundError(f"Dataset path {dataset_path} does not exist.")

    makedirs(manifest_path, exist_ok=True)

    splits = ["test", "dev"]
    if parse_train:
        logger.info(
            "Train split will be parsed. Reminder: QASR is a superset of MGB-2 train data. You should probably only use one of them")
        splits.append("train")

    for split in splits:
        logger.info(f"Generating {split} manifest...")
        if split in ["dev", "train"]:
            xml_files = glob(join(dataset_path, split, "xml", "utf8", "*.xml"))
            if len(xml_files) == 0:
                raise FileNotFoundError("Could not find XML files.")

            records = []
            for xml_file in tqdm(xml_files, desc="Parsing XML annotations", unit=" file"):
                records.extend(
                    parse_xml(
                        parse_text=add_transcripts,
                        sample_rate=DEFAULT_SAMPLE_RATE,
                        xml_file=xml_file,
                        wav_directory=join(dataset_path, split, "wav")
                    )
                )
            records_to_csv(content=records, manifest_path=join(manifest_path, f"mgb2_{split}.csv"))

        elif split == "test":
            transcripts_file = None
            if add_transcripts:
                transcripts_file = join(dataset_path, split, "text.non_overlap_speech")

            test_data = parse_mgb2_test(
                manifest_file=join(dataset_path, split, "segments.non_overlap_speech"),
                wav_directory=join(dataset_path, split, "wav"),
                sample_rate=DEFAULT_SAMPLE_RATE,
                transcripts_file=transcripts_file
            )   
            data_frame_to_csv(df=test_data, manifest_path=join(manifest_path, f"mgb2_{split}.csv"))

    logger.info("MGB-2 manifest creation complete.")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Process MGB-2 dataset.")
    parser.add_argument('--dataset_path', type=str,
                        default='mgb-2', help='Path to the dataset')
    parser.add_argument('--manifest_path', type=str, default='./manifests',
                        help='Path to save the manifest file')
    parser.add_argument('--parse_train', action='store_true',
                        help='If set, also processes the train split of the dataset.')
    parser.add_argument('--add_transcripts', action='store_true',
                        help='If set, also extracts transcrtipts for ASR model training.')
    args = parser.parse_args()
    prepare_mgb2(
        dataset_path=args.dataset_path,
        manifest_path=args.manifest_path,
        parse_train=args.parse_train,
        add_transcripts=args.add_transcripts)
