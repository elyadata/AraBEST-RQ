"""
Arabic Speech Commands Dataset Segment Compilation and Manifest Creation Script
===================================================================
This script processes audio data from the Arabic Speech Commands dataset by:
  - Parsing official CSV files.
  - Extracting statistics from WAV files in the dataset.
  - Generating CSV manifest files with segment.

Reference:
---------
For more details, refer to the paper: https://doi.org/10.1016/j.engappai.2021.104267

Important Notes:
----------------
- This script assumes that you have already downloaded the dataset.
- It can be downloaded from Kaggle by following this link: https://www.kaggle.com/datasets/abdulkaderghandoura/arabic-speech-commands-dataset/data

Usage:
------
Run the script from the command line:
    python -m data_prep.datasets.arabic_speech_commands --dataset_path /path/to/dataset --manifest_path /path/to/manifest

Alternatively, you can import the `prepare_arabic_speech_commands` function into your Python script:
    from arabic_speech_commands import prepare_arabic_speech_commands
    prepare_arabic_speech_commands(dataset_path="/path/to/dataset", manifest_path="/path/to/manifest")

Arguments:
----------
  --dataset_path   : Path to the dataset containing audio files
                     (default: arabic-speech-commands-dataset)
  --manifest_path  : Directory to save the generated CSV manifest files
                     (default: ./manifests)

Author:
-------
Haroun Elleuch, 2024

"""
from logging import getLogger
from os import PathLike, makedirs
from os.path import exists, join
from typing import Union

import pandas as pd

from data_prep import RegionDialect
from data_prep.utils.parsing import compile_records_from_file_list, records_to_csv

logger = getLogger(__name__)

_DIALECT = RegionDialect.MSA


def prepare_arabic_speech_commands(dataset_path: Union[str, PathLike], manifest_path: Union[str, PathLike]) -> None:
    """
    Prepares the CSV manifest files for the Arabic Speech Commands dataset by processing the training,
    testing, and validation CSV files, compiling segment information, and saving them in the specified
    manifest directory.

    Args:
        dataset_path (Union[str, PathLike]): Path to the directory containing the dataset.
        manifest_path (Union[str, PathLike]): Path to the directory where the manifest CSV files will be saved.

    Raises:
        FileNotFoundError: If the dataset path does not exist.
    """
    logger.info("Compiling Arabic Speech Commands manifests...")
    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"Manifest path: {manifest_path}")

    if not exists(dataset_path):
        logger.error(f"Dataset path {dataset_path} does not exist.")
        raise FileNotFoundError(f"Dataset path {dataset_path} does not exist.")

    makedirs(manifest_path, exist_ok=True)

    for split in ["train", "test", "val"]:
        logger.info(f"Generating {split} manifest...")
        df = pd.read_csv(join(dataset_path, f"{split}.csv"))
        files = list(df.file)

        split_records = compile_records_from_file_list(files=files, dataset_path=dataset_path, dialect=_DIALECT)
        csv_name = f"arabic_speech_commands_{split}.csv"
        if split == "val":
            csv_name = "arabic_speech_commands_dev.csv"

        records_to_csv(manifest_path=join(manifest_path, csv_name), content=split_records)

    logger.info("Arabic Speech Commands manifests creation complete.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess Arabic Speech Commands dataset.")
    parser.add_argument('--dataset_path', type=str,
                        default='arabic-speech-commands-dataset',
                        help='Path to the dataset')
    parser.add_argument('--manifest_path', type=str,
                        default='./manifests', help='Path to save the manifest file')
    args = parser.parse_args()

    prepare_arabic_speech_commands(args.dataset_path, args.manifest_path)
