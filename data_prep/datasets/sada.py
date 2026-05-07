"""
SADA (Saudi Audio Dataset for Arabic) Manifest Creation Script
=======================================
This script processes the SADA dataset by:
  - Reading CSV files containing audio segment information.
  - Extracting and cleaning relevant columns.
  - Generating CSV manifest files for training, validation, and test splits.

Reference:
---------
For more details, refer to the paper: https://ieeexplore.ieee.org/abstract/document/10446243
The dataset is available on Kaggle: https://www.kaggle.com/datasets/sdaiancai/sada2022

Important Notes:
----------------
- This script assumes that you have already downloaded the SADA dataset.
- The dataset should include CSV files for 'train', 'valid', and 'test' splits.

Usage:
------
Run the script from the command line:
    python -m data_prep.datasets.sada --dataset_path /path/to/dataset --manifest_path /path/to/manifest

Alternatively, you can import the `prepare_sada` function into your Python script:
    from sada import prepare_sada
    prepare_sada(dataset_path="/path/to/dataset", manifest_path="/path/to/manifest")

Arguments:
----------
  --dataset_path   : Path to the dataset containing CSV files
                     (default: SADA)
  --manifest_path  : Directory to save the generated CSV manifest files
                     (default: ./manifests)
  --add_transcripts: Whether to include transcript data in the manifest
                     (default: False)

Author:
-------
Haroun Elleuch, 2024
"""

from logging import getLogger
from os import PathLike, makedirs
from os.path import exists, join
from typing import Union

from pandas import DataFrame, read_csv

from data_prep import DEFAULT_SAMPLE_RATE, RegionDialect, CountryDialect
from data_prep.utils.parsing import data_frame_to_csv
from data_prep.utils.text import clean_dataframe_text_column

logger = getLogger(__name__)


def map_dialect_to_category(dialect: str) -> str:
    """
    Maps a given dialect to a category: other, SAU, MSA, None, LEV.

    Args:
        dialect (str): The name of the dialect.

    Returns:
        str: The mapped category.
    """
    mapping = {
        'ModernStandardArabic': RegionDialect.MSA,
        'Najdi': CountryDialect.KSA,
        'Hijazi': CountryDialect.KSA,
        'Khaliji': CountryDialect.KSA,
        'Levantine': RegionDialect.LEV,
        'Egyptian': CountryDialect.EGY,
        'Yemeni': CountryDialect.YEM,
        'Iraqi': CountryDialect.IRA,
        'Shamali': CountryDialect.KSA,
        'Janubi': CountryDialect.KSA,
        'Maghrebi': RegionDialect.NAF,
        'More than 1 speaker اكثر من متحدث': None,
        'Unknown': None,
        'Notapplicable': None
    }
    return mapping.get(dialect, None)


def absolute_wav_path(relative_path: str, dataset_path: str) -> str:
    """
    Returns the absolute path to a WAV file from a relative path.

    Parameters:
    ----------
    relative_path : str
        Relative path to the WAV file.
    dataset_path : str
        Path to the root directory of the dataset.

    Returns:
    -------
    str
        The absolute path to the WAV file.

    Raises:
    ------
    FileNotFoundError
        If the WAV file does not exist at the specified location.
    """
    wav = join(dataset_path, relative_path)
    if not exists(wav):
        raise FileNotFoundError(f"File {wav} not found.")
    return wav


def process_csv(
        csv_path: Union[str, PathLike],
        dataset_path: Union[str, PathLike],
        sample_rate=DEFAULT_SAMPLE_RATE,
        add_transcripts: bool = False
) -> DataFrame:
    """
    Processes a CSV file containing segment information and prepares the data for manifest creation.

    Parameters:
    ----------
    csv_path : str
        Path to the CSV file containing segment information.
    dataset_path : str
        Path to the root directory of the dataset.
    sample_rate : int, optional
        The sample rate to resample the audio (default is 16000).
    add_transcripts : bool, optional
        Whether to include transcripts in the manifest (default is False).

    Returns:
    -------
    DataFrame
        Processed data with relevant columns and updated file paths.
    """
    df = read_csv(csv_path)
    df.rename(
        columns={
            'FileName': 'wav',
            'SegmentID': 'ID',
            'SegmentLength': 'duration',
            'SegmentStart': 'start',
            'SegmentEnd': 'end',
            'ProcessedText': 'transcript'},
        inplace=True)

    # Apply the mapping function to the 'SpeakerDialect' column and create a new 'dialect' column
    df['dialect'] = df['SpeakerDialect'].apply(map_dialect_to_category)

    # Drop the original 'SpeakerDialect' column
    df.drop(columns=['SpeakerDialect'], inplace=True)

    columns_to_drop = [
        'SpeakerAge',
        'SpeakerGender',
        'Speaker',
        'Environment',
        'FullFileLength',
        'ShowName',
        'GroundTruthText']
    if not add_transcripts:
        columns_to_drop.append('transcript')
    else:
        logger.info("Cleaning transcripts...")
        df = clean_dataframe_text_column(df)
        
    df.drop(columns=columns_to_drop, inplace=True)

    # Convert start and end times based on sample rate
    df["start"] = (df["start"] * sample_rate).astype(int)
    df["end"] = (df["end"] * sample_rate).astype(int)

    # Update the wav path
    df["wav"] = df["wav"].apply(lambda x: absolute_wav_path(relative_path=x, dataset_path=dataset_path))

    return df


def prepare_sada(
        dataset_path: Union[str, PathLike],
        manifest_path: Union[str, PathLike],
        add_transcripts: bool = False
) -> None:
    """
    Prepares and generates CSV manifests for the SADA dataset by processing the train, valid, and test splits.

    Parameters:
    ----------
    dataset_path : Union[str, PathLike]
        Path to the SADA dataset.
    manifest_path : Union[str, PathLike]
        Directory to save the generated CSV manifest files.
    add_transcripts : bool, optional
        Whether to include transcript data in the manifest (default is False).

    Raises:
    ------
    FileNotFoundError
        If the dataset path does not exist.
    """
    logger.info("Compiling SADA manifests...")
    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"Manifest path: {manifest_path}")

    if not exists(dataset_path):
        logger.error(f"Dataset path {dataset_path} does not exist.")
        raise FileNotFoundError(f"Dataset path {dataset_path} does not exist.")

    makedirs(manifest_path, exist_ok=True)

    splits = ["train", "valid", "test"]

    for split in splits:
        logger.info(f"Generating {split} manifest...")
        split_data = process_csv(
            csv_path=join(dataset_path, f"{split}.csv"),
            dataset_path=dataset_path,
            sample_rate=DEFAULT_SAMPLE_RATE,
            add_transcripts=add_transcripts
        )
        if split == "valid":
            split = "dev"
        data_frame_to_csv(df=split_data, manifest_path=join(manifest_path, f"sada_{split}.csv"))

    logger.info(f"SADA manifests creation complete.")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Process Tunisian MSA dataset.")
    parser.add_argument('--dataset_path', type=str,
                        default='SADA',
                        help='Path to the Tunisian MSA dataset root directory')
    parser.add_argument('--manifest_path', type=str,
                        default='./manifests',
                        help='Directory to save the generated CSV manifest files')
    parser.add_argument('--add_transcripts', action="store_true",
                        help="Whether to include transcript data in the manifest (default is False).")

    args = parser.parse_args()

    prepare_sada(
        dataset_path=args.dataset_path,
        manifest_path=args.manifest_path,
        add_transcripts=args.add_transcripts
    )
