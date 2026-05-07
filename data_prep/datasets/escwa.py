"""
ESCWA Segment Compilation and Manifest Creation Script
===================================================================
This script processes audio data from the ESCWA dataset by:
  - Extracting statistics from WAV files in the dataset.
  - Parsing the `segments` file.
  - Compiling a global list of audio segments across dataset
  - Generating CSV manifest files with segment details.

Reference:
---------
The United Nations Economic and Social Commission for West Asia (ESCWA)
dataset and more details can be found here: https://huggingface.co/datasets/arbml/ESCWA
or here: https://arabicspeech.org/escwa/

Important Notes:
----------------
- This script assumes that you have already:
    - downloaded the dataset.
    - extracted the wav files from the parquet files.
    - created a `segments` file used to segment utterances.

Usage:
------
Run the script from the command line:
    python -m data_prep.datasets.escwa --dataset_path /path/to/dataset --manifest_path /path/to/manifest

Alternatively, you can import the `prepare_escwa` function into your Python script:
    from escwa import prepare_escwa
    prepare_escwa(dataset_path="/path/to/dataset", manifest_path="/path/to/manifest")

Arguments:
----------
  --dataset_path   : Path to the dataset containing audio files
                     (default: escwa_cs_cs_escwa)
  --manifest_path  : Directory to save the generated CSV manifest files
                     (default: ./manifests)

Author:
-------
Haroun Elleuch, 2024
"""

from glob import glob
from logging import getLogger
from os import PathLike, makedirs
from os.path import exists, join
from pathlib import Path
from typing import Union

import pandas as pd

from data_prep import DEFAULT_SAMPLE_RATE, RegionDialect
from data_prep.utils.parsing import data_frame_to_csv
from data_prep.utils.audio import get_sample_rate

logger = getLogger(__name__)
_DIALECT = RegionDialect.MSA


def parse_segments_file(
        segments_file: Union[str, PathLike],
        dataset_path: Union[str, PathLike],
        sample_rate: int = DEFAULT_SAMPLE_RATE
) -> pd.DataFrame:
    """
    Parses the segments file to extract segment details.

    Args:
        segments_file (Union[str, PathLike]): Path to the segments file.
        dataset_path (Union[str, PathLike]): Path to the dataset containing WAV files.
        sample_rate (int): The sample rate to use for timestamp calculations.

    Returns:
        pd.DataFrame: DataFrame containing segment details with columns:
            - ID: Segment ID
            - wav: Full path to the WAV file
            - start: Start time in samples
            - end: End time in samples
            - duration: Duration in seconds
            - dialect: Fixed value "MSA"
    """
    segments = pd.read_csv(segments_file, sep=" ", header=None, names=["ID", "filename", "start", "end"])
    dataset_path = Path(dataset_path)
    segments["wav"] = segments["filename"].apply(lambda x: join(dataset_path, "wav", f"{x}.wav"))
    segments["duration"] = segments["end"] - segments["start"]
    segments["start"] = (segments["start"] * sample_rate).astype(int)
    segments["end"] = (segments["end"] * sample_rate).astype(int)
    segments["dialect"] = _DIALECT

    return segments[["ID", "wav", "start", "end", "duration", "dialect"]]


def prepare_escwa(dataset_path: Union[str, PathLike], manifest_path: Union[str, PathLike]) -> None:
    """
    Prepares the ESCWA dataset manifest by validating audio files and segments, and exporting the manifest.

    Args:
        dataset_path (Union[str, PathLike]): Path to the dataset directory containing the "wav" and "segments" files.
        manifest_path (Union[str, PathLike]): Path to save the generated manifest CSV.

    Raises:
        FileNotFoundError: If required files or directories are missing.
        ValueError: If any validation checks fail.
    """
    logger.info(f"Compiling ESCWA train manifest...")
    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"Manifest path: {manifest_path}")

    if not exists(dataset_path):
        logger.error(f"Dataset path {dataset_path} does not exist.")
        raise FileNotFoundError(f"Dataset path {dataset_path} does not exist.")

    makedirs(manifest_path, exist_ok=True)

    wav_dir = join(dataset_path, "wav")
    segments_file = join(dataset_path, "segments")

    # Validate all WAV files have the correct sample rate
    wav_files = glob(f"{wav_dir}/*.wav")
    for wav_file in wav_files:
        sample_rate = get_sample_rate(wav_file)
        if sample_rate != DEFAULT_SAMPLE_RATE:
            raise ValueError(
                f"File {wav_file} has an incorrect sample rate of {sample_rate} Hz (expected {DEFAULT_SAMPLE_RATE} Hz)")

    # Parse the segments file
    segments_df = parse_segments_file(
        segments_file=segments_file,
        dataset_path=dataset_path,
        sample_rate=DEFAULT_SAMPLE_RATE
    )

    # Validate that all files in segments are in the WAV directory and vice versa
    segments_files = set(segments_df["wav"].astype(str).unique())
    wav_files_set = {str(Path(wav)) for wav in wav_files}

    missing_in_wav = segments_files - wav_files_set
    missing_in_segments = wav_files_set - segments_files

    if missing_in_wav:
        raise ValueError(
            f"The following files are in the segments file but missing in the 'wav' directory: {missing_in_wav}")
    if missing_in_segments:
        raise ValueError(
            f"The following files are in the 'wav' directory but missing in the segments file: {missing_in_segments}")

    # Export records to a CSV
    manifest_file = join(manifest_path, "escwa_train.csv")
    data_frame_to_csv(df=segments_df, manifest_path=manifest_file)

    logger.info(f"ESCWA dataset manifests creation complete.")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Process ArabCeleb dataset.")
    parser.add_argument('--dataset_path', type=str,
                        default='escwa_cs_cs_escwa', help='Path to the dataset')
    parser.add_argument('--manifest_path', type=str, default='./manifests', help='Path to save the manifest file')

    args = parser.parse_args()
    prepare_escwa(dataset_path=args.dataset_path, manifest_path=args.manifest_path)
