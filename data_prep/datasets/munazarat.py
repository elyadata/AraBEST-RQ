"""
Munazarat Dataset Preparation and Manifest Creation Script
===================================================================
This script processes audio data from the Munazarat dataset by:
  - Verifying the integrity of WAV files in the provided dataset directory.
  - Extracting speech segments using a speech segmentation method.
  - Generating a CSV manifest file with details of the segmented speech data for further analysis.

Reference:
---------
For more details, please refer to the paper: https://aclanthology.org/2024.osact-1.3.pdf

Important Notes:
----------------
- This script does not download the dataset, you will need to scrape the content by using
the YouTube links listed in the GitHub repository of this dataset: https://github.com/moh72y/Munazarat1.0
- This script requires the `silero_vad` library to perform speech segmentation.
- Install it by running: `pip install -r ../additional_requirement.txt`

Usage:
------
Run the script from the command line:
    python -m data_prep.datasets.munazarat --dataset_path /path/to/dataset --manifest_path /path/to/manifest

Alternatively, you can import the `prepare_munazarat` function into your Python script:
    from munazarat import prepare_munazarat
    prepare_munazarat(dataset_path="/path/to/dataset", manifest_path="/path/to/manifest")

Arguments:
----------
  --dataset_path   : Path to the Munazarat dataset root directory
                     (default: Munazarat1.0/)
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
from typing import Union

import torch
from tqdm import tqdm

from data_prep import DEFAULT_SAMPLE_RATE, RegionDialect
from data_prep.utils.speech_segment_extraction import process_wav_files

logger = getLogger(__name__)

_DIALECT = RegionDialect.MSA


def prepare_munazarat(dataset_path: Union[str, PathLike], manifest_path: Union[str, PathLike]) -> None:
    """
    Prepare the Munazarat dataset by checking the integrity of the WAV files and processing them into
    speech segments. The results are saved in a CSV file.

    Parameters:
        dataset_path (Union[str, PathLike]): The directory containing the WAV files of the Munazarat dataset.
        manifest_path (Union[str, PathLike]): The directory where the output CSV file will be saved.

    Raises:
        FileNotFoundError: If no WAV files are found in the dataset path or if any of the files are missing.
    """
    logger.info("Compiling Munazarat dataset manifest...")
    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"Manifest path: {manifest_path}")

    if not exists(dataset_path):
        logger.error(f"Dataset path {dataset_path} does not exist.")
        raise FileNotFoundError(f"Dataset path {dataset_path} does not exist.")

    makedirs(manifest_path, exist_ok=True)
    # Get list of all WAV files in the dataset directory and its subdirectories
    wav_files = glob(join(dataset_path, "**/*.wav"), recursive=True)
    if len(wav_files) == 0:
        raise FileNotFoundError(f"No WAV files found in {dataset_path}")

    wav_files = [join(dataset_path, wav_file) for wav_file in wav_files]
    for wav_file in tqdm(wav_files, desc="Integrity check...", unit="file"):
        if not exists(wav_file):
            raise FileNotFoundError(f"Incorrect path for WAV file {wav_file}")

    process_wav_files(
        file_list=wav_files,
        assumed_sample_rate=DEFAULT_SAMPLE_RATE,
        dialect=_DIALECT,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        output_csv_file=join(manifest_path, "munazarat_train.csv")
    )


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Process the Munazarat dataset dataset.")
    parser.add_argument('--dataset_path', type=str,
                        default='Munazarat1.0/wavs',
                        help='Path to the Munazarat dataset root directory')
    parser.add_argument('--manifest_path', type=str,
                        default='./manifests',
                        help='Directory to save the generated CSV manifest files')

    args = parser.parse_args()

    prepare_munazarat(
        dataset_path=args.dataset_path,
        manifest_path=args.manifest_path
    )
