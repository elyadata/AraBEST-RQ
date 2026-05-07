"""
ADI-5 Dataset Segment Compilation and Manifest Creation Script
===================================================================
This script processes audio data from the ADI-5 dataset by:
  - Extracting statistics from WAV files in the dataset.
  - Compiling global lists of audio segments across subsets.
  - Generating CSV manifest files with segment details for further analysis.

Reference:
---------
For more details, refer to the paper:
https://ieeexplore.ieee.org/document/8268952

Important Notes:
----------------
- This script assumes that you have already downloaded the ADI-5 dataset.
- Since the dataset is based on YouTube, some of the videos may have been deleted from the platform over time.

Usage:
------
Run the script from the command line:
    python -m data_prep.datasets.adi5 --dataset_path /path/to/dataset --manifest_path /path/to/manifest

Alternatively, you can import the `prepare_adi5` function into your Python script:
    from adi5 import prepare_adi5
    prepare_adi5(dataset_path="/path/to/dataset", manifest_path="/path/to/manifest")

Arguments:
----------
  --dataset_path   : Path to the dataset containing audio files
                     (default: dataset/ADI5)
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

from tqdm import tqdm

from data_prep.datasets.adi17 import compile_adi_directory_segments
from data_prep.utils.parsing import records_to_csv

logger = getLogger(__name__)


def generate_split_manifest(dataset_path: Union[str, PathLike],
                            split: str,
                            manifest_path: Union[str, PathLike]) -> None:
    """
    Compile and save manifests for the specified dataset split.

    Args:
        dataset_path (Union[str, PathLike]): The path to the dataset's root directory containing audio files.
        split (str): Split of the dataset. Either train, dev or test.
        manifest_path (Union[str, PathLike]): The directory where the manifest CSV will be saved.
    """
    # ADI-5 directories, follow the ADI-17 train split tree. That function is used to compile ADI-5 segments.
    wav_dirs = glob(f"{dataset_path}/{split}/wav/**/")
    subsets_manifests = []

    for dir_ in tqdm(wav_dirs, desc="processing sub-directories:"):
        sub_manifest = compile_adi_directory_segments(dir_)
        subsets_manifests.extend(sub_manifest)
    
    for segment in tqdm(subsets_manifests):
        dialect = segment["wav"].split("/wav/")[-1].split("/")[0]
        segment["dialect"] = dialect
        print(segment)
        print(f"{dialect = }")

        
    save_path = join(manifest_path, f"adi5_{split}.csv")
    records_to_csv(manifest_path=save_path, content=subsets_manifests)
    logger.info(f"ADI-5 {split} manifest saved to {save_path}.")


def prepare_adi5(dataset_path: Union[str, PathLike], manifest_path: Union[str, PathLike]) -> None:
    """
    Main function to process the ADI 17 dataset and generate manifest files.

    Args:
        dataset_path (Union[str, PathLike]): Path to the dataset directory containing audio files and labels.
        manifest_path (Union[str, PathLike]): Directory where the manifest CSV files for the evaluation
                                        splits will be saved.

    Returns:
        None: The function does not return a value but generates manifest files.
    """

    logger.info("Compiling ADI-5 manifests...")
    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"Manifest path: {manifest_path}")

    logger.warning("The file ADI5/train/wav/LAV/LAV001899.wav is usually sampled at 22050 Hz. "
                   "Please re-sample it manually to 16Khz and overwrite it if you get an error during preparation.")

    if not exists(dataset_path):
        logger.error(f"Dataset path {dataset_path} does not exist.")
        raise FileNotFoundError(f"Dataset path {dataset_path} does not exist.")

    makedirs(manifest_path, exist_ok=True)

    for split in ["train", "test", "dev"]:
        logger.info(f"Generating {split} manifest...")
        generate_split_manifest(
            dataset_path=dataset_path,
            split=split,
            manifest_path=manifest_path)

    logger.info("ADI-5 manifests creation complete.")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Process ADI-5 dataset.")
    parser.add_argument('--dataset_path', type=str,
                        default='ADI5', help='Path to the dataset')
    parser.add_argument('--manifest_path', type=str, default='./manifests', help='Path to save the manifest file')

    args = parser.parse_args()

    prepare_adi5(dataset_path=args.dataset_path, manifest_path=args.manifest_path)
