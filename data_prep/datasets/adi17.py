"""
ADI-17 Dataset Segment Compilation and Manifest Creation Script
===================================================================
This script processes audio data from the ADI-17 dataset by:
  - Extracting statistics from WAV files in the dataset.
  - Compiling global lists of audio segments across subsets.
  - Generating CSV manifest files with segment details for further analysis.

Reference:
---------
For more details, refer to the paper:
https://ieeexplore.ieee.org/document/9052982

Important Notes:
----------------
- This script assumes that you have already downloaded the ADI-17 dataset.
- Since the dataset is based on YouTube, some of the videos may have been deleted from the platform over time.

Usage:
------
Run the script from the command line:
    python -m data_prep.datasets.adi17 --dataset_path /path/to/dataset --manifest_path /path/to/manifest

Alternatively, you can import the `prepare_adi17` function into your Python script:
    from adi17 import prepare_adi17
    prepare_adi17(dataset_path="/path/to/dataset", manifest_path="/path/to/manifest")

Arguments:
----------
  --dataset_path   : Path to the dataset containing audio files
                     (default: dataset/ADI17)
  --manifest_path  : Directory to save the generated CSV manifest files
                     (default: ./manifests)

Author:
-------
Haroun Elleuch, 2024
"""
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from glob import glob
from logging import getLogger
from os import PathLike, makedirs
from os.path import exists, join
from typing import Dict, List, Union

from tqdm import tqdm

from data_prep import DEFAULT_SAMPLE_RATE
from data_prep.utils.parsing import records_to_csv
from data_prep.utils.audio import get_wav_duration

logger = getLogger(__name__)


def compile_adi_directory_segments(
        subset_path: Union[str, PathLike],
        target_sample_rate: int = DEFAULT_SAMPLE_RATE
) -> List[Dict]:
    """
    Compile a list of segments (records) for manifest creation.

    Args:
        subset_path (Union[str, PathLike]): The directory path to the subset containing WAV files.
        target_sample_rate (int): Sample rate of the WAV files.

    Returns:
        List[Dict]: A manifest list, where each entry contains details about a WAV file
              (e.g., path, dialect, duration).
    """

    manifest_data = []

    dialect = subset_path.split("/")[-1]
    subset_wav_files = glob(f"{subset_path}/**/*.wav", recursive=True)

    progress_bar_msg = f"Processing wav files in {subset_path.split('/')[-1]}"

    for wav in tqdm(subset_wav_files, desc=progress_bar_msg, unit_scale=True):
        duration = get_wav_duration(wav, target_sample_rate)
        manifest_data.append(
            {
                "ID": wav.split("/")[-1].replace(".wav", ""),
                "wav": wav,
                "dialect": dialect,
                "duration": duration,
                "start": 0,
                "end": int(duration * target_sample_rate),
            }
        )
    return manifest_data


def generate_train_manifest(
        dataset_path: Union[str, PathLike],
        manifest_path: Union[str, PathLike],
        max_workers: int = 4
) -> None:
    """
    Compile and save manifest for the train split.

    Args:
        dataset_path (Union[str, PathLike]): The path to the dataset's root directory containing audio files.
        manifest_path (Union[str, PathLike]): The directory where the manifest CSV will be saved.
        max_workers (int): The maximum number of workers for parallel processing. Default is 4.
    """
    train_dirs = glob(f"{dataset_path}/train_segments/*")
    subsets_manifests = []

    def process_directory(dir_):
        return compile_adi_directory_segments(dir_)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_dir = {executor.submit(process_directory, dir_): dir_ for dir_ in train_dirs}

        for future in tqdm(as_completed(future_to_dir), desc="Processing sub-directories", total=len(train_dirs)):
            dir_ = future_to_dir[future]
            try:
                sub_records = future.result()
                subsets_manifests.extend(sub_records)
            except Exception as e:
                logger.error(f"Error processing directory {dir_}: {e}")

    save_path = join(manifest_path, "adi17_train.csv")
    records_to_csv(manifest_path=save_path, content=subsets_manifests)
    logger.info(f"ADI-17 train manifest saved to {save_path}.")


def parse_eval_split(split_wavs_path: Union[str, PathLike], labels_file: Union[str, PathLike],
                     target_sample_rate: int = DEFAULT_SAMPLE_RATE) -> List[Dict]:
    """
    Parses the evaluation split by reading the label file and extracting information
    for each audio segment in the split.

    Args:
       split_wavs_path (Union[str, PathLike]): The path to the directory containing the WAV files
                                         for the split segments.
       labels_file (Union[str, PathLike]): The path to the CSV file containing the labels
                                     for the evaluation split.
       target_sample_rate (int): Sample rate of the WAV files.

    Returns:
       List[Dict]: A list of dictionaries where each dictionary contains:
                   - "ID" (str): The identifier for the audio file.
                   - "dialect" (str): The dialect label associated with the audio segment.
                   - "duration" (float): The duration of the audio segment in seconds.
                   - "start" (int): The start time of the segment (always 0).
                   - "end" (int): The end time of the segment calculated as the
                                  duration multiplied by the sample rate.
    """
    split_data = []
    with open(labels_file, mode='r', newline='') as csvfile:
        total_lines = sum(1 for _ in csvfile) - 1

    with open(labels_file, mode='r', newline='') as csvfile:
        csvreader = csv.reader(csvfile, delimiter=' ')
        _ = next(csvreader)

        for row in tqdm(csvreader, desc="Processing audio segments", unit="segment", total=total_lines):
            entry_id = row[0]
            file_path = join(split_wavs_path, f"{entry_id}.wav")
            duration = get_wav_duration(file_path)
            split_data.append({
                "ID": entry_id,
                "wav": file_path,
                "dialect": row[1],
                "duration": duration,
                "start": 0,
                "end": int(target_sample_rate * duration)
            })

    return split_data


def generate_eval_split_manifest(split: str, dataset_path: Union[str, PathLike],
                                 manifest_path: Union[str, PathLike]) -> None:
    """
        Generates a manifest file for a given evaluation split by parsing the labels and
        audio files, and saving the information into a CSV.

        Args:
            split (str): The name of the evaluation split (e.g., 'train', 'test', etc.).
            dataset_path (Union[str, PathLike]): The path to the dataset directory containing the
                                           label and audio files for the split.
            manifest_path (Union[str, PathLike]): The directory where the manifest CSV file should
                                            be saved.

        Returns:
            None: The function writes the generated manifest to a CSV file at the given
                  `manifest_path`.
    """
    labels_file = join(dataset_path, f"adi17_official_{split}_label.txt")
    split_data = parse_eval_split(split_wavs_path=join(dataset_path, f"{split}_segments"), labels_file=labels_file)
    save_path = join(manifest_path, f"adi17_{split}.csv")
    records_to_csv(manifest_path=save_path, content=split_data)
    logger.info(f"ADI-17 {split} manifest saved to {save_path}.")


def prepare_adi17(
        dataset_path: Union[str, PathLike],
        manifest_path: Union[str, PathLike],
        num_workers: int = 4,
) -> None:
    """
    Main function to process the ADI 17 dataset and generate manifest files
    for train, dev and test splits.

    Args:
        dataset_path (Union[str, PathLike]): Path to the dataset directory containing audio files and labels.
        manifest_path (Union[str, PathLike]): Directory where the manifests CSV files for the evaluation
                                        splits will be saved.
        num_workers (int): Number of workers used for parallel processing.
    Returns:
        None: The function does not return a value but generates manifest files.
    """

    logger.info("Compiling ADI 17 manifests...")
    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"Manifest path: {manifest_path}")

    if not exists(dataset_path):
        logger.error(f"Dataset path {dataset_path} does not exist.")
        raise FileNotFoundError(f"Dataset path {dataset_path} does not exist.")

    makedirs(manifest_path, exist_ok=True)

    if num_workers <= 0:
        num_workers = 1

    logger.info("Generating train manifest...")
    generate_train_manifest(dataset_path=dataset_path, manifest_path=manifest_path, max_workers=num_workers)

    for split in ["test", "dev"]:
        logger.info(f"Generating {split} manifest...")
        generate_eval_split_manifest(split=split, dataset_path=dataset_path, manifest_path=manifest_path)

    logger.info("ADI-17 manifests creation complete.")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Process ADI-17 dataset.")
    parser.add_argument('--dataset_path',
                        type=str,
                        default='dataset/ADI17',
                        help='Path to the dataset')
    parser.add_argument('--manifest_path',
                        type=str,
                        default='./manifests',
                        help='Path to save the manifest file')
    parser.add_argument('--num_workers',
                        type=int,
                        default=4,
                        help="Number of workers used for parallel processing")

    args = parser.parse_args()
    prepare_adi17(dataset_path=args.dataset_path, manifest_path=args.manifest_path, num_workers=args.num_workers)
