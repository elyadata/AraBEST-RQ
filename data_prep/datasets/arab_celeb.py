"""
ArabCeleb Dataset Segment Compilation and Manifest Creation Script
===================================================================
This script processes audio data from the ArabCeleb dataset by:
  - Extracting statistics from WAV files in the dataset.
  - Compiling a global list of audio segments across dataset subsets.
  - Generating CSV manifest files with segment details for downstream tasks.

Reference:
---------
The ArabCeleb dataset and more details can be found here:
https://link.springer.com/chapter/10.1007/978-3-031-08421-8_23

Prerequisites:
--------------
1. Clone the ArabCeleb dataset repository from GitHub:
   https://github.com/CeLuigi/ArabCeleb
2. Follow the repository instructions to download and set up the dataset contents.

Usage:
------
Run the script from the command line:
    python -m data_prep.datasets.arab_celeb --dataset_path /path/to/dataset --manifest_path /path/to/manifest

Alternatively, you can import the `prepare_arab_celeb` function into your Python script:
    from arab_celeb import prepare_arab_celeb
    prepare_arab_celeb(dataset_path="/path/to/dataset", manifest_path="/path/to/manifest")

Arguments:
----------
  --dataset_path   : Path to the dataset containing audio files
                     (default: ArabCeleb)
  --manifest_path  : Directory to save the generated CSV manifest files
                     (default: ./manifests)

Author:
-------
Haroun Elleuch, 2024
"""

import json
from logging import getLogger
from os import PathLike, makedirs
from os.path import exists, join
from pathlib import Path
from typing import Dict, List, Tuple, Union

from data_prep import DEFAULT_SAMPLE_RATE, CountryDialect
from data_prep.utils.parsing import records_to_csv
from data_prep.utils.audio import get_wav_duration, resample_and_convert_to_wav

logger = getLogger(__name__)
_DIALECT = CountryDialect.TUN


def parse_utterances(
        dataset_path: Union[str, PathLike],
        resampled_wav_path: Union[str, PathLike],
        utterance_info_file: Union[str, PathLike] = "utterance_info.json",
) -> List[Dict]:
    """
    Parse the utterances from a JSON file containing metadata about audio segments
    and convert the corresponding audio files to a new format.

    Args:
        dataset_path (Union[str, PathLike]): The path to the dataset containing the original audio files.
        resampled_wav_path (Union[str, PathLike]): The path where the resampled audio files will be saved.
        utterance_info_file (Union[str, PathLike], optional): The path to the JSON file containing the utterance metadata.
            Defaults to "utterance_info.json".

    Returns:
        List[Dict]: A list of dictionaries containing parsed information about each audio segment,
                     including ID, file path, dialect, duration, and start/end times.
    """
    parsed_segments = []
    with open(utterance_info_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

        for speaker, details in data.items():
            utterances = details.get("utterances", {})
            for video_url, segments in utterances.items():
                for segment in segments:
                    utterance_id = segment['name'].replace(".wav", "")  # Use name as ID
                    original_wav_path = join(dataset_path, "full_videos", speaker, segment['name'])
                    new_wav_path = join(resampled_wav_path, segment['name'])
                    try:
                        resample_and_convert_to_wav(
                            input_audio_file=original_wav_path,
                            output_wav_path=new_wav_path,
                            sample_rate=DEFAULT_SAMPLE_RATE,
                            channels=1,
                            overwrite=False
                        )
                        duration = get_wav_duration(file_path=new_wav_path, target_sample_rate=DEFAULT_SAMPLE_RATE)

                        parsed_segments.append(
                            {
                                "ID": utterance_id,
                                "wav": new_wav_path,
                                "dialect": _DIALECT,
                                "duration": duration,
                                "start": 0,
                                "end": int(duration) * DEFAULT_SAMPLE_RATE,
                            }
                        )
                    except FileNotFoundError:
                        logger.warning(f"File {original_wav_path} in ArabCeleb not found. Skipping...")
                        continue

    return parsed_segments


def split_utterances(iden_split_file: Union[str, Path], records: List[Dict]
                     ) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Splits a list of utterance records into three groups based on a mapping file.
    Group 1 => train.
    Group 2 => dev.
    Group 3 => test.

    Args:
        iden_split_file (str | Path): Path to the file containing group mappings.
            Each line in the file should have:
                <group_number> <wav_path>
        records (List[Dict]): List of utterance records.

    Returns:
        tuple[List[Dict], List[Dict], List[Dict]]: Three lists of records corresponding to groups:
        train (group 1), dev (group 2), and test (group 3).

    Raises:
        ValueError: If a `wav` file in records is not found in the mapping file.
    """
    # Parse the group mapping file
    group_map = {}
    with open(iden_split_file, "r") as f:
        for line in f:
            group, wav_path = line.strip().split(maxsplit=1)
            wav_path = wav_path.split("/")[-1]
            group_map[wav_path] = int(group)

    # Initialize empty groups
    train, dev, test = [], [], []

    # Separate records into groups
    for record in records:
        wav_path = record["wav"].split("/")[-1]
        group = group_map.get(wav_path)
        if group == 1:
            train.append(record)
        elif group == 2:
            dev.append(record)
        elif group == 3:
            test.append(record)
        else:
            logger.warning(f"Unmapped wav file: {wav_path} (ID: {record['ID']}). Mapping to train...")
            train.append(record)

    return train, dev, test


def prepare_arab_celeb(
        dataset_path: Union[str, PathLike],
        manifest_path: Union[str, PathLike],
        resampled_wav_path: Union[str, PathLike, None] = None
) -> None:
    """
    Processes the ArabCeleb dataset to create manifest files for the train, development (dev),
    and test splits, and saves them as CSV files. Optionally, resamples the audio files if required.

    Args:
        dataset_path (Union[str, PathLike]):
            Path to the root directory of the ArabCeleb dataset. It should contain audio files,
            metadata files (e.g., `utterance_info.json`), and a file (`iden_split.txt`) for splitting the dataset.

        manifest_path (Union[str, PathLike]):
            Path where the CSV manifest files for the train, dev, and test splits will be saved.
            These files contain metadata such as audio file paths and associated labels.

        resampled_wav_path (Union[str, PathLike, None], optional):
            Path where resampled audio files will be saved. If not provided, the function will default
            to saving the resampled files in a `resampled_wav` directory within the dataset path.

    Returns:
        None:
            The function does not return any value. It generates three CSV files (`ArabCeleb_train.csv`,
            `ArabCeleb_dev.csv`, and `ArabCeleb_test.csv`) that contain the manifest for the respective dataset splits.

    Raises:
        FileNotFoundError:
            If the provided `dataset_path` does not exist.
    """

    logger.info("Compiling ArabCeleb manifests...")
    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"Manifest path: {manifest_path}")
    if resampled_wav_path is None:
        resampled_wav_path = join(dataset_path, "resampled_wav")
    logger.info(f"Re-sampled WAVs path: {manifest_path}")

    if not exists(dataset_path):
        logger.error(f"Dataset path {dataset_path} does not exist.")
        raise FileNotFoundError(f"Dataset path {dataset_path} does not exist.")

    makedirs(manifest_path, exist_ok=True)
    makedirs(resampled_wav_path, exist_ok=True)

    logger.info("Parsing metadata...")
    records = parse_utterances(
        dataset_path=dataset_path,
        utterance_info_file=join(
            dataset_path,
            "utterance_info.json"),
        resampled_wav_path=resampled_wav_path)
    train_records, dev_records, test_records = split_utterances(
        iden_split_file=join(dataset_path, "iden_split.txt"),
        records=records
    )
    records_to_csv(manifest_path=join(manifest_path, f"ArabCeleb_train.csv"), content=train_records)
    records_to_csv(manifest_path=join(manifest_path, f"ArabCeleb_dev.csv"), content=dev_records)
    records_to_csv(manifest_path=join(manifest_path, f"ArabCeleb_test.csv"), content=test_records)

    logger.info("ArabCeleb manifests creation complete.")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Process ArabCeleb dataset.")
    parser.add_argument('--dataset_path', type=str,
                        default='ArabCeleb', help='Path to the dataset')
    parser.add_argument('--manifest_path', type=str,
                        default='./manifests', help='Path to save the manifest file')
    parser.add_argument('--resampled_wav_path', type=str, default=None,
                        help='Path to save resampled audio files. If not provided, defaults to a "resampled_wav" folder in the dataset.')
    args = parser.parse_args()

    prepare_arab_celeb(
        dataset_path=args.dataset_path,
        manifest_path=args.manifest_path,
        resampled_wav_path=args.resampled_wav_path
    )
