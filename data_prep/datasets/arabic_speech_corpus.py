"""
Arabic Speech Corpus Dataset Segment Compilation and Manifest Creation Script
===================================================================
This script processes audio data from the Arabic Speech Corpus dataset by:
  - Extracting statistics from WAV files in the dataset.
  - Generating CSV manifest files with segment details.

Reference:
---------
For more details, refer to the PhD thesis of Dr. Nawar Halabi:
https://en.arabicspeechcorpus.com/Nawar%20Halabi%20PhD%20Thesis%20Revised.pdf

Important Notes:
----------------
- This script assumes that you have already downloaded the dataset.
- It can be downloaded by following this link: https://en.arabicspeechcorpus.com/

Usage:
------
Run the script from the command line:
    python -m data_prep.datasets.arabic_speech_corpus --dataset_path /path/to/dataset --manifest_path /path/to/manifest

Alternatively, you can import the `prepare_arabic_speech_corpus` function into your Python script:
    from arabic_speech_corpus import prepare_arabic_speech_corpus
    prepare_arabic_speech_corpus(dataset_path="/path/to/dataset", manifest_path="/path/to/manifest")

Arguments:
----------
  --dataset_path   : Path to the dataset containing audio files
                     (default: arabic-speech-corpus)
  --manifest_path  : Directory to save the generated CSV manifest files
                     (default: ./manifests)

Author:
-------
Haroun Elleuch, 2024

"""
from glob import glob
from logging import getLogger
from os import PathLike, makedirs
from os.path import exists, join, basename
from typing import List, Union

from data_prep import DEFAULT_SAMPLE_RATE, RegionDialect
from data_prep.utils.parsing import compile_records_from_file_list, records_to_csv
from data_prep.utils.audio import resample_and_convert_to_wav

logger = getLogger(__name__)
_DIALECT = RegionDialect.MSA


def prepare_arabic_speech_corpus(
        dataset_path: Union[str, PathLike],
        manifest_path: Union[str, PathLike],
        resampled_wav_path: Union[str, PathLike, None] = None,
) -> None:
    """
    Prepares the CSV manifest files for the Arabic Speech Corpus dataset.

    Args:
        dataset_path (Union[str, PathLike]): Path to the directory containing the dataset.
        manifest_path (Union[str, PathLike]): Path to the directory where the manifest CSV files will be saved.
        resampled_wav_path (Union[str, PathLike, None], optional): Path where resampled audio files will be saved.
            If not provided, the function will default to saving the resampled files in a `resampled_wav`
            directory within the dataset path.

    Raises:
        FileNotFoundError: If the dataset path does not exist.
    """
    logger.info("Compiling Arabic Speech Corpus manifests...")
    logger.info("Since there is no official dev set, the test set will be used for the dev split.")
    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"Manifest path: {manifest_path}")

    if resampled_wav_path is None:
        resampled_wav_path = join(dataset_path, "resampled_wav")
    logger.info(f"Resampled WAV path: {resampled_wav_path}")

    if not exists(dataset_path):
        logger.error(f"Dataset path {dataset_path} does not exist.")
        raise FileNotFoundError(f"Dataset path {dataset_path} does not exist.")
    makedirs(manifest_path, exist_ok=True)

    # Process training split
    logger.info("Generating train manifest...")
    train_files = glob(join(dataset_path, "wav", "*.wav"))
    process_split(
        files=train_files,
        split="train",
        resampled_wav_path=resampled_wav_path,
        manifest_path=manifest_path,
    )

    # Process test split
    logger.info("Generating dev manifest...")
    test_files = glob(join(dataset_path, "test set", "wav", "*.wav"))
    process_split(
        files=test_files,
        split="dev",
        resampled_wav_path=resampled_wav_path,
        manifest_path=manifest_path,
    )

    logger.info("Arabic Speech Corpus manifests creation complete.")


def process_split(
        files: List[str],
        split: str,
        resampled_wav_path: str,
        manifest_path: str,
) -> None:
    """
    Processes a specific data split by resampling audio files, creating records,
    and saving the manifest as a CSV.

    Args:
        files (List[str]): List of absolute paths to the audio files in the split.
        split (str): The name of the split (e.g., "train" or "test").
        resampled_wav_path (str): Absolute path where resampled audio files will be stored.
        manifest_path (str): Directory where the manifest CSV will be saved.

    Raises:
        FileNotFoundError: If any file in the `files` list does not exist.
    """
    resampled_files = []

    for file in files:
        if not exists(file):
            logger.error(f"File {file} does not exist.")
            raise FileNotFoundError(f"File {file} does not exist.")

        filename = basename(file)
        new_wav_path = join(resampled_wav_path, split, filename)
        makedirs(join(resampled_wav_path, split), exist_ok=True)

        logger.info(f"Resampling {file} to {new_wav_path}...")
        resample_and_convert_to_wav(
            input_audio_file=file,
            output_wav_path=new_wav_path,
            sample_rate=DEFAULT_SAMPLE_RATE,
            channels=1,
            overwrite=False,
        )
        resampled_files.append(new_wav_path)

    records = compile_records_from_file_list(
        files=resampled_files,
        dataset_path="",
        dialect=_DIALECT,
        id_strategy="filename"
    )

    manifest_file = join(manifest_path, f"arabic_speech_corpus_{split}.csv")
    records_to_csv(manifest_path=manifest_file, content=records)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess Arabic Speech Corpus dataset.")
    parser.add_argument(
        '--dataset_path',
        type=str,
        default='arabic-speech-corpus',
        help='Path to the dataset'
    )
    parser.add_argument(
        '--manifest_path',
        type=str,
        default='./manifests',
        help='Path to save the manifest file'
    )
    parser.add_argument(
        '--resampled_wav_path',
        type=str,
        default=None,
        help='Path to save resampled audio files. If not provided, defaults to a "resampled_wav" folder in the dataset.'
    )
    args = parser.parse_args()

    prepare_arabic_speech_corpus(args.dataset_path, args.manifest_path, args.resampled_wav_path)
