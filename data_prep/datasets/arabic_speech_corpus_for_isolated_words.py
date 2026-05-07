"""
Arabic Speech Corpus For Isolated Words Dataset Segment Compilation and Manifest Creation Script
===================================================================
This script processes audio data from the Arabic Speech Corpus For Isolated Words dataset by:
  - Re-sampling all WAV files from 44.1 kHz to 16 kHz.
  - Generating CSV manifest files with segment details.

Reference:
---------
For more details, refer to the paper: https://www.cs.stir.ac.uk/~lss/recentpapers/icann2014AlalshekmubarakSmith.pdf

Important Notes:
----------------
- This script assumes that you have already downloaded the dataset.
- The dataset can be downloaded by following this link: https://www.cs.stir.ac.uk/~lss/arabic/

Usage:
------
Run the script from the command line:
    python -m data_prep.datasets.arabic_speech_corpus_for_isolated_words --dataset_path /path/to/dataset --manifest_path /path/to/manifest --do_resampling

Alternatively, you can import the `prepare_arabic_speech_corpus_for_isolated_words` function into your Python script:
    from arabic_speech_corpus_for_isolated_words import arabic_speech_corpus_for_isolated_words
    prepare_arabic_speech_corpus_for_isolated_words(dataset_path="/path/to/dataset", manifest_path="/path/to/manifest", do_resampling=True)

Arguments:
----------
  --dataset_path   : Path to the dataset containing audio files
                     (default: the_arabic_speech_corpus_for_isolated_words/Dataset_30_Sep)
  --manifest_path  : Directory to save the generated CSV manifest files
                     (default: ./manifests)
  --do_resampling  : Whether to perform the resampling of the WAV files.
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

from tqdm import tqdm

from data_prep import DEFAULT_SAMPLE_RATE, RegionDialect
from data_prep.utils.parsing import (compile_records_from_file_list, records_to_csv)
from data_prep.utils.audio import resample_and_convert_to_wav

logger = getLogger(__name__)

_DIALECT = RegionDialect.MSA


def prepare_arabic_speech_corpus(
        dataset_path: Union[str, PathLike], manifest_path: Union[str, PathLike], do_resampling: bool = True) -> None:
    """
    Prepares the CSV manifest files for the Arabic Speech Corpus For Isolated Words dataset by compiling wav files
    into segments in CSV files and saving them in the specified manifest directory.

    Args:
        dataset_path (Union[str, PathLike]): Path to the directory containing the dataset.
        manifest_path (Union[str, PathLike]): Path to the directory where the manifest CSV files will be saved.
        do_resampling (bool): Whether to perform the resampling of the WAV files.

    Raises:
        FileNotFoundError: If the dataset path does not exist.
    """
    logger.info("Compiling Arabic Speech Corpus For Isolated Words manifest...")
    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"Manifest path: {manifest_path}")

    if not exists(dataset_path):
        logger.error(f"Dataset path {dataset_path} does not exist.")
        raise FileNotFoundError(f"Dataset path {dataset_path} does not exist.")

    makedirs(manifest_path, exist_ok=True)

    if do_resampling:
        logger.info("Re-sampling audio files to 16  kHz mono...")
        resampled_files_directory = join(dataset_path, "wav_16khz")
        for file in tqdm(glob(join(dataset_path, "*.wav")), desc="re-sampling files...", unit="file"):
            resample_and_convert_to_wav(
                input_audio_file=join(dataset_path, file),
                output_wav_path=resampled_files_directory,
                sample_rate=DEFAULT_SAMPLE_RATE,
                channels=1,
            )
    else:
        logger.info(f"Re-sampling is disabled. Assuming files in {dataset_path} are already pre-processed.")
        resampled_files_directory = dataset_path

    logger.info("Preparing manifest...")
    train_files = glob(join(resampled_files_directory, "*.wav"))
    train_records = compile_records_from_file_list(
        files=train_files,
        dataset_path=dataset_path,
        dialect=_DIALECT,
    )
    records_to_csv(
        content=train_records,
        manifest_path=join(
            manifest_path,
            "arabic_speech_corpus_for_isolated_words_train.csv"))

    logger.info("Arabic Speech Corpus For isolated Words manifests creation complete.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess Arabic Speech Corpus dataset.")
    parser.add_argument('--dataset_path', type=str,
                        default='the_arabic_speech_corpus_for_isolated_words/Dataset_30_Sep',
                        help='Path to the dataset')
    parser.add_argument('--manifest_path', type=str, default='./manifests', help='Path to save the manifest file')
    parser.add_argument('--do_resampling', type=bool, action="store_true",
                        help='Whether to perform the resampling of the WAV files.')
    args = parser.parse_args()

    prepare_arabic_speech_corpus(args.dataset_path, args.manifest_path)
