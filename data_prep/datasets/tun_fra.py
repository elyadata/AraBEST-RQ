"""
TUN-FRA Segment Compilation and Manifest Creation Script
===================================================================

This script prepares the TUN-FRA dataset for ASR downstream tasks.

Reference:
----------
For more details, refer to the paper: <URL HERE (ArabicNLP 2025)>

The dataset is downloadable from: <Link available soon>

Important Notes:
----------------
- This script assumes that you have already downloaded and extracted the TUN-FRA dataset.

Usage:
------
    python -m data_prep.datasets.tun_fra --dataset_path /path/to/dataset --manifest_path /path/to/manifest --text_fied <text col name>

Arguments:
----------
    --dataset_path  : Path to the dataset containing audio files
                     (default: tun_fra)
    --manifest_path : Directory to save the generated CSV manifest files
                     (default: ./manifests)
    --text_fied      : Column name to store transcription text.
                     (default: "translation")

Author:
-------
Haroun Elleuch, 2025
"""

from glob import glob
from logging import getLogger
from os import PathLike, makedirs
from os.path import join
from typing import Dict, Union

from data_prep import DEFAULT_SAMPLE_RATE, CountryDialect
from data_prep.utils.parsing import combine_stms_to_csv
from data_prep.utils.text import normalize_whitespace, remove_punctuation

logger = getLogger(__name__)

_DIALECT = CountryDialect.TUN

# Specific files defining dev and test splits
_DEV_FILE = "Ecology_Episode_29_Education_and_ecotourism_in_Tunisia_with_Mr_Tariq_Nafzi"
_TEST_FILE = "Missaha_ep2"


def _retrieve_split_files(stm_directory: Union[str, PathLike]) -> Dict[str, list]:
    """
    Retrieve STM files for train/dev/test splits based on predefined rules.

    Parameters
    ----------
    stm_directory : Union[str, PathLike]
        Path to the directory containing STM files.

    Returns
    -------
    Dict[str, list]
        Dictionary with keys {"train", "dev", "test"} and values as lists of
        STM file paths belonging to each split.

    Raises
    ------
    ValueError
        If the number of dev/test/train files does not match expectations.
    """
    all_stms = glob(join(stm_directory, "*.stm"))
    stm_files = {"train": [], "dev": [], "test": []}
    for stm in all_stms:
        if _DEV_FILE in stm:
            stm_files["dev"].append(stm)
        elif _TEST_FILE in stm:
            stm_files["test"].append(stm)
        else:
            stm_files["train"].append(stm)

    if len(stm_files["dev"]) != 1:
        raise ValueError(
            f"Expected exactly one validation STM file, got {len(stm_files['dev'])}."
        )
    if len(stm_files["test"]) != 1:
        raise ValueError(
            f"Expected exactly one test STM file, got {len(stm_files['test'])}."
        )
    if len(stm_files["train"]) != len(all_stms) - 2:
        raise ValueError(
            f"Incorrect number of training STM files. "
            f"Expected {len(all_stms) - 2}, got {len(stm_files['train'])}."
        )

    return stm_files


def _text_cleaning_pipeline(text: str) -> str:
    """
    Clean and normalize input text by removing unwanted symbols and punctuation.

    Processing steps:
    -----------------
    - Lowercasing
    - Removing placeholders like (unk), %pw
    - Stripping punctuation (.,;!?")
    - Removing residual punctuation via `remove_punctuation`
    - Normalizing whitespace

    Parameters
    ----------
    text : str
        Raw text from STM file.

    Returns
    -------
    str
        Cleaned and normalized text.
    """
    def remove_special_strings(text: str) -> str:
        text = text.replace("(unk)", "").replace("(unk", "").replace("unk)", "")
        text = text.replace("%pw", "")
        text = text.replace("...", "").replace(".", "").replace(",", "")
        text = text.replace(";", "").replace("!", "").replace("?", "")
        text = text.replace('"', '')
        return text

    text = text.lower()
    text = remove_special_strings(text)
    text = normalize_whitespace(text)
    return text


def prepare_tun_fra(
        dataset_path: Union[str, PathLike],
        manifest_path: Union[str, PathLike],
        text_field: str = "translation"
) -> None:
    """
    Prepare TUN-FRA manifests by processing STM and WAV files into CSV.

    Parameters
    ----------
    dataset_path : Union[str, PathLike]
        Path to the dataset root directory containing "stm" and "wav" subfolders.
    manifest_path : Union[str, PathLike]
        Directory where output CSV manifests (train/dev/test) will be saved.
    text_field (str): Column name to store transcription text (default "translation").
    Outputs
    -------
    CSV files:
        - tun_fra_train.csv
        - tun_fra_dev.csv
        - tun_fra_test.csv
    """
    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"Manifest path: {manifest_path}")

    stm_directory = join(dataset_path, "stm")
    wav_directory = join(dataset_path, "wav")

    logger.info(f"Retrieving split files from {stm_directory}...")
    stm_files = _retrieve_split_files(stm_directory=stm_directory)

    logger.info("Compiling TUN-FRA manifests...")
    makedirs(manifest_path, exist_ok=True)
    for split in ["train", "dev", "test"]:
        logger.info(f"Generating {split} manifest...")
        combine_stms_to_csv(
            stm_files=stm_files[split],
            csv_out=join(manifest_path, f"tun_fra_{split}.csv"),
            wav_dir=wav_directory,
            text_field=text_field,
            sample_rate=DEFAULT_SAMPLE_RATE,
            text_proc=_text_cleaning_pipeline,
            dialect=_DIALECT
        )


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Prepare the TUN-FRA dataset for ASR tasks.")
    parser.add_argument('--dataset_path', type=str,
                        default='tun_fra',
                        help='Path to the dataset root directory.')
    parser.add_argument('--manifest_path', type=str, default='./manifests',
                        help='Path to save the generated manifest CSV files.')
    parser.add_argument('--text_field', type=str, default='translation',
                        help='Column name to store transcription text.')
    args = parser.parse_args()

    prepare_tun_fra(
        dataset_path=args.dataset_path,
        manifest_path=args.manifest_path,
        text_field=args.text_field
    )
