"""
TunSwitch Dataset Segment Compilation and Manifest Creation Script
===================================================================
This script processes audio data from the TunSwitch dataset by:
  - Validating and updating file paths in the provided CSV files.
  - Compiling global lists of audio segments across data splits (train, dev, test).

Dataset Overview:
-----------------
The TunSwitch dataset includes two subsets:
  - TunSwitchCS (Code-Switching)
  - TunSwitchTO (Tunisian Only)
Additionally, weakly labeled data can be optionally included for training.

Reference:
---------
For more details, refer to the paper: https://arxiv.org/abs/2309.11327
The dataset can be downloaded here: https://zenodo.org/records/8370566

Important Notes:
----------------
- The script assumes the dataset has been pre-downloaded and organized in a specific directory structure.
- Invalid file paths from the provided CSVs are fixed by adjusting file names and paths.

Usage:
------
Run the script from the command line:
    python -m data_prep.datasets.tunswitch --dataset_path /path/to/dataset --manifest_path /path/to/manifest

Alternatively, you can import the `prepare_tunswitch` function into your Python script:
    from tunswitch import prepare_tunswitch
    prepare_tunswitch(dataset_path="/path/to/dataset", manifest_path="/path/to/manifest")

Arguments:
----------
  --dataset_path   : Path to the TunSwitch dataset root directory
                     (default: TunSwitch)
  --manifest_path  : Directory to save the generated CSV manifest files
                     (default: ./manifests)
  --add_transcripts: Whether to include transcript information in the manifests
                     (default: False)
  --include_weak_labels: Whether to include weakly labeled data in the training set
                         (default: True)
  --weak_labels_data_only: Whether to use only the weakly labelled subset (default: False).

Author:
-------
Haroun Elleuch, 2024
"""

import uuid
from logging import getLogger
from os import PathLike, makedirs
from os.path import exists, join
from typing import Union

from pandas import DataFrame, concat, read_csv

from data_prep import DEFAULT_SAMPLE_RATE, CountryDialect
from data_prep.utils.parsing import data_frame_to_csv
from data_prep.utils.text import clean_dataframe_text_column

logger = getLogger(__name__)

_DIALECT = CountryDialect.TUN

_WAV_PATHS_TREE = {
    "TunSwitchCS":
        {
            "train": "TunSwitchCS",
            "dev": "TunSwitchCS",
            "test": "test_wavs"
        },
    "TunSwitchTO":
        {
            "train": "TunSwitchTO",
            "dev": "TunSwitchTO",
            "test": "test_wavs"
        },
    "weakly_labeled":
        {
            "train": "weakly_audios"
        }
}

# TODO: Implement re-sampling + convert to mono (all splits)

def update_wav_file_name(file_path_in_csv: str, new_file_path: str) -> str:
    """
    Updates the file path to point to a valid WAV file location.

    Args:
        file_path_in_csv (str): The original file path in the CSV.
        new_file_path (str): The base path to replace invalid parts of the file path.

    Returns:
        str: Updated file path.

    Raises:
        FileNotFoundError: If the resulting file path does not exist.
    """
    wav = file_path_in_csv.split('/')[-1]
    wav = wav.replace(":", "_")
    wav = join(new_file_path, wav)
    if not exists(wav):
        raise FileNotFoundError(f"File {wav} not found. Was {file_path_in_csv}")
    return wav


def process_provided_csv(
        csv_path: Union[str, PathLike],
        wav_path: Union[str, PathLike],
        sample_rate: int = DEFAULT_SAMPLE_RATE
) -> DataFrame:
    """
    Processes the provided CSV file to create a DataFrame suitable for model training.

    Args:
        csv_path (Union[str, PathLike]): Path to the CSV file containing data annotations.
        wav_path (Union[str, PathLike]): Path to the directory containing WAV files.
        sample_rate (int, optional): Sample rate to calculate end times. Defaults to DEFAULT_SAMPLE_RATE.

    Returns:
        DataFrame: Processed DataFrame with updated file paths and additional fields.

    Raises:
        FileNotFoundError: If any referenced WAV file does not exist.
    """
    df = read_csv(csv_path)
    df["ID"] = df["ID"].astype(str)
    # Remove files from the STAC dataset (Not found):
    df = df[~df['ID'].str.contains('/content/drive/MyDrive/STAC/')]
    
    # Remove residual duplicate IDs
    df["ID"] = df["ID"].astype(str) + "_" + [str(uuid.uuid4()) for _ in range(len(df))]

    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
    df["start"] = 0
    df["end"] = (df["duration"] * sample_rate).astype(int)
    df["dialect"] = _DIALECT
    df["wav"] = df["wav"].apply(lambda x: update_wav_file_name(file_path_in_csv=x, new_file_path=wav_path))
    df.rename(columns={"wrd": "transcript"}, inplace=True)
    return df


def prepare_tunswitch(
        dataset_path: Union[str, PathLike],
        manifest_path: Union[str, PathLike],
        add_transcripts: bool = False,
        include_weak_labels: bool = True,
        weak_labels_data_only: bool = False
) -> None:
    """
    Prepares TunSwitch manifests by processing CSV files for each data split and combining them into a single manifest.

    Args:
        dataset_path (Union[str, PathLike]): Path to the root dataset directory.
        manifest_path (Union[str, PathLike]): Path to save the generated manifest files.
        add_transcripts (bool, optional): Whether to include transcript information in the manifests. Defaults to False.
        include_weak_labels (bool, optional): Whether to include weakly labeled data for training. Defaults to True.
        weak_labels_data_only (bool, optional): Whether to use only the weakly labelled subset. Defaults to False.

    Raises:
        FileNotFoundError: If the dataset path does not exist.
    """

    logger.info("Compiling TunSwitch manifests...")
    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"Manifest path: {manifest_path}")

    if not exists(dataset_path):
        logger.error(f"Dataset path {dataset_path} does not exist.")
        raise FileNotFoundError(f"Dataset path {dataset_path} does not exist.")

    makedirs(manifest_path, exist_ok=True)

    if weak_labels_data_only:
        logger.info(f"Using only weakly labelled data...")

        data = process_provided_csv(
            csv_path=join(dataset_path, "weakly_audios", "train.csv"),
            sample_rate=DEFAULT_SAMPLE_RATE,
            wav_path=join(dataset_path, _WAV_PATHS_TREE["weakly_labeled"]["train"])
        )
        if not add_transcripts:
            data = data.drop(columns=["transcript"])
        else:
            logger.info("Cleaning transcripts...")

        data_frame_to_csv(df=data, manifest_path=join(manifest_path, "tunswitch_train.csv"))
        logger.info("TunSwitch weakly labelled data manifest creation complete.")

        return

    splits = ["train", "dev", "test"]
    subsets = ["TunSwitchCS", "TunSwitchTO"]

    for split in splits:
        logger.info(f"Generating {split} manifest...")

        split_dfs = []
        for subset in subsets:
            split_dfs.append(
                process_provided_csv(
                    csv_path=join(dataset_path, subset, f"{split}.csv"),
                    sample_rate=DEFAULT_SAMPLE_RATE,
                    wav_path=join(dataset_path, _WAV_PATHS_TREE[subset][split])
                )
            )
            if split == "train" and include_weak_labels:
                split_dfs.append(
                    process_provided_csv(
                        csv_path=join(dataset_path, "weakly_audios", f"{split}.csv"),
                        sample_rate=DEFAULT_SAMPLE_RATE,
                        wav_path=join(dataset_path, _WAV_PATHS_TREE["weakly_labeled"][split])
                    )
                )

        combined_split_ds = concat(split_dfs, ignore_index=True)
        if not add_transcripts:
            combined_split_ds = combined_split_ds.drop(columns=["transcript"])
        else:
            logger.info("Cleaning transcripts...")
            combined_split_ds = clean_dataframe_text_column(combined_split_ds)

        data_frame_to_csv(df=combined_split_ds, manifest_path=join(manifest_path, f"tunswitch_{split}.csv"))

    logger.info("TunSwitch manifests creation complete.")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Process TunSwitch dataset.")
    parser.add_argument('--dataset_path', type=str,
                        default='TunSwitch',
                        help='Path to the TunSwitch dataset root directory')
    parser.add_argument('--manifest_path', type=str,
                        default='./manifests',
                        help='Path to save the generated CSV manifest files')
    parser.add_argument('--add_transcripts', action='store_true',
                        help='Include transcript information in the manifests (default: False)')
    parser.add_argument('--include_weak_labels', action='store_true',
                        help='Include weakly labeled data in the training set (default: True)')
    parser.add_argument('--weak_labels_data_only', action='store_true',
                        help='Use only the weakly labelled subset (default: False)')

    args = parser.parse_args()

    prepare_tunswitch(
        dataset_path=args.dataset_path,
        manifest_path=args.manifest_path,
        add_transcripts=args.add_transcripts,
        include_weak_labels=args.include_weak_labels,
        weak_labels_data_only=args.weak_labels_data_only
    )

