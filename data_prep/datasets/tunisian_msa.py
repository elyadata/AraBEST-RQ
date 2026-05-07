"""
Tunisian MSA Dataset Compilation and Manifest Creation Script
===================================================================
This script processes audio data from the Tunisian MSA dataset by:
  - Compiling metadata for audio files from the dataset's directory structure.
  - Generating CSV manifest files with details of the audio segments for further analysis.

Reference:
---------
For more details and download links are available on OpenSLR: https://openslr.org/46/

Important Notes:
----------------
- This script assumes that the Tunisian MSA dataset is already downloaded and properly organized.
- The dataset includes `train`, `devtest`, and `test` splits, and `devtest` is renamed to `dev` during processing.

Usage:
------
Run the script from the command line:
    python -m data_prep.datasets.tunisian_msa --dataset_path /path/to/dataset --manifest_path /path/to/manifest

Alternatively, you can import the `prepare_tunisian_msa` function into your Python script:
    from tunisian_msa import prepare_tunisian_msa
    prepare_tunisian_msa(dataset_path="/path/to/dataset", manifest_path="/path/to/manifest")

Arguments:
----------
  --dataset_path   : Path to the Tunisian MSA dataset root directory
                     (default: dataset/TunisianMSA)
  --manifest_path  : Directory to save the generated CSV manifest files
                     (default: ./manifests)

Author:
-------
Haroun Elleuch, 2024
"""

from glob import glob
from logging import getLogger
from os import PathLike
from os.path import join
from typing import Union

from data_prep import DEFAULT_SAMPLE_RATE, RegionDialect
from data_prep.utils.parsing import compile_records_from_file_list, records_to_csv

logger = getLogger(__name__)

_DIALECT = RegionDialect.MSA


def prepare_tunisian_msa(dataset_path: Union[str, PathLike], manifest_path: Union[str, PathLike]) -> None:
    """
    Compiles audio metadata from the Tunisian MSA dataset and generates CSV manifests.

    Args:
        dataset_path (Union[str, PathLike]): Path to the root directory of the Tunisian MSA dataset.
        manifest_path (Union[str, PathLike]): Directory to save the generated CSV manifest files.

    Returns:
        None
    """
    for split in ["train", "devtest", "test"]:
        logger.info(f"Processing split: {split}")

        # Retrieve all WAV files for the current split
        split_wav_files = glob(join(dataset_path, "data", "speech", split, "**/*.wav"), recursive=True)

        # Compile metadata records for the audio files
        split_records = compile_records_from_file_list(
            files=split_wav_files,
            dataset_path=dataset_path,
            assumed_sample_rate=DEFAULT_SAMPLE_RATE,
            dialect=_DIALECT,
            id_strategy="uuid",
        )

        # Rename "devtest" split to "dev" for output consistency
        if split == "devtest":
            split = "dev"

        # Save records to CSV manifest
        records_to_csv(
            content=split_records,
            manifest_path=join(manifest_path, f"tunisian_msa_{split}.csv")
        )

    logger.info(f"Tunisian MSA manifests creation complete.")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Process Tunisian MSA dataset.")
    parser.add_argument('--dataset_path', type=str,
                        default='dataset/TunisianMSA',
                        help='Path to the Tunisian MSA dataset root directory')
    parser.add_argument('--manifest_path', type=str,
                        default='./manifests',
                        help='Directory to save the generated CSV manifest files')

    args = parser.parse_args()

    prepare_tunisian_msa(
        dataset_path=args.dataset_path,
        manifest_path=args.manifest_path
    )
