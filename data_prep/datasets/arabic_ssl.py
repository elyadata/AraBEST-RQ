"""
Arabic SSL Dataset Preparation and Manifest Creation Script
===================================================================
This script copies the Arabic SSL dataset CSV to the common manifest directory.
No further data preparation is needed for this dataset.

Reference:
----------
This dataset is part of our contribution. More details will be shared soon.

Important Notes:
----------------
- This script assumes the dataset includes a metadata folder with a `combined_manifest.csv` file.
- The dataset should be pre-organized, with the manifest providing details about segment IDs,
  start and end times, and associated WAV files.

Usage:
------
Run the script from the command line:
    python -m data_prep.datasets.arabic_ssl --dataset_path /path/to/dataset --manifest_path /path/to/manifest

Alternatively, import the `prepare_arabic_ssl` function:
    from arabic_ssl import prepare_arabic_ssl
    prepare_arabic_ssl(dataset_path="/path/to/dataset", manifest_path="/path/to/manifest")

Arguments:
----------
  --dataset_path   : Path to the Arabic SSL dataset root directory
                     (default: Arabic_SSL_Dataset)
  --manifest_path  : Directory to save the generated CSV manifest files
                     (default: ./manifests)

Author:
-------
Haroun Elleuch, 2024
"""

import logging
from os import makedirs
from os.path import join
from shutil import copy

logger = logging.getLogger(__name__)


def prepare_arabic_ssl(dataset_path: str, manifest_path: str) -> None:
    """
    Prepares the Arabic SSL dataset by copying its manifest file.

    Parameters:
        dataset_path (str): The directory containing the dataset and metadata CSV.
        manifest_path (str): The directory where the manifest CSV will be copied.

    Raises:
        FileNotFoundError: If the metadata file is not found.
        PermissionError: If copying fails due to permissions.
        Exception: For any other errors during the process.
    """
    logger.info("Compiling Arabic SSL dataset manifest...")
    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"Manifest path: {manifest_path}")

    makedirs(manifest_path, exist_ok=True)
    csv_path = join(dataset_path, "metadata", "combined_manifest.csv")
    output_csv_path = join(manifest_path, "arabic_ssl_train.csv")

    try:
        copy(csv_path, output_csv_path)
        logger.info(f"Copied: {csv_path} -> {output_csv_path}")
        logger.info("Arabic SSL dataset preparation complete.")

    except FileNotFoundError:
        msg = f"Metadata file not found at: {csv_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    except PermissionError:
        msg = f"Permission denied while copying to: {output_csv_path}"
        logger.error(msg)
        raise PermissionError(msg)

    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise e


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(
        description="Prepare the Arabic SSL dataset for speech processing tasks.")
    parser.add_argument(
        '--dataset_path', type=str,
        default='Arabic_SSL_Dataset',
        help='Path to the Arabic SSL dataset root directory'
    )
    parser.add_argument(
        '--manifest_path', type=str,
        default='./manifests',
        help='Directory to save the generated CSV manifest files'
    )

    args = parser.parse_args()

    prepare_arabic_ssl(
        dataset_path=args.dataset_path,
        manifest_path=args.manifest_path
    )
