"""
TEDx-TN Segment Compilation and Manifest Creation Script
===================================================================

This script prepares the TEDx-TN dataset for ASR downstream tasks.

Reference:
----------
For more details, refer to the paper: <URL HERE (ArabicNLP 2025)>

The dataset is downloadable from: <Link available soon>

Important Notes:
----------------
- This script assumes that you have already downloaded and extracted the TEDx-TN dataset.

Usage:
------
    python -m data_prep.datasets.tedx_tn --dataset_path /path/to/dataset --manifest_path /path/to/manifest [--asr_only]

Arguments:
----------
    --dataset_path  : Path to the dataset containing audio files
                     (default: tedx_tn_trans)
    --manifest_path : Directory to save the generated CSV manifest files
                     (default: ./manifests)
    --asr_only      : Whether to prepare a manifest for ASR only.
                     (default: False)

Author:
-------
Haroun Elleuch, 2025
"""

import re
from logging import getLogger
from os import PathLike, makedirs
from os.path import join
from typing import Union

from pandas import DataFrame, merge, read_csv

from data_prep import CountryDialect
from data_prep.utils.text import clean_dataframe_text_column
from model.data_prep.utils.parsing import data_frame_to_csv

logger = getLogger(__name__)

_DIALECT = CountryDialect.TUN


def parse_split_csv(dataset_path: Union[str, PathLike], split: str, task: str="asr") -> DataFrame:
    df = read_csv(join(dataset_path,task.upper(), f"{split}.csv"))
    if task.upper() == "ASR":
        df["dialect"] = _DIALECT
        text_column = "transcript"
    else:
        text_column="wrds"
        
    logger.info(f"Cleaning {split} text...")
    df = clean_dataframe_text_column(df, text_column=text_column) 
    return df


def prepare_tedx_tn(
        dataset_path: Union[str, PathLike],
        manifest_path: Union[str, PathLike],
        task: str="ASR"
) -> None:
    
    if task.upper() not in ["ASR", "ST"]:
        raise ValueError(f"The `task` parameter must be either ASR or ST. Value provided: {task}")
    
    logger.info("Compiling TEDx TN manifests...")
    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"Manifest path: {manifest_path}")
    logger.info(f"Task: {task}")
    
    makedirs(manifest_path, exist_ok=True)

    for split in ["train", "dev", "test"]:
        logger.info(f"Generating {split} manifest...")
        split_df = parse_split_csv(dataset_path=dataset_path, split=split)
        data_frame_to_csv(df=split_df, manifest_path=join(manifest_path, f"tedx_tn_{task.lower()}_{split}.csv"))

    logger.info("TEDx TN manifests creation complete.")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Process the MediaSpeech (AR) corpus.")
    parser.add_argument('--dataset_path', type=str,
                        default='tedx_tn_trans', help='Path to the dataset')
    parser.add_argument('--manifest_path', type=str, default='./manifests', help='Path to save the manifest file')
    parser.add_argument('--task', type=str, default='ASR', help='Task for the dataset. Either `ASR` or `ST`')
    args = parser.parse_args()

    prepare_tedx_tn(
        dataset_path=args.dataset_path,
        manifest_path=args.manifest_path,
        task=args.task
    )
