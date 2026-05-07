"""
MGB-3 Dataset Parsing Script
===================================================================

This script parses the MGB-3 (Multi-Genre Broadcast challenge 3) dataset annotations,
performs integrity checks on the audio files and generates manifests for this recipe.

Reference:
----------
For more details, refer to the paper: https://arxiv.org/abs/1709.07276
The dataset is downloadable by following this link: https://arabicspeech.org/resources/mgb3

Important Notes:
----------------
- This script assumes that you have already downloaded the MGB-3 dataset.

Usage:
------
    python -m data_prep.datasets.mgb3 --dataset_path /path/to/dataset \
                             --manifest_path /path/to/manifest \
                             [--add_transcripts] \
                             [--per_annotator_csv --per_annotator_path ./per_annotator_manifests]

Author:
-------
Haroun Elleuch, 2024
"""

from logging import getLogger
from os import PathLike, makedirs
from os.path import exists, join
from typing import Union

from pandas import DataFrame, concat, read_csv, merge

from data_prep import DEFAULT_SAMPLE_RATE, CountryDialect
from data_prep.utils.parsing import map_wav_file_and_verify, data_frame_to_csv
from data_prep.utils.text import clean_dataframe_text_column

logger = getLogger(__name__)

_DIALECT = CountryDialect.EGY
_ANNOTATORS = ["Alaa", "Ali", "Mohamed", "Omar"]


def parse_split_data(
        split_path: Union[str, PathLike],
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        add_transcripts: bool = False,
        per_annotator_csv: bool = False,
        per_annotator_path: Union[str, PathLike] = None,
        split: str = None
) -> DataFrame:
    """
    Parses segment data from multiple annotators' files, optionally saves per-annotator CSVs,
    and combines everything into one DataFrame.

    Args:
        split_path (str or PathLike): Path to the dataset directory containing subdirectories for each annotator.
        sample_rate (int): Sample rate for converting start and end times to sample indices.
        add_transcripts (bool): Whether to add the transcripts.
        per_annotator_csv (bool): Whether to save separate CSVs per annotator.
        per_annotator_path (str or PathLike): Directory where per-annotator CSVs will be stored.
        split (str): Name of the current split ("train", "dev", or "test").

    Returns:
        DataFrame: Combined DataFrame across all annotators.
    """
    dfs = []

    for subdir in _ANNOTATORS:
        df_ = read_csv(
            join(split_path, subdir, "segments"),
            sep=" ",
            header=None,
            names=["ID", "filename", "start", "end"],
            dtype={"ID": str, "filename": str, "start": float, "end": float}
        )

        if add_transcripts:
            transcripts = []
            with open(join(split_path, subdir, "text_noverlap"), encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split(" ", 1)
                    if len(parts) == 2:
                        transcripts.append({"ID": parts[0], "transcript": parts[1]})
                    else:
                        logger.warning(f"Skipping malformed transcript line: {line.strip()}")

            text_df = DataFrame(transcripts)
            logger.info(f"Cleaning transcripts for annotator {subdir}...")
            text_df = clean_dataframe_text_column(text_df)

            merged_df = merge(df_, text_df, on="ID", how="outer", indicator=True)

            missing_text = merged_df[merged_df["_merge"] == "left_only"]
            missing_segments = merged_df[merged_df["_merge"] == "right_only"]

            if not missing_text.empty:
                logger.warning(f"{len(missing_text)} segments found without matching text (annotator {subdir})")
            if not missing_segments.empty:
                logger.warning(f"{len(missing_segments)} text entries without matching segments (annotator {subdir})")

            df_ = merged_df[merged_df["_merge"] == "both"].drop(columns=["_merge"])

        # Always make IDs unique per annotator
        df_["ID"] = df_["ID"].apply(lambda x: f"{x}_{subdir}")

        # Compute timing/duration
        df_["duration"] = (df_["end"] - df_["start"]).astype(float)
        df_["start"] = (df_["start"] * sample_rate).astype(int)
        df_["end"] = (df_["end"] * sample_rate).astype(int)
        df_["wav"] = df_["filename"].apply(lambda x: map_wav_file_and_verify(filename=x, wav_path=join(split_path, "wav")))
        df_["dialect"] = _DIALECT
        df_ = df_.drop('filename', axis=1)
        # Remove duplicates inside annotator dataframe
        df_ = df_.drop_duplicates()
        
        dfs.append(df_)

        # Save per-annotator CSV if requested
        if per_annotator_csv and per_annotator_path and split:
            makedirs(per_annotator_path, exist_ok=True)
            out_csv = join(per_annotator_path, f"mgb3_{split}_{subdir}.csv")
            data_frame_to_csv(df=df_, manifest_path=out_csv)
            logger.info(f"Saved per-annotator CSV: {out_csv}")

    # Combine across annotators
    df = concat(dfs, ignore_index=True).drop_duplicates(subset="ID")
    return df


def prepare_mgb3(dataset_path: Union[str, PathLike],
                 manifest_path: Union[str, PathLike],
                 add_transcripts: bool = False,
                 per_annotator_csv: bool = False,
                 per_annotator_path: Union[str, PathLike] = None) -> None:
    """
    Prepares MGB-3 dataset manifests.

    Args:
        dataset_path (PathLike): Path to MGB-3 dataset.
        manifest_path (PathLike): Path to save merged manifest CSVs.
        add_transcripts (bool): Whether to include transcripts.
        per_annotator_csv (bool): Whether to save per-annotator CSVs.
        per_annotator_path (PathLike): Path to save per-annotator CSVs (required if per_annotator_csv is True).
    """
    logger.info("Compiling MGB-3 manifests...")

    if not exists(dataset_path):
        raise FileNotFoundError(f"Dataset path {dataset_path} does not exist.")

    makedirs(manifest_path, exist_ok=True)

    if per_annotator_csv and not per_annotator_path:
        raise ValueError("per_annotator_path must be specified when per_annotator_csv is True.")

    for split in ["train", "dev", "test"]:
        logger.info(f"Generating {split} manifest...")
        split_path = join(dataset_path, "adapt" if split == "train" else split)

        split_data = parse_split_data(
            split_path=split_path,
            sample_rate=DEFAULT_SAMPLE_RATE,
            add_transcripts=add_transcripts,
            per_annotator_csv=per_annotator_csv,
            per_annotator_path=per_annotator_path,
            split=split
        )
        data_frame_to_csv(df=split_data, manifest_path=join(manifest_path, f"mgb3_{split}.csv"))

    logger.info("MGB-3 manifest creation complete.")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Process MGB-3 dataset.")
    parser.add_argument('--dataset_path', type=str,
                        default='mgb3',
                        help='Path to the dataset')
    parser.add_argument('--manifest_path', type=str, default='./manifests',
                        help='Path to save the merged manifest files')
    parser.add_argument('--add_transcripts', action='store_true',
                        help='If set, also extracts transcripts for ASR model training.')
    parser.add_argument('--per_annotator_csv', action='store_true',
                        help='If set, saves individual CSVs for each annotator and split.')
    parser.add_argument('--per_annotator_path', type=str, default=None,
                        help='Path to save per-annotator CSVs (required if --per_annotator_csv is set).')

    args = parser.parse_args()
    prepare_mgb3(dataset_path=args.dataset_path,
                 manifest_path=args.manifest_path,
                 add_transcripts=args.add_transcripts,
                 per_annotator_csv=args.per_annotator_csv,
                 per_annotator_path=args.per_annotator_path)
