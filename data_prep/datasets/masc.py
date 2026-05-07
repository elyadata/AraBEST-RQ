"""
Massive Arabic Speech Corpus (MASC) Segment Compilation and Manifest Creation Script
===================================================================
This script processes audio data from  MASC by:
    - Parsing the provided TSV files for all three splits.
    - Performing sanity checks so that all segments reference existing files.
    - Generating manifests compliant with this recipe's format.
    - Optionally keep transcripts for ASR training.
    - Optionally, exclude segments overlapped with the LinTo dataset.
    - Keeping dialect and country metadata when available (dialect is renamed to "masc_dialect"). For dev/test, this
      metadata is loaded from the corresponding *_meta CSVs and merged by video_id.

Reference:
---------
For more details, refer to the paper:
https://www.researchgate.net/publication/367481673_MASC_Massive_Arabic_Speech_Corpus

The dataset can be downloaded here:
https://ieee-dataport.org/open-access/masc-massive-arabic-speech-corpus

Important Notes:
----------------
- This script assumes that you have already downloaded the MASC dataset.
- Since this dataset is based on YouTube videos, some of them are no longer available.
In our case:
    - One wav file does not have a corresponding VTT file, and the video is no longer available.
    - 172 VTT files do not have a corresponding wav file. Most of the videos are also no longer available.

Usage:
------
Run the script from the command line:
    python -m data_prep.datasets.masc --dataset_path /path/to/dataset --manifest_path /path/to/manifest

Alternatively, you can import the `prepare_masc` function into your Python script:
    from data_prep.datasets.masc import prepare_masc
    prepare_masc(dataset_path="/path/to/dataset", manifest_path="/path/to/manifest")

Arguments:
----------
    --dataset_path   : Path to the dataset containing audio files
                        (default: dataset/masc)
    --manifest_path  : Directory to save the generated CSV manifest files
                        (default: ./manifests)
    --add_transcripts: Whether to add the transcrtipts. Use this option if training ASR models.
                     (default: False)
    --exclude_linto_overlap: Whether to remove train content that is overlapped with LinTo.
                     (default: False)

Author:
-------
Haroun Elleuch, 2024
"""

from logging import getLogger
from os import PathLike, makedirs
from os.path import exists, join
from pathlib import Path
from typing import Union

from pandas import DataFrame, concat, read_csv
from tqdm import tqdm

from data_prep import DEFAULT_SAMPLE_RATE
from data_prep.utils.parsing import data_frame_to_csv, parse_vtt_segments
from data_prep.utils.text import clean_dataframe_text_column

logger = getLogger(__name__)


def get_split_data(dataset_path: Union[str, Path], split: str, add_transcripts: bool = False) -> DataFrame:
    """
    Reads and concatenates clean and noisy CSV files for a specific split (train, test, dev),
    and returns a dataframe with selected columns based on their existence in the dataset.
    For dev/test splits, dialect and country metadata are loaded from the corresponding *_meta CSVs
    and merged by video_id when available.

    Args:
        dataset_path (Union[str, Path]): Path to the dataset directory.
        split (str): The dataset split to load (e.g., 'train', 'test', 'validation').
        add_transcripts (bool, optional): Whether to include the transcripts (default is False).

    Returns:
        DataFrame: A dataframe containing the 'video_id', 'wav', 'start', 'end', 'duration',
        and optionally 'transcripts' columns. If available, also keeps 'masc_dialect' (renamed
        from 'dialect') and 'country'. For dev/test, dialect/country are obtained from *_meta CSVs.
    """
    clean = read_csv(join(dataset_path, "subsets", f"clean_{split}.csv"))
    noisy = read_csv(join(dataset_path, "subsets", f"noisy_{split}.csv"))

    df = concat([clean, noisy], ignore_index=True)
    columns = ["video_id", "wav"]

    if split in ["test", "dev"]:
        clean_meta_path = join(dataset_path, "subsets", f"clean_{split}_meta.csv")
        noisy_meta_path = join(dataset_path, "subsets", f"noisy_{split}_meta.csv")
        if exists(clean_meta_path) and exists(noisy_meta_path):
            clean_meta = read_csv(clean_meta_path)
            noisy_meta = read_csv(noisy_meta_path)
            meta = concat([clean_meta, noisy_meta], ignore_index=True)
            meta = meta[["video_id", "country", "dialect"]].drop_duplicates(subset="video_id")
            df = df.merge(meta, on="video_id", how="left")

    if "dialect" in df.columns:
        df = df.rename(columns={"dialect": "masc_dialect"})
        columns.append("masc_dialect")
    if "country" in df.columns:
        columns.append("country")

    df["wav"] = df["video_id"].apply(lambda video_id: join(dataset_path, "audios", f"{video_id}.wav"))

    if split in ["test", "dev"]:
        df["ID"] = df["video_id"] + "_" + df["start"].astype(str) + "_" + df["end"].astype(str)
        df = df.drop_duplicates(subset="ID")
        if all(col in clean.columns for col in ["start", "end", "duration"]) and all(
                col in noisy.columns for col in ["start", "end", "duration"]):
            columns.extend(["ID", "start", "end", "duration"])
            df["start"] = df["start"].apply(lambda x: x * DEFAULT_SAMPLE_RATE).astype(int)
            df["end"] = df["end"].apply(lambda x: x * DEFAULT_SAMPLE_RATE).astype(int)
        else:
            raise ValueError(f"No start, end, and duration columns for CSV in {split} split.")

        if add_transcripts and "text" in clean.columns and "text" in noisy.columns:
            df = df.rename(columns={'text': 'transcript'})
            columns.append("transcript")
                
    return df[columns]


def filter_existing_files(df: DataFrame, wav_column: str = "wav") -> DataFrame:
    """
    Filters a DataFrame to retain rows where the file paths in the specified 'wav' column exist,
    removes rows with corrupt file paths listed in a separate file, and ensures rows with IDs
    containing stems of corrupt files are also removed.

    Args:
        df (DataFrame): Input DataFrame with columns for file paths and IDs.
        wav_column (str): Name of the column containing file paths (default is "wav").

    Returns:
        DataFrame: A filtered DataFrame with rows corresponding to existing and non-corrupt files.

    Raises:
        ValueError: If the resulting DataFrame is empty after filtering or if the DataFrame is None.
    """
    if df is None:
        raise ValueError("DataFrame is None.")

    if wav_column not in df.columns:
        raise ValueError(f"The column '{wav_column}' does not exist in the DataFrame.")

    # Filter for existing files
    unique_files = set(df[wav_column])
    existing_files = {file for file in unique_files if Path(file).exists()}
    filtered_df = df[df[wav_column].isin(existing_files)]

    dropped_count = len(df) - len(filtered_df)
    if dropped_count > 0:
        logger.warning(f"Dropped {dropped_count} rows with non-existent files in column '{wav_column}'.")

    if filtered_df.empty:
        raise ValueError("All rows were dropped. No valid files remain in the DataFrame.")

    return filtered_df


def prepare_train_data(
        train_data: DataFrame,
        dataset_path: Union[str, PathLike],
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        include_transcripts: bool = False,
        exclude_linto_overlap: bool = False
) -> DataFrame:
    """
    Prepares the training data by compiling video segments from subtitles and corresponding audio files.
    This function checks for the existence of the VTT file and skips the entry if none is found.
    The wav file existence is checked in the filter_existing_files() function. It should be called before this one.
    Args:
        train_data (DataFrame): DataFrame containing the list of video IDs and corresponding wav file paths.
        dataset_path (Union[str, PathLike]): The path to the dataset containing audio files and subtitles.
        sample_rate (int, optional): The sample rate used for segment calculations (default is `DEFAULT_SAMPLE_RATE`).
        include_transcripts (bool, optional): Flag to include the transcript text for each segment (default is `False`).
        exclude_linto_overlap (bool, optional): Whether to remove train content that is overlapped with LinTo.


    Returns:
        DataFrame: Split segments.
    """

    if exclude_linto_overlap:
        num_segments_before_overlap_removal = len(train_data)
        train_data = train_data[~train_data["masc_dialect"].isin(["TN"])]
        train_data = train_data[~train_data["country"].isin(["TN"])]
        logger.info(
            f"Removed {num_segments_before_overlap_removal - len(train_data)} overlapped train segments with LinTo.")

    segments = []
    for _, row in tqdm(train_data.iterrows(), desc="Compiling video segments", unit=" video", total=len(train_data)):
        video_id = row["video_id"]
        wav = row["wav"]

        vtt_file_path = join(dataset_path, "subtitles", f"{video_id}.ar.vtt")
        wav_file_path = join(dataset_path, "audios", wav)  # Assuming the wav files are under 'audios' directory

        if not Path(vtt_file_path).is_file():
            logger.warning(f"No VTT file found for video ID: {video_id}. Skipping...")
            continue

        new_segments = parse_vtt_segments(
            vtt_file=vtt_file_path,
            sample_rate=sample_rate,
            include_transcripts=include_transcripts,
            video_id=video_id,
            wav_file=wav_file_path,
        )
        for seg in new_segments:
            seg["masc_dialect"] = row.get("masc_dialect")
            seg["country"] = row.get("country")
        segments.extend(new_segments)

    return DataFrame.from_records(segments).drop_duplicates(subset="ID")


def prepare_masc(
        dataset_path: Union[str, PathLike],
        manifest_path: Union[str, PathLike],
        add_transcripts: bool = False,
        exclude_linto_overlap: bool = True
) -> None:
    """
    Prepares the Massive Arabic Speech Corpus (MASC) dataset by generating manifest files for
    the train, dev, and test splits. The generated manifests include paths to audio files,
    timestamps, and durations, with optional inclusion of transcripts. If available in the
    dataset metadata, also includes 'masc_dialect' (renamed from 'dialect') and 'country'. For
    dev/test, dialect/country are obtained from *_meta CSVs and merged by video_id.

    Args:
        dataset_path (Union[str, PathLike]): Path to the root directory of the MASC dataset.
            This directory should contain the subdirectories for train, dev, and test splits.
        manifest_path (Union[str, PathLike]): Path to the directory where the generated
            manifest files will be saved. This directory will be created if it does not exist.
        add_transcripts (bool, optional): Whether to include transcript information
            in the manifest files. Defaults to False.
        exclude_linto_overlap (bool, optional): Whether to remove train content that is overlapped with LinTo.

    Raises:
        FileNotFoundError: If the specified dataset_path does not exist.

    """
    logger.info("Compiling Massive Arabic Speech Corpus (MASC) manifests...")
    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"Manifest path: {manifest_path}")

    if not exists(dataset_path):
        logger.error(f"Dataset path {dataset_path} does not exist.")
        raise FileNotFoundError(f"Dataset path {dataset_path} does not exist.")

    makedirs(manifest_path, exist_ok=True)

    for split in ["train", "dev", "test"]:
        logger.info(f"Generating {split} manifest...")
        split_data = get_split_data(dataset_path=dataset_path, split=split, add_transcripts=add_transcripts)
        split_data = filter_existing_files(
            df=split_data,
            wav_column="wav",
        )

        if split == "train":
            split_data = prepare_train_data(
                train_data=split_data,
                dataset_path=dataset_path,
                include_transcripts=add_transcripts,
                sample_rate=DEFAULT_SAMPLE_RATE,
                exclude_linto_overlap=exclude_linto_overlap
            )

        if add_transcripts and "transcript" in split_data.columns:
            # Remove diacritics, punctuation, emojis
            logger.info("Cleaning transcripts...")
            split_data = clean_dataframe_text_column(split_data)

            # Remove rows without transcripts (empty or whitespace only)
            split_data = split_data[split_data["transcript"].str.strip().astype(bool)]

        columns = ["ID", "wav", "start", "end", "duration"]
        if "masc_dialect" in split_data.columns:
            columns.append("masc_dialect")
        if "country" in split_data.columns:
            columns.append("country")
        if add_transcripts:  # Add this conditional check
            columns.append("transcript")

        # Save the manifest file
        data_frame_to_csv(df=split_data[columns], manifest_path=join(manifest_path, f"masc_{split}.csv"))

    logger.info("MASC manifests creation complete.")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Process the Massive Arabic Speech Corpus (MASC).")
    parser.add_argument('--dataset_path', type=str,
                        default='masc', help='Path to the dataset')
    parser.add_argument('--manifest_path', type=str, default='./manifests', help='Path to save the manifest file')
    parser.add_argument('--add_transcripts', action='store_true',
                        help='If set, includes the transcripts for the segments. Used for ASR fine-tuning.')
    parser.add_argument('--exclude_linto_overlap', action='store_true',
                        help='If set, removes overlapped content with LinTo.')
    args = parser.parse_args()

    prepare_masc(
        dataset_path=args.dataset_path,
        manifest_path=args.manifest_path,
        add_transcripts=args.add_transcripts,
        exclude_linto_overlap=args.exclude_linto_overlap
    )
