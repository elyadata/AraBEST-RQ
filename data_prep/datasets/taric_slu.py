"""
TARIC-SLU Segment Compilation and Manifest Creation Script
===================================================================

This script prepares the TARIC-SLU dataset for ASR and SLU donwstream tasks.

Reference:
----------
For more details, refer to the paper: https://aclanthology.org/2024.lrec-main.1357/
The dataset is downloadable by following this link: https://demo-lia.univ-avignon.fr/taric-dataset/

Important Notes:
----------------
- This script assumes that you have already downloaded and extracted the TARIC-SLU dataset.

Usage:
------
    python -m data_prep.datasets.taric_slu --dataset_path /path/to/dataset --manifest_path /path/to/manifest [--asr_only]


Arguments:
----------
    --dataset_path  : Path to the dataset containing audio files
                    (default: dataset/MediaSpeech_AR)
    --manifest_path : Directory to save the generated CSV manifest files
                    (default: ./manifests)
    --asr_only      : Whether to prepare a manifest for ASR only.
                    (default: False)


Author:
-------
Haroun Elleuch, 2024
"""

import re
from logging import getLogger
from os import PathLike, makedirs
from os.path import join
from typing import Union

from pandas import DataFrame, read_csv

from data_prep import CountryDialect
from data_prep import DEFAULT_SAMPLE_RATE
from data_prep.utils.audio import get_total_frames, get_wav_duration
from data_prep.utils.text import clean_dataframe_text_column
from model.data_prep.utils.parsing import data_frame_to_csv
from model.data_prep.utils.text import remove_diacritics

logger = getLogger(__name__)

_DIALECT = CountryDialect.TUN


def _clean_slu(text: str) -> str:
    """
    Removes the initial speech act tag (e.g., '<directives_query>') from the slu annotation.

    This function finds and removes the first tag at the beginning of the string
    and any whitespace that immediately follows it.

    Args:
        text (str): The annotated slu string.

    Returns:
        str: The slu string without the initial speech act tag.
    """
    return re.sub(r"^<[^>]+>\s*", "", text, count=1).strip()


def _extract_speech_act(transcript: str) -> str:
    """
    Extracts the speech act tag from the beginning of the transcript.

    The speech act is expected to be the first tag in the form <tag_name>.
    Raises a ValueError if no such tag is found at the start of the transcript.

    Args:
        transcript (str): The annotated transcript string.

    Returns:
        str: The speech act tag without angle brackets.

    Raises:
        ValueError: If no valid speech act tag is found at the beginning.
    """
    match = re.match(r"<([^>]+)>", transcript.strip())
    if not match:
        raise ValueError(f"No speech act tag found at start of transcript: {transcript}")
    return match.group(1)


def _clean_asr_transcript(text: str) -> str:
    """
    Removes all annotation tags (<...>), pause markers (>), and normalizes whitespace.

    This function prepares a clean transcript suitable for ASR tasks.

    Args:
        text (str): The input transcript string.

    Returns:
        str: The cleaned transcript.
    """
    text_no_tags = re.sub(r"<[^>]+>", "", text)
    text_no_markers = text_no_tags.replace('>', '')
    normalized_text = re.sub(r'\s+', ' ', text_no_markers)
    return normalized_text.strip()


def parse_split_csv(dataset_path: Union[str, PathLike], split: str, asr_only: bool = False) -> DataFrame:
    """
    Parses the TARIC-SLU CSV files, cleans and processes the data to prepare it for
    use with SpeechBrain pipelines.

    Args:
        dataset_path (Union[str, PathLike]): The root directory containing the dataset and audio files.
        split (str): The data split to process ('train', 'dev', or 'test').
        asr_only (bool, optional): If True, only returns columns needed for ASR training (ID, wav, dialect, transcript).
                                   If False (default), includes SLU and speech act columns.

    Returns:
        DataFrame: A processed pandas DataFrame with selected columns, ready for use with SpeechBrain.
    """
    failed_files = []

    def _make_wav_path(row):
        parts = row["ID"].split("_")
        filename = f'{row["ID"]}_{float(parts[-2])}_{float(parts[-1])}.wav'
        return join(dataset_path, "TN", filename)

    def _add_audio_metadata(row):
        wav_path = row["wav"]
        try:
            total_frames = get_total_frames(wav_path)
            wav_duration = get_wav_duration(file_path=wav_path, target_sample_rate=DEFAULT_SAMPLE_RATE)
            row["start"] = 0
            row["end"] = total_frames
            row["duration"] = wav_duration
        except Exception:
            failed_files.append(wav_path)
            return None  # Signal to drop this row
        return row

    csv_file = join(dataset_path, f"{split}_TARIC_SLU.csv")
    df = read_csv(csv_file)

    original_transcript = df["transcript"].copy().apply(remove_diacritics)

    df["dialect"] = _DIALECT
    df["wav"] = df.apply(_make_wav_path, axis=1)

    df["speech_act"] = original_transcript.apply(_extract_speech_act)
    df["slu"] = original_transcript.apply(_clean_slu)
    df["transcript"] = original_transcript.apply(_clean_asr_transcript)

    df = df.apply(_add_audio_metadata, axis=1)
    df = df.dropna(subset=["wav", "duration", "end"])  # Drop rows where metadata failed

    columns = ["ID", "wav", "dialect", "transcript", "start", "end", "duration"]
    if not asr_only:
        columns += ["slu", "speech_act"]

    df = df.drop_duplicates(subset="ID")
    df = clean_dataframe_text_column(df)

    if failed_files:
        logger.warning(f"{len(failed_files)} audio files were skipped due to processing errors.")
        for path in failed_files:
            logger.warning(f" - Failed to process: {path}")

    return df[columns]


def prepare_taric_slu(
        dataset_path: Union[str, PathLike],
        manifest_path: Union[str, PathLike],
        asr_only: bool = False
) -> None:
    logger.info("Compiling TARIC-SLU manifests...")
    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"Manifest path: {manifest_path}")
    if asr_only:
        logger.info(f"ASR-only mode.")

    makedirs(manifest_path, exist_ok=True)

    for split in ["Train", "Dev", "Test"]:
        logger.info(f"Generating {split} manifest...")
        split_df = parse_split_csv(dataset_path=dataset_path, split=split)
        data_frame_to_csv(df=split_df, manifest_path=join(manifest_path, f"taric_slu_{split.lower()}.csv"))

    logger.info("TARIC-SLU manifests creation complete.")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Process the MediaSpeech (AR) corpus.")
    parser.add_argument('--dataset_path', type=str,
                        default='TARIC_SLU', help='Path to the dataset')
    parser.add_argument('--manifest_path', type=str, default='./manifests', help='Path to save the manifest file')
    parser.add_argument('--asr_only', action='store_true', help='Whether to prepare a manifest for ASR only.')
    args = parser.parse_args()

    prepare_taric_slu(
        dataset_path=args.dataset_path,
        manifest_path=args.manifest_path,
        asr_only=args.asr_only
    )
