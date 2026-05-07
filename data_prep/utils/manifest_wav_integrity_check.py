"""
manifest_wav_integrity_check.py

Description:
    This script checks the integrity of WAV files listed in an input CSV manifest and
    generates a cleaned CSV manifest with only valid entries.

Usage:
    python -m data_prep.utils.manifest_wav_integrity_check \
        --input_csv=manifests/train.csv \
        --output_csv=manifests/train_cleaned.csv

Arguments:
    --input_csv   Path to the input CSV manifest file.
    --output_csv  Path to the output cleaned CSV manifest file.
"""


from logging import getLogger

from pandas import DataFrame, read_csv
from tqdm import tqdm

from data_prep import DEFAULT_SAMPLE_RATE
from data_prep.utils.audio import get_total_frames

logger = getLogger(__name__)


def _get_files_frame_counts(df: DataFrame):
    """
    Retrieve the total frame counts for all unique audio files in the DataFrame.

    Args:
        df (DataFrame): A DataFrame containing a 'wav' column with audio file paths.

    Returns:
        dict: A dictionary mapping audio file paths to their total frame counts.
    """
    nb_frames = {}
    for wav in tqdm(df.wav.unique().tolist(), unit=" file", desc = "Reading file "):
        try:
            nb_frames[wav] = get_total_frames(wav)
        except Exception as e:
            logger.warning(f"Skipping file due to error: {wav} - {e}")
            continue
    return nb_frames


def clean_segments(df: DataFrame) -> DataFrame:
    """
    Validate and clean audio segments in the DataFrame by checking their duration and frame integrity.

    Args:
        df (DataFrame): A DataFrame containing audio segment metadata, including 'wav', 'start', 'end', and 'duration'.

    Returns:
        DataFrame: A filtered DataFrame with valid segments.
    """
    filtered_rows = []
    total_dropped = 0
    total_dropped_duration = 0.0

    logger.info("Compiling audios actual frame counts...")
    frame_counts = _get_files_frame_counts(df)

    logger.info("Cleaning segments...")
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Integrity check", unit="segment"):
        wav_file = row['wav']
        start_frame = row['start']
        end_frame = row['end']
        duration = row['duration']

        if duration > 60.0:
            logger.warning(f"Too long: {row['ID']} => {duration}")

        if duration < 1:
            logger.warning(f"Too short: {row['ID']} => {duration}")

        try:
            total_frames = frame_counts.get(wav_file)
            if total_frames is None:
                # Skip segment if the file had errors
                total_dropped += 1
                total_dropped_duration += duration
                continue

            if start_frame >= total_frames:
                # Drop segment if start is beyond total duration
                total_dropped += 1
                total_dropped_duration += duration
                continue
            elif start_frame < total_frames < end_frame:
                # Crop the segment if end is beyond total duration
                row['end'] = total_frames
                total_dropped_duration += (end_frame - total_frames) / DEFAULT_SAMPLE_RATE

            filtered_rows.append(row)
        except FileNotFoundError as e:
            logger.error(f"File not found: {e}")

    logger.info(
        f"Dropped {total_dropped} segments and a total duration dropped of {total_dropped_duration / 3600:.2f} hours."
    )

    filtered_df = DataFrame(filtered_rows, columns=df.columns)
    return filtered_df


if __name__ == "__main__":
    """
    Main script to clean and validate audio segments in a manifest CSV file.
    Accepts input and output file paths as command-line arguments.
    """
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Clean and validate audio segments.")
    parser.add_argument(
        "--input_csv",
        type=str,
        default="/lustre/fswork/projects/rech/slp/uxx18ce/arabic_ssl/manifests/dev.csv",
        help="Path to the input manifest CSV file."
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="/lustre/fswork/projects/rech/slp/uxx18ce/arabic_ssl/manifests/dev_cleaned.csv",
        help="Path to save the cleaned manifest CSV file."
    )

    args = parser.parse_args()

    df = read_csv(args.input_csv)
    filtered_df = clean_segments(df)
    filtered_df.to_csv(args.output_csv, index=False)
    logger.info(f"Cleaned segments saved to: {args.output_csv}")
