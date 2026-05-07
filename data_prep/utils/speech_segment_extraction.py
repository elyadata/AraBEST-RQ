"""
==============================================================================
Voice Activation Detection script

This script processes a list of WAV files, applies segment merging based on time
thresholds, filters segments by minimum duration, and exports the results to a CSV file.
It uses the Silero VAD model to detect speech segments and merge them when they are
closer than a specified threshold.

Note: The script also handles files with no speech and ensures efficient processing
by skipping previously processed files if a CSV output already exists.

To run this script: execute the following command:
`python script.py <list_of_wav_files> <output_csv_file> [--sample_rate <rate>] [--threshold <time_threshold>] [--min_duration <min_duration>] [--device <cpu/cuda>]`

Author:
-------
Haroun Elleuch, 2024
==============================================================================
"""

import csv
from argparse import ArgumentParser
from logging import getLogger
from os import PathLike
from os.path import splitext
from pathlib import Path
from typing import Any, Dict, List, Union

import torch
from pandas import read_csv
from pandas.errors import EmptyDataError
from silero_vad import get_speech_timestamps, load_silero_vad, read_audio
from tqdm import tqdm

from data_prep import DEFAULT_SAMPLE_RATE
from data_prep.utils.audio import get_wav_duration
from data_prep.utils.parsing import convert_duration
from data_prep.utils.stats import get_total_manifest_duration

logger = getLogger(__name__)


def merge_segments(segments: List[Dict[str, Any]], threshold: float) -> List[Dict[str, Any]]:
    """
    Merge segments that are closer than the given threshold.

    Args:
        segments (List[Dict[str, Any]]): List of segments with 'start', 'end', and 'duration'.
        threshold (float): Time threshold to merge segments.

    Returns:
        List[Dict[str, Any]]: List of merged segments.
    """
    if not segments:
        return []

    merged_segments = []
    current_segment = segments[0]

    for next_segment in segments[1:]:
        if next_segment['start'] - current_segment['end'] < threshold:
            current_segment['end'] = next_segment['end']
            current_segment['duration'] = current_segment['end'] - current_segment['start']
        else:
            merged_segments.append(current_segment)
            current_segment = next_segment

    merged_segments.append(current_segment)
    return merged_segments


def process_wav_files(
        file_list: List[Union[str, PathLike]],
        output_csv_file: Union[str, PathLike],
        assumed_sample_rate: int = DEFAULT_SAMPLE_RATE,
        threshold: float = 0.250,
        min_duration: float = 0.5,
        device: Union[str, torch.device] = "cpu",
        dialect: str = ""   # <-- NEW PARAM
) -> None:
    """
    Processes a list of WAV files, applies segment merging based on time thresholds,
    filters segments by minimum duration, and exports the results to a CSV file.

    Args:
        file_list (list of str or PathLike):
            A list of absolute paths to WAV files to be processed.

        output_csv_file (str or PathLike):
            Path to the CSV file where the processed segment metadata will be saved.

        assumed_sample_rate (int, optional):
            The expected sample rate for the WAV files. Defaults to DEFAULT_SAMPLE_RATE.

        threshold (float, optional):
            A time threshold (in seconds) for merging speech segments. Defaults to 0.250.

        min_duration (float, optional):
            The minimum duration (in seconds) required for a segment to be kept.
            Defaults to 0.5.

        device (str or torch.device, optional):
            The device used for computation. Defaults to "cpu".

        dialect (str, optional):
            If not an empty string, a column "dialect" will be added to the output CSV
            with this value for all rows. Defaults to "".

    Returns:
        None
    """

    if device in ["cpu", torch.device("cpu")]:
        logger.warning("Using CPU. This may slow down processing. Consider using a GPU for this operation.")

    model = load_silero_vad().to(device)
    all_durations = []
    total_audio_duration = 0
    total_speech_duration = 0
    total_segments = 0
    files_without_speech = 0

    # check if an output_csv is not already existing. If one already exists, skip files processed.
    if Path(output_csv_file).is_file():
        logger.warning(f"A segmentation CSV already exists: {output_csv_file}. Will skip files already processed.")
        try:
            processed = read_csv(output_csv_file)
            file_list = [f for f in file_list if f.endswith('.wav') and f.split(
                "/")[-1] not in processed["wav"].unique().tolist()]
            open_mode = 'a'  # append to the existing file
            write_header = False  # No need to write the header
        except EmptyDataError as error:
            logger.warning(f"Found manifest is empty, will overwrite. {error}")
            open_mode = 'w'
            write_header = True
    else:
        open_mode = 'w'
        write_header = True

    fieldnames = ['wav', 'ID', 'start', 'end', 'duration', 'dialect']

    with open(output_csv_file, open_mode, newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        if write_header:
            writer.writeheader()

        for file_path in tqdm(file_list, desc="Processing files", unit="file"):
            filename = file_path.split("/")[-1]
            try:
                wav = read_audio(file_path).to(device)
                total_audio_duration += get_wav_duration(file_path=file_path, target_sample_rate=assumed_sample_rate)
                speech_timestamps = get_speech_timestamps(wav, model)
                if not speech_timestamps:
                    logger.warning(f"No speech in {filename}")
                    files_without_speech += 1
                    continue

                utterances = [{'start': utt['start'], 'end': utt['end'],
                               'duration': (utt['end'] - utt['start']) / assumed_sample_rate}
                              for utt in speech_timestamps]
                cleaned = merge_segments(utterances, threshold)
                cleaned = [utt for utt in cleaned if utt['duration'] >= min_duration]

                total_speech_duration += sum(utt['duration'] for utt in cleaned)
                total_segments += len(cleaned)
                all_durations.extend([segment['duration'] for segment in cleaned])

                for segment in cleaned:
                    segment_id = f"{splitext(filename)[0]}_{segment['start']:.2f}_{segment['end']:.2f}"
                    row = {
                        'wav': file_path,
                        'ID': segment_id,
                        'start': segment['start'],
                        'end': segment['end'],
                        'duration': segment['duration'],
                        'dialect': dialect if dialect else ""   # always present
                    }
                    writer.writerow(row)

                csvfile.flush()

            except Exception as e:
                logger.error(f"Error processing file {filename}: {e}")

    logger.info(f"Total processed audio duration: {convert_duration(total_audio_duration)}.")
    logger.info(f"Total processed speech duration: {convert_duration(total_speech_duration)}.")
    logger.info(f"Total segments: {total_segments}.")
    logger.info(f"Files without speech: {files_without_speech}.")
    logger.info(f"Total manifest duration: {get_total_manifest_duration(output_csv_file)}.")


if __name__ == "__main__":
    parser = ArgumentParser(description="Process WAV files to extract and merge speech segments.")
    parser.add_argument('file_list', type=str, nargs='+', help="List of WAV files or a directory containing WAV files")
    parser.add_argument('output_csv_file', type=str, help="Path to the output CSV file")
    parser.add_argument('--sample_rate', type=int, default=DEFAULT_SAMPLE_RATE, help="Assumed sample rate")
    parser.add_argument('--threshold', type=float, default=0.250, help="Threshold for merging segments (in seconds)")
    parser.add_argument('--min_duration', type=float, default=0.5,
                        help="Minimum duration of segments to keep (in seconds)")
    parser.add_argument(
        '--device',
        type=str,
        choices=['cpu', 'cuda'],
        default='cpu',
        help="Device for computation (CPU or GPU)")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    process_wav_files(
        args.file_list,
        args.output_csv_file,
        assumed_sample_rate=args.sample_rate,
        threshold=args.threshold,
        min_duration=args.min_duration,
        device=args.device
    )
