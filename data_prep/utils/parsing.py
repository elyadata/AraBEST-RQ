import re
import xml.etree.ElementTree as ET
from glob import glob
from logging import getLogger
from os import PathLike
from os.path import basename, exists, join
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union
from uuid import uuid4

from pandas import DataFrame
from tqdm import tqdm

from data_prep import DEFAULT_SAMPLE_RATE
from data_prep.utils.audio import (get_total_frames, get_wav_duration,
                                   resample_and_convert_to_wav)
from data_prep.utils.text import clean_text

logger = getLogger(__name__)


def convert_duration(seconds: float) -> str:
    """
    Convert a duration in seconds into a human-readable format of hours, minutes, and seconds.

    Args:
        seconds (float): The duration in seconds to be converted.

    Returns:
        str: The formatted duration as a string in the format "X h, Y m, Z s".
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = round(seconds % 60, 2)
    return f"{hours} h, {minutes} m, {seconds} s"


def records_to_csv(manifest_path: Union[str, PathLike], content: List[Dict]):
    """
    Export a list of dictionaries to a CSV file. Those are the subset manifests.

    Parameters:
        manifest_path (Union[str, PathLike]): The path where the CSV file will be saved.
        content (List[Dict]): The content to be exported, where each dictionary represents a row.
   Raises:
        ValueError: If the content list is empty.

    Returns:
        None
    """
    if len(content) == 0:
        raise ValueError("Content list is empty.")
    manifest_data = DataFrame.from_records(content)
    manifest_data = manifest_data.drop_duplicates()
    manifest_data.to_csv(manifest_path, index=False)


def data_frame_to_csv(df: DataFrame, manifest_path: Union[str, PathLike]) -> None:
    """
    Saves a Pandas DataFrame as a CSV file at the specified location.

    Args
        df (DataFrame):The DataFrame to be saved as a CSV file.
        manifest_path (Union[str, PathLike]):The directory where the CSV file should be saved.
            This must be an existing path.

    Raises:
        ValueError: If the provided DataFrame is empty.

    Returns:
        None
    """
    if df.empty:
        raise ValueError(
            "The provided DataFrame is empty and cannot be saved.")

    df.to_csv(manifest_path, index=False)


def remove_duplicates(starting_point_data: Union[DataFrame, List[Dict]], data_pool: DataFrame) -> DataFrame:
    """
    Remove rows from the data pool that have duplicate 'ID' values already present in the starting point data.

    Args:
        starting_point_data (Union[DataFrame, List[Dict]]): The starting dataset, either as a DataFrame or a list of records.
                                                      Each record or row must contain an 'ID' column.
        data_pool (DataFrame): The pool of additional data to filter, which must also contain an 'ID' column.

    Returns:
        DataFrame: A DataFrame containing only the rows from the data pool where 'ID' is not present in the starting point data.

    Raises:
        ValueError: If either input is missing the 'ID' column.
    """
    # Convert starting_point_data to DataFrame if it is a list
    if isinstance(starting_point_data, list):
        starting_point_data = DataFrame(starting_point_data)

    # Validate that both inputs contain the 'ID' column
    if 'ID' not in starting_point_data.columns:
        raise ValueError(
            "The starting_point_data must contain an 'ID' column.")
    if 'ID' not in data_pool.columns:
        raise ValueError("The data_pool must contain an 'ID' column.")

    # Filter data_pool by excluding rows with 'ID' values present in starting_point_data
    filtered_data = data_pool[~data_pool['ID'].isin(starting_point_data['ID'])]

    return filtered_data


def compile_records_from_file_list(
        files: List[str],
        dataset_path: Union[str, PathLike],
        assumed_sample_rate: int = DEFAULT_SAMPLE_RATE,
        dialect: Optional[str] = None,
        id_strategy: Union[str, None] = None
) -> List[Dict]:
    """
    Compiles the records for a list of WAV files by extracting relevant information such as ID,
    file path, duration, and start and end times. It processes the files and returns a list of
    dictionaries formatted for CSV output.

    Args:
        files (List[str]): List of filenames of the audio files to process.
        dataset_path (Union[str, PathLike]): Path to the dataset directory containing the WAV files,
            or the root directory of the dataset if the files are listed by their relative paths.
        assumed_sample_rate (int): Assumed sample rate of the audio files. Used for consistency checks
            and calculating the end time of audio segments.
        dialect (Optional[str]): Dialect of the dataset. If specified, this value is added to each
            record to indicate the dialect of the corresponding WAV file.
        id_strategy (Union[str, None]): Segment ID generation strategy. if `UUID` or `FILENAME`, will use those
            strategies. Else, it will use the file path.
    Returns:
        List[Dict]: A list of dictionaries, where each dictionary represents a row in the manifest CSV.
    """
    records = []
    for file in tqdm(files, desc="Compiling records", unit="file"):
        wav = join(dataset_path, file)
        duration = get_wav_duration(wav, assumed_sample_rate)
        if id_strategy.lower() == "uuid":
            segment_id = uuid4()
        elif id_strategy.lower() == "filename":
            segment_id = basename(file).split('.')[0]
        else:
            segment_id = file.replace(
                "dataset/", "").replace("/", "_").replace(".wav", "")
        entry = {
            "ID": segment_id,
            "wav": wav,
            "duration": duration,
            "start": 0,
            "end": int(assumed_sample_rate * duration)
        }
        if dialect is not None:
            entry["dialect"] = dialect
        records.append(entry)
    return records


def parse_xml(
        xml_file: Union[str, PathLike],
        wav_directory: Union[str, PathLike],
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        parse_text: bool = False,
) -> List[dict]:
    """
    Parses a QASR / MGB-2 XML file and extracts segments as a list of dictionaries.

    Args:
        wav_directory: Location of wav files.
        xml_file (Union[str, PathLike]): Path to the XML file.
        sample_rate (int): The sample rate to convert start and end times to samples.
        parse_text (bool): Whether to parse and include transcript text in the records.

    Returns:
        List[dict]: A list of dictionaries representing the parsed segments.

    Raises:
        FileNotFoundError: If the XML file does not exist.
    """
    if not exists(xml_file):
        raise FileNotFoundError(f"File {xml_file} does not exist.")

    tree = ET.parse(xml_file)
    root = tree.getroot()

    # Extract general metadata for the recording
    recording = root.find("./head/recording")
    base_filename = recording.attrib["filename"]

    # Initialize list for records
    records = []

    # Extract segments from the XML body
    for segment in root.findall("./body/segments/segment"):
        start_time = float(segment.attrib["starttime"])
        end_time = float(segment.attrib["endtime"])

        # Concatenate all words in the segment (if parse_text is True)
        transcript = None
        if parse_text:
            text_elements = [el.text for el in segment.findall(
                "element") if el.attrib.get("type") == "word"]
            transcript = " ".join(text_elements)

            logger.debug("Cleaning parsed transcripts...")
            transcript = clean_text(transcript)
        # Add a record for this segment
        record = {
            "ID": f"{base_filename}_{segment.attrib['id']}",
            "wav": join(wav_directory, f"{base_filename}.wav"),
            "start": int(start_time) * sample_rate,
            "end": int(end_time) * sample_rate,
            "duration": round(end_time - start_time, 4),
        }
        if parse_text:
            record["transcript"] = transcript

        records.append(record)

    if not records:
        raise ValueError(f"No segments found in XML file: {xml_file}")

    return records


def map_wav_file_and_verify(filename: str, wav_path: Union[str, PathLike]) -> str:
    """
    Maps the filename to a full .wav path and verifies if the file exists.

    Args:
        wav_path: Path to the directory where the WAV file is located.
        filename (str): The base filename to be mapped to a .wav file.

    Returns:
        str: The full path to the .wav file.

    Raises:
        FileNotFoundError: If the .wav file does not exist.
    """
    wav_path = join(wav_path, f"{filename}.wav")
    if not exists(wav_path):
        raise FileNotFoundError(f"File does not exist: {wav_path}")
    return wav_path


def resample_dataset_and_compile_segments(
        original_audio_path: Union[str, PathLike],
        resampled_audio_path: Union[str, PathLike],
        dialect: Optional[str] = None,
        input_audio_extension: str = "wav"
) -> List[Dict]:
    """
    Resamples audio files from the original dataset, saves them in the specified resampled path,
    and compiles metadata for each resampled segment.

    This function reads audio files from the `original_audio_path`, resamples them using the
    `resample_and_convert_to_wav` function, and saves the resampled files in `resampled_audio_path`.
    It then compiles metadata for each resampled audio file, including the file ID, path, duration,
    and dialect information.

    Args:
        original_audio_path (Union[str, PathLike]): Path to the directory containing the original audio files.
        resampled_audio_path (Union[str, PathLike]): Path to the directory where the resampled files will be saved.
        dialect (Optional[str]): Dialect label to associate with each audio file. Default is `None`.
        input_audio_extension (str): Extension of the original audio files (e.g., 'wav', 'flac').
                                     Default is 'wav'.

    Returns:
        List[Dict]: A list of records.
    Raises:
        AssertionError: If the number of input files does not match the number of resampled files.
    """
    records = []
    input_files = glob(join(original_audio_path, f"*.{input_audio_extension}"))
    for input_file in tqdm(input_files, desc="Resampling audio", unit=" file"):
        new_file = join(resampled_audio_path, input_file.split(
            "/")[-1].replace(input_audio_extension, "wav"))
        resample_and_convert_to_wav(
            input_audio_file=input_file,
            output_wav_path=new_file,
            overwrite=False
        )
        duration = get_wav_duration(new_file)
        segment = {
            "ID": basename(input_file).replace(f".{input_audio_extension}", ""),
            "wav": new_file,
            "dialect": dialect,
            "start": 0,
            "end": int(duration * DEFAULT_SAMPLE_RATE),
            "duration": duration,
        }
        records.append(segment)

    # Sanity check
    new_files = glob(join(resampled_audio_path, "*.wav"))
    assert len(input_files) == len(
        new_files), f"File number mismatch input files: {len(input_files)} Vs. output files {len(new_files)}."

    return records


def parse_vtt_segments(
        vtt_file: Union[str, PathLike],
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        include_transcripts: bool = False,
        video_id: Optional[str] = None,
        wav_file: Optional[Union[str, PathLike]] = None,
) -> List[Dict[str, Union[int, float, str]]]:
    """
    Parses a VTT file to extract start, end, duration, and transcript details.

    Args:
        vtt_file (Union[str, Path]): Path to the VTT file.
        sample_rate (int): Sample rate to calculate start and end in samples.
        include_transcripts (bool): Whether to include the transcripts from the captions.
        video_id (Optional[str]): Video ID to use for segment identification.
        wav_file (Optional[Union[str, Path]]): Path to the associated WAV file.

    Returns:
        List[Dict[str, Union[int, float, str]]]: A list of dictionaries containing:
            - ID (str): A unique segment ID.
            - start (int): Start time in samples.
            - end (int): End time in samples.
            - duration (float): Duration in seconds.
            - transcript (str): Text for the segment. (If `include_transcripts` is True)

    Raises:
        FileNotFoundError: If the VTT file or WAV file is not found.
    """
    vtt_file = Path(vtt_file)
    if not vtt_file.is_file():
        raise FileNotFoundError(f"Cannot find file: {vtt_file}")

    # Get total duration in frames if wav_file is provided
    total_frames = None
    if wav_file:
        wav_file = Path(wav_file)
        total_frames = get_total_frames(wav_file)

    segments = []

    def timestamp_to_frames(timestamp: str, sample_rate: int) -> int:
        try:
            hours, minutes, seconds = timestamp.split(":")
            seconds, milliseconds = seconds.split(".")
            total_seconds = int(hours) * 3600 + int(minutes) * \
                            60 + int(seconds) + int(milliseconds) / 1000
            return int(total_seconds * sample_rate)
        except ValueError:
            return 0

    with open(vtt_file, 'r', encoding='utf-8') as f:
        content = f.read()

    content = re.sub(r"^(WEBVTT.*\n)+", "", content)
    entries = content.strip().split('\n\n')

    for entry in entries:
        lines = entry.splitlines()

        timestamp_line = lines[0]
        match = re.match(
            r"(\d{1,2}:\d{2}:\d{2}\.\d{3}) --> (\d{1,2}:\d{2}:\d{2}\.\d{3})", timestamp_line)

        if not match:
            continue

        start_timestamp, end_timestamp = match.groups()
        start_frame = timestamp_to_frames(start_timestamp, sample_rate)
        end_frame = timestamp_to_frames(end_timestamp, sample_rate)

        if start_frame == 0 or end_frame == 0:
            continue

        # Validate against total frames
        if total_frames is not None:
            if start_frame >= total_frames:
                # Removing wrong segments
                continue
            if start_frame < total_frames < end_frame:
                # Capping long segments
                end_frame = total_frames

        duration = (end_frame - start_frame) / sample_rate

        entry = {
            "start": start_frame,
            "end": end_frame,
            "duration": duration,
        }

        if video_id:
            entry["ID"] = f"{video_id}_{start_frame}_{end_frame}"

        if wav_file:
            entry["wav"] = wav_file

        if include_transcripts:
            transcript = " ".join(lines[1:]).strip()
            entry["transcript"] = transcript

        segments.append(entry)

    return segments


def parse_stm_file(
    stm_path: str,
    wav_dir: str,
    sample_rate: int = 16000,
    text_field: str = "words",
    text_proc: Optional[Callable[[str], str]] = None,
    dialect: Optional[str] = None,
) -> List[Dict]:
    """
    Parse one STM file into a list of SpeechBrain-style records.

    Args:
        stm_path (str): Path to a .stm file.
        wav_dir (str): Directory containing wav files.
        sample_rate (int): Audio sample rate (default 16000).
        text_field (str): Column name to store transcription text (default "words").
        text_proc (Callable, optional): Function to preprocess text before saving.
        dialect (str): Dialect or language of the dataset.

    Returns:
        List[Dict]: Parsed records.
    """
    records: List[Dict] = []
    with open(stm_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith(";"):
                continue

            parts = line.strip().split(maxsplit=6)
            if len(parts) < 7:
                continue

            rec_id, channel, spk_id, start, stop, labels, transcript = parts
            start_f, stop_f = float(start), float(stop)
            duration = stop_f - start_f

            # convert to sample indices
            start_samp = int(start_f * sample_rate)
            stop_samp = int(stop_f * sample_rate)

            wav_path = join(wav_dir, f"{rec_id}.wav")
            seg_id = f"{rec_id}_{start_samp}_{stop_samp}"

            # preprocess text if function is provided
            if text_proc is not None:
                transcript = text_proc(transcript)

            record = {
                "ID": seg_id,
                "duration": duration,
                "wav": wav_path,
                "start": start_samp,
                "stop": stop_samp,
                "spk_id": spk_id,
                text_field: transcript.strip(),
            }
            if dialect is not None:
                record["dialect"] = dialect

            records.append(record)
    return records


def combine_stms_to_csv(
    stm_files: List[str],
    wav_dir: str,
    csv_out: str,
    sample_rate: int = 16000,
    text_field: str = "words",
    text_proc: Optional[Callable[[str], str]] = None,
    dialect: Optional[str] = None,
) -> List[Dict]:
    """
    Parse multiple STM files and combine into one SpeechBrain CSV.

    Args:
        stm_files (List[str]): List of .stm file paths.
        wav_dir (str): Folder containing wav files.
        csv_out (str): Output CSV path.
        sample_rate (int): Audio sample rate (default 16000).
        text_field (str): Column name to store transcription text (default "words").
        text_proc (Callable, optional): Function to preprocess text before saving.
        dialect (str): Dialect or language of the dataset.
    Returns:
        List[Dict]: All parsed records from all STM files.
    """
    all_records: List[Dict] = []
    for stm_path in stm_files:
        recs = parse_stm_file(stm_path, wav_dir, sample_rate, text_field, text_proc, dialect)
        all_records.extend(recs)

    if not all_records:
        raise ValueError("No STM records found in provided files")

    records_to_csv(manifest_path=csv_out, content=all_records)

    logger.info(f"Combined {len(all_records)} segments from {len(stm_files)} STM files → {csv_out}")
    return all_records
