import contextlib
import shutil
import subprocess
import wave
from contextlib import closing
from os import PathLike, makedirs
from os.path import exists
from pathlib import Path
from typing import Union, Optional

import numpy as np
from scipy.io.wavfile import write as write_wav
from scipy.signal import resample_poly

from data_prep import DEFAULT_SAMPLE_RATE


def get_total_frames(wav_file: Union[str, PathLike]) -> int:
    """
    Get the total number of frames in a WAV file.

    Args:
        wav_file (str): The path to the WAV file for which the total number of frames 
                        is to be determined.

    Returns:
        int: The total number of frames in the WAV file.

    Raises:
        FileNotFoundError: If the specified WAV file does not exist or the path is incorrect.
        wave.Error: If the file is not a valid WAV file or cannot be opened.

    Example:
        >>> get_total_frames("example.wav")
        441000
    """
    wav_path = Path(wav_file)
    if not wav_path.is_file():
        raise FileNotFoundError(f"Cannot find WAV file: {wav_file}")

    with contextlib.closing(wave.open(str(wav_path), 'r')) as wf:
        return wf.getnframes()


def get_wav_duration(file_path: Union[str, PathLike], target_sample_rate: Optional[int] = None) -> float:
    """
    Get the duration of a WAV file. If the target sample rate of the audio file is specified,
    the read sampling rate will be read and verified against it and raise an error. Otherwise,
    no check will be performed and the duration (in seconds) will be returned.

    Args:
        file_path (Union[str, PathLike]): The path to the WAV file.
        target_sample_rate (Optional[int]): Target sample rate of the wav file.
    Returns:
       duration (float): Duration of the audio in seconds.
    Raises:
        FileNotFoundError: If the specified file does not exist.
    """
    if not exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")

    with closing(wave.open(file_path, 'r')) as f:
        frames = f.getnframes()
        rate = f.getframerate()
        duration = frames / float(rate)

        if target_sample_rate is not None:
            if not target_sample_rate == rate:
                raise ValueError(
                    f"File: {file_path} => Mismatch between target sample rate value {target_sample_rate} and actual sample rate value {rate}.")

        return duration


def get_sample_rate(file_path: Union[str, Path]) -> int:
    """
    Retrieves the sample rate (frame rate) of a WAV file.

    Args:
        file_path (Union[str, Path]): The path to the WAV file.

    Returns:
        int: The sample rate of the WAV file.

    Raises:
        FileNotFoundError: If the specified file does not exist.
        wave.Error: If there is an issue with reading the WAV file.
        ValueError: If the file format is not a valid WAV file.
    """
    file_path = Path(file_path)  # Ensure compatibility with pathlib

    if not file_path.exists():
        raise FileNotFoundError(f"The file {file_path} does not exist.")
    if not file_path.suffix.lower() == ".wav":
        raise ValueError(f"The file {file_path} is not a valid WAV file.")

    try:
        with closing(wave.open(str(file_path), mode="r")) as f:
            return f.getframerate()
    except wave.Error as e:
        raise wave.Error(f"Error reading WAV file {file_path}: {e}")
    except Exception as e:
        raise RuntimeError(
            f"An unexpected error occurred while processing {file_path}: {e}")


def resample_and_convert_to_wav(
        input_audio_file: Union[str, Path],
        output_wav_path: Union[str, Path],
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = 1,
        overwrite: bool = False
) -> None:
    """
    This function is a wrapper around FFMPEG that can be used to either convert a FLAC
    audio file to WAV format with a specified sample rate and number of channels, or simply
    to re-sample an existing WAV file.
    This function works with types compatible with FFMPEG such as WAV, FLAC, and MP3.
    The output directory is created automatically if it does not exist.

    Args:
        input_audio_file (Union[str, Path]): Path to the input audio file (FLAC, MP3, WAV, etc.).
        output_wav_path (Union[str, Path]): Path to save the converted WAV file.
        sample_rate (int, optional): Sample rate for the output WAV file (default is 16000 Hz).
        channels (int, optional): Number of audio channels for the output WAV file (default is mono, 1 channel).
        overwrite (bool, optional): Whether to overwrite the output file if it exists (default is False, meaning it will skip if the file exists).

    Raises:
        subprocess.CalledProcessError: If the `ffmpeg` command fails.
        FileNotFoundError: If the input audio file does not exist.
        ValueError: If invalid sample rate or channel values are provided.

    Examples:
        Convert a FLAC file to WAV format:
        ```python
        resample_and_convert_to_wav("audio/input.flac", "audio/output.wav", sample_rate=16000, channels=1)
        ```
    """
    if shutil.which("ffmpeg") is None:
        raise EnvironmentError(
            "ffmpeg is not installed or not available in the system PATH.")

    if not Path(input_audio_file).exists():
        raise FileNotFoundError(
            f"The input audio file '{input_audio_file}' does not exist.")

    if sample_rate <= 0:
        raise ValueError("Sample rate must be a positive integer.")
    if channels <= 0:
        raise ValueError("Channels must be a positive integer.")

    if Path(output_wav_path).exists() and not overwrite:
        print(f"File '{output_wav_path}' already exists. Skipping conversion.")
        return

    makedirs(Path(output_wav_path).parent, exist_ok=True)

    command = [
        "ffmpeg",
        "-i", str(input_audio_file),
        "-ar", str(sample_rate),
        "-ac", str(channels),
        "-acodec", "pcm_s16le",
        "-loglevel", "quiet",  # Reduce verbosity
        str(output_wav_path)
    ]
    subprocess.run(command, check=True)


def save_wav_from_array(
        array: np.ndarray,
        sr: int,
        target_path: Union[str, Path],
        target_sr: int = 16000,
        overwrite: bool = False,
        check_duration: bool = True,
        tolerance_sec: float = 0.0
):
    """
    Save a numpy audio array to a WAV file with optional resampling and duration verification.

    Args:
        array (np.ndarray): Audio data in [-1, 1] float32 format.
        sr (int): Original sample rate.
        target_path (str or Path): Destination path for the output WAV.
        target_sr (int): Target sample rate for resampling (default: 16000).
        overwrite (bool): Whether to overwrite existing file.
        check_duration (bool): Whether to verify duration after writing.
        tolerance_sec (float): Max duration deviation allowed (default: 0.0s).
    """
    target_path = Path(target_path)
    if target_path.exists() and not overwrite:
        return

    # Resample if needed
    if sr != target_sr:
        array = resample_poly(array, target_sr, sr)

    # Normalize to int16
    array = np.clip(array, -1.0, 1.0)
    array = (array * 32767).astype(np.int16)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    write_wav(str(target_path), target_sr, array)

    # Check duration matches
    if check_duration:
        try:
            actual_frames = get_total_frames(target_path)
            actual_duration = actual_frames / target_sr
            expected_duration = len(array) / target_sr
            if abs(actual_duration - expected_duration) > tolerance_sec:
                raise ValueError(f"Duration mismatch: expected ~{expected_duration:.3f}s, got {actual_duration:.3f}s")
        except Exception as e:
            raise RuntimeError(f"Failed duration check for {target_path}: {e}")
