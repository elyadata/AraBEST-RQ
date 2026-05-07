"""
ClArTTS Dataset Download, Audio Resampling, and CSV Manifest Creation
===================================================================

This script automates the preparation of the ClArTTS dataset by performing the following steps:
  - Downloading (or loading from cache) the ClArTTS dataset from HuggingFace.
  - Extracting audio samples from the dataset.
  - Resampling all audio to a target sampling rate (default: 16 kHz).
  - Saving resampled WAV files to disk.
  - Generating SpeechBrain-compatible CSV manifests for train and test splits.

Reference:
---------
For more details, refer to: https://arxiv.org/abs/2303.00069

Important Notes:
----------------
- The script automatically downloads the dataset from HuggingFace if not present in cache.
- It extracts and resamples audio from the dataset automatically.
- CSV manifests are saved with absolute paths and include:
    ID, wav path, duration (seconds), start frame, end frame, dialect, transcript.

Usage:
------
Command-line:
    python -m data_prep.datasets.clartts \
        --dataset_path /path/to/dataset \
        --manifest_path /path/to/manifest \
        --train_wavs_dir train_wavs \
        --test_wavs_dir test_wavs \
        --target_sample_rate 16000 \
        --delete_cache

Python import:
    from clartts import prepare_clartts
    prepare_clartts(
        dataset_path="/path/to/dataset",
        manifest_path="/path/to/manifest",
        train_wavs_dir="train_wavs",
        test_wavs_dir="test_wavs",
        target_sample_rate=16000,
        delete_cache=True
    )

Arguments:
----------
    --dataset_path    : Path to store the dataset and WAV files.
                        (default: ClArTTS)
    --manifest_path   : Directory to save CSV manifests.
                        (default: ./manifests)
    --train_wavs_dir  : Subdirectory name for resampled train WAVs.
                        (default: wav_train_16khz)
    --test_wavs_dir   : Subdirectory name for resampled test WAVs.
                        (default: wav_test_16khz)
    --target_sample_rate : Sampling rate (Hz) to resample audio (default: 16000)
    --delete_cache    : Delete HuggingFace dataset cache after processing (flag)

Author:
-------
Haroun Elleuch, 2024
"""

import csv
import os
from logging import getLogger
from os import PathLike, makedirs
from os.path import join
from typing import Union

import librosa
import numpy as np
import soundfile as sf
from datasets import load_dataset
from tqdm import tqdm

from data_prep import DEFAULT_SAMPLE_RATE, RegionDialect
from data_prep.utils.io_dirs import cleanup_cache

logger = getLogger(__name__)
_DIALECT = RegionDialect.CLA
_DATASET_URL = "MBZUAI/ClArTTS"


def _process_split(
    split_dataset,
    wavs_dir: Union[str, PathLike],
    manifest_csv: Union[str, PathLike],
    target_sample_rate: int,
) -> None:
    """
    Process a dataset split by extracting audio samples, resampling them
    to a target sampling rate, saving them as WAV files, and generating
    a SpeechBrain-compatible CSV manifest.

    The manifest contains one entry per utterance with frame-level
    start and end indices derived from the resampled waveform.

    Args:
        split_dataset:
            HuggingFace Dataset split (e.g., train or test).
        wavs_dir (Union[str, PathLike]):
            Directory where resampled WAV files will be written.
        manifest_csv (Union[str, PathLike]):
            Path to the CSV manifest file to generate.
        target_sample_rate (int):
            Sampling rate (Hz) to which all audio will be resampled.
    """
    makedirs(wavs_dir, exist_ok=True)

    with open(manifest_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "ID",
            "wav",
            "duration",
            "start",
            "end",
            "dialect",
            "transcript",
        ])

        for sample in tqdm(
            split_dataset,
            desc=f"Processing {os.path.basename(manifest_csv)}",
        ):
            utt_id = sample["file"].replace(".wav", "")
            wav_path = join(wavs_dir, f"{utt_id}.wav")

            # Convert audio to float32
            audio = np.asarray(sample["audio"], dtype=np.float32)
            original_sr = sample["sampling_rate"]

            if audio.ndim != 1:
                raise RuntimeError(
                    f"Audio for {utt_id} is not mono / 1D: shape={audio.shape}"
                )

            if len(audio) == 0:
                raise RuntimeError(f"Empty audio detected before resampling for {utt_id}")

            # Resample if needed
            if original_sr != target_sample_rate:
                audio = librosa.resample(
                    audio,
                    orig_sr=original_sr,
                    target_sr=target_sample_rate,
                )

            if len(audio) == 0:
                raise RuntimeError(f"Empty audio detected after resampling for {utt_id}")

            if not np.isfinite(audio).all():
                raise RuntimeError(f"Non-finite values detected in audio for {utt_id}")

            # Manifest fields computed from resampled audio
            start = 0
            end = len(audio)
            duration = end / target_sample_rate

            if end <= 0:
                raise RuntimeError(f"Invalid end frame for {utt_id}: {end}")

            if duration <= 0:
                raise RuntimeError(f"Invalid duration for {utt_id}: {duration}")

            # Write WAV
            sf.write(wav_path, audio, target_sample_rate)

            # Optional sanity check on written file
            info = sf.info(wav_path)
            if info.frames != end:
                raise RuntimeError(
                    f"Written WAV frame mismatch for {utt_id}: "
                    f"expected {end}, got {info.frames}"
                )
            if info.samplerate != target_sample_rate:
                raise RuntimeError(
                    f"Written WAV sample rate mismatch for {utt_id}: "
                    f"expected {target_sample_rate}, got {info.samplerate}"
                )

            writer.writerow([
                utt_id,
                wav_path,
                duration,
                start,
                end,
                _DIALECT.value,
                sample["text"],
            ])


def prepare_clartts(
    dataset_path: Union[str, PathLike],
    manifest_path: Union[str, PathLike],
    train_wavs_dir: str = "wav_train_16khz",
    test_wavs_dir: str = "wav_test_16khz",
    target_sample_rate: int = DEFAULT_SAMPLE_RATE,
    delete_cache: bool = False
) -> None:
    """
    Prepare SpeechBrain-compatible CSV manifests for the ClArTTS dataset.

    This function downloads or loads from cache the ClArTTS dataset from HuggingFace,
    extracts audio samples, resamples them to a target sampling rate, saves WAV files,
    and generates train and test CSV manifests.

    Each manifest row contains:
        - Utterance ID derived from the original filename
        - Absolute path to the resampled WAV file
        - Utterance duration in seconds
        - Start frame index (always 0)
        - End frame index derived from the resampled waveform length
        - Dialect label
        - Transcript text

    Args:
        dataset_path (Union[str, PathLike]):
            Directory used for dataset cache and WAV output root.
        manifest_path (Union[str, PathLike]):
            Directory where CSV manifests will be saved.
        train_wavs_dir (str):
            Subdirectory name for resampled training WAV files.
        test_wavs_dir (str):
            Subdirectory name for resampled test WAV files.
        target_sample_rate (int, optional):
            Sampling rate (Hz) to which audio is resampled.
            Defaults to DEFAULT_SAMPLE_RATE.
        delete_cache (bool, optional):
            Whether to delete HuggingFace cache after processing.
            Defaults to False.

    Raises:
        OSError: If output directories cannot be created.
    """

    logger.info("Compiling ClArTTS manifests...")
    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"Manifest path: {manifest_path}")
    logger.info(f"Target sample rate: {target_sample_rate} Hz")

    makedirs(dataset_path, exist_ok=True)
    makedirs(manifest_path, exist_ok=True)

    cache_dir = join(dataset_path, "cache")
    try:
        dataset = load_dataset(_DATASET_URL, cache_dir=cache_dir)

        wav_dirs = {
            "train": train_wavs_dir,
            "test": test_wavs_dir,
        }

        for split in ["train", "test"]:
            logger.info(f"Generating {split} manifest...")
            _process_split(
                split_dataset=dataset[split],
                wavs_dir=join(dataset_path, wav_dirs[split]),
                manifest_csv=join(manifest_path, f"clartts_{split}.csv"),
                target_sample_rate=target_sample_rate,
            )

        logger.info("ClArTTS manifests creation complete.")

    finally:
        if delete_cache:
            cleanup_cache(cache_dir=cache_dir)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(
        description="Prepare ClArTTS dataset manifests."
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="ClArTTS",
        help="Path where the dataset and WAV files will be stored.",
    )
    parser.add_argument(
        "--manifest_path",
        type=str,
        default="./manifests",
        help="Path where the manifest CSV files will be saved.",
    )
    parser.add_argument(
        "--train_wavs_dir",
        type=str,
        default="wav_train_16khz",
        help="Directory name for resampled train WAV files.",
    )
    parser.add_argument(
        "--test_wavs_dir",
        type=str,
        default="wav_test_16khz",
        help="Directory name for resampled test WAV files.",
    )
    parser.add_argument(
        "--target_sample_rate",
        type=int,
        default=DEFAULT_SAMPLE_RATE,
        help="Target sampling rate in Hz.",
    )
    parser.add_argument(
        "--delete_cache",
        action="store_true",
        help="Delete the HuggingFace dataset cache after processing",
    )

    args = parser.parse_args()

    prepare_clartts(
        dataset_path=args.dataset_path,
        manifest_path=args.manifest_path,
        train_wavs_dir=args.train_wavs_dir,
        test_wavs_dir=args.test_wavs_dir,
        target_sample_rate=args.target_sample_rate,
        delete_cache=args.delete_cache,
    )