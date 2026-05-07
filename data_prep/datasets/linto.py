"""
LinTO Speech Dataset Manifest Creation Script
===================================================================
This script processes audio data from the LinTO dataset hosted on HuggingFace by:
    - Downloading and extracting audio arrays from the dataset.
    - Saving audio files as WAV with a unified sample rate (e.g., 16 kHz).
    - Automatically resampling files if their original sample rate differs.
    - Creating CSV manifest files compatible with SpeechBrain-style recipes.

Reference:
---------
The dataset is available at: https://huggingface.co/datasets/linagora/linto-dataset-audio-ar-tn

Usage:
------
Run the script from the command line:
    python -m data_prep.datasets.linto \
        --output_dir /path/to/output \
        --add_transcripts \
        --sample_rate 16000

Arguments:
----------
  --output_dir       : Path to store extracted WAVs and manifest CSVs.
  --add_transcripts  : Whether to include transcript text in the manifest (optional flag).
  --sample_rate      : Target sample rate (default: 16000 Hz).
  --hf_dataset_path  : HuggingFace dataset identifier (default: linagora/linto-dataset-audio-ar-tn)

Notes:
------
- WAV file names are shortened using SHA-1 hashes for portability and length safety.
- The transcript text (if included) is stored as a column in the manifest, not in separate files.
- This script ensures duration consistency between saved WAVs and metadata.
- Default dialect tag is CountryDialect.TUN (Tunisian Arabic).

Author:
-------
Haroun Elleuch, 2024
"""
import hashlib
import logging
from pathlib import Path
from typing import Union

import numpy as np
from datasets import load_dataset
from torch import Tensor
from tqdm import tqdm

from data_prep import DEFAULT_SAMPLE_RATE, CountryDialect
from data_prep.utils.audio import get_total_frames, save_wav_from_array
from data_prep.utils.parsing import records_to_csv

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

_DIALECT = CountryDialect.TUN


def _shorten_id(id_str: str) -> str:
    return hashlib.sha1(id_str.encode()).hexdigest()[:16]


def _sanitize_audio(array):
    """
    Ensure audio is:
    - mono
    - float32
    - normalized to [-1, 1]
    Returns a NumPy array (SpeechBrain-safe).
    """
    # Torch → NumPy
    if isinstance(array, Tensor):
        array = array.detach().cpu().numpy()

    # Handle (channels, samples) → mono
    if array.ndim == 2:
        array = array.mean(axis=0)

    # Force float32
    array = array.astype(np.float32, copy=False)

    # Normalize if needed
    max_val = np.max(np.abs(array))
    if max_val > 1.0:
        array = array / max_val

    return array


def _decode_audio(example_audio):
    """
    Decode audio in a backward-compatible way.

    Returns:
        audio_array (np.ndarray)
        sample_rate (int)
    """
    if hasattr(example_audio, "get_all_samples"):
        audio = example_audio.get_all_samples()
        return audio.data, audio.sample_rate

    return example_audio["array"], example_audio["sampling_rate"]


def prepare_hf_linto(
    output_dir: Union[str, Path],
    manifest_path: Union[str, Path],
    add_transcripts: bool = True,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    hf_dataset_path: str = "linagora/linto-dataset-audio-ar-tn",
):
    """
    Prepare the LinTO Speech Dataset and generate segment-level manifests.
    """
    dataset = load_dataset(hf_dataset_path)

    output_dir = Path(output_dir)
    manifests_dir = Path(manifest_path)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    for split in ["train", "test"]:
        logger.info(f"Processing split: {split}")

        split_data = dataset[split]
        audio_out_dir = output_dir / f"{split}_16k"
        audio_out_dir.mkdir(parents=True, exist_ok=True)

        manifest_rows = []

        for idx, example in enumerate(
            tqdm(split_data, desc=f"Extracting {split}")
        ):
            try:
                audio_array, original_sr = _decode_audio(example["audio"])
                audio_array = _sanitize_audio(audio_array)
            except Exception as e:
                logger.warning(f"Failed to decode audio at index {idx}: {e}")
                continue

            raw_id = f"{example.get('audio_id', 'unk')}_{split}_{idx}"
            audio_id = _shorten_id(raw_id)
            out_wav_path = audio_out_dir / f"{audio_id}.wav"

            try:
                save_wav_from_array(
                    array=audio_array,
                    sr=original_sr,
                    target_path=out_wav_path,
                    target_sr=sample_rate,
                    overwrite=False,
                )
            except Exception as e:
                logger.warning(f"Failed to save {out_wav_path}: {e}")
                continue

            try:
                num_frames = get_total_frames(out_wav_path)
            except Exception as e:
                logger.warning(f"Could not read {out_wav_path}: {e}")
                continue

            for segment in example.get("segments", []):
                start_sec = segment["start"]
                end_sec = segment["end"]

                start_frame = int(start_sec * sample_rate)
                end_frame = int(end_sec * sample_rate)

                if start_frame >= num_frames:
                    logger.warning(
                        f"Skipping OOB segment in {audio_id}: "
                        f"start={start_frame}, total={num_frames}"
                    )
                    continue

                if end_frame > num_frames:
                    logger.warning(
                        f"Cropping segment in {audio_id}: "
                        f"end={end_frame} > total={num_frames}"
                    )
                    end_frame = num_frames
                    end_sec = end_frame / sample_rate

                if end_frame <= start_frame:
                    logger.warning(
                        f"Skipping invalid segment in {audio_id}: "
                        f"start={start_frame}, end={end_frame}"
                    )
                    continue

                row = {
                    "ID": f"{raw_id}_{start_sec:.2f}_{end_sec:.2f}",
                    "wav": str(out_wav_path.resolve()),
                    "start": start_frame,
                    "end": end_frame,
                    "duration": end_sec - start_sec,
                    "dialect": _DIALECT,
                }

                if add_transcripts:
                    row["transcript"] = segment.get("transcript", "").strip()

                manifest_rows.append(row)

        out_manifest_path = manifests_dir / f"linto_{split}.csv"
        records_to_csv(out_manifest_path, manifest_rows)

        logger.info(
            f"Saved {split} manifest to {out_manifest_path} "
            f"({len(manifest_rows)} segments)"
        )

    logger.info("LinTO manifest creation complete.")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(
        description="Prepare LinTO dataset from HuggingFace.")
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Path to store extracted WAVs.",
    )
    parser.add_argument(
        "--manifest_path",
        type=str,
        default="./manifests",
        help="Path to save manifest CSVs.",
    )
    parser.add_argument(
        "--add_transcripts",
        action="store_true",
        help="Include transcripts in the manifest.",
    )
    parser.add_argument(
        "--sample_rate",
        type=int,
        default=DEFAULT_SAMPLE_RATE,
        help="Target sample rate for WAV files.",
    )
    parser.add_argument(
        "--hf_dataset_path",
        type=str,
        default="linagora/linto-dataset-audio-ar-tn",
        help="HuggingFace dataset identifier or local path.",
    )

    args = parser.parse_args()

    prepare_hf_linto(
        output_dir=args.output_dir,
        manifest_path=args.manifest_path,
        add_transcripts=args.add_transcripts,
        sample_rate=args.sample_rate,
        hf_dataset_path=args.hf_dataset_path,
    )
