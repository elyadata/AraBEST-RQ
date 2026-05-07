"""
MediaSpeech (AR) Segment Compilation and Manifest Creation Script
===================================================================
This script processes audio data from  Media Speech data (AR subset) by:
  - Converting the FLAC files into WAV format.
  - Generating CSV manifest files with segment details.

Reference:
---------
For more details, refer to the paper: https://arxiv.org/pdf/2103.16193
The dataset can be downloaded here: https://openslr.org/108/

Important Notes:
----------------
- This script assumes that you have already downloaded the MediaSpeech AR subset.
- The preprocessing necessitates the use of the ffmpeg tool. Make sure you have it installed.

Usage:
------
Run the script from the command line:
    python -m data_prep.datasets.media_speech_ar --dataset_path /path/to/dataset --manifest_path /path/to/manifest

Alternatively, you can import the `media_speech` function into your Python script:
    from media_speech import prepare_media_speech_ar
    prepare_media_speech_ar(dataset_path="/path/to/dataset", manifest_path="/path/to/manifest")

Arguments:
----------
  --dataset_path   : Path to the dataset containing audio files
                     (default: dataset/MediaSpeech_AR)
  --manifest_path  : Directory to save the generated CSV manifest files
                     (default: ./manifests)

Author:
-------
Haroun Elleuch, 2024
"""

from glob import glob
from logging import getLogger
from os import PathLike, makedirs
from os.path import join
from typing import Union

from tqdm import tqdm

from data_prep import DEFAULT_SAMPLE_RATE, RegionDialect
from data_prep.utils.parsing import (records_to_csv)
from data_prep.utils.audio import get_wav_duration, resample_and_convert_to_wav

logger = getLogger(__name__)

_DIALECT = RegionDialect.MSA


def prepare_media_speech_ar(
        dataset_path: Union[str, PathLike],
        manifest_path: Union[str, PathLike],
        use_as: str = "train"
) -> None:
    """
    Prepares the MediaSpeech dataset by converting FLAC audio files to WAV format,
    creating a SpeechBrain-compatible manifest file, and organizing the dataset
    for use in speech processing tasks.

    Args:
        dataset_path (Union[str, PathLike]): Path to the directory containing the MediaSpeech dataset (FLAC files).
        manifest_path (Union[str, PathLike]): Path to the directory where the manifest file will be saved.
        use_as (str, optional): Specifies how the dataset will be used ('train', 'dev', or 'test').
            Defaults to 'train'.

    Raises:
        AssertionError: If `use_as` is not one of ['train', 'dev', 'test'].
        AssertionError: If the number of FLAC files and WAV files does not match.

    Notes:
        - The converted WAV files are saved in a subdirectory named `wav` inside the `dataset_path`.
        - The manifest file will be saved with the name `media_speech_ar_{use_as}.csv` in the `manifest_path`.
        - Each manifest record includes:
            - `ID`: A unique identifier for the audio segment.
            - `wav`: Path to the WAV file.
            - `dialect`: Dialect label (default is 'MSA').
            - `start`: Start time in samples (always 0 for full audio files).
            - `end`: End time in samples (based on the duration of the audio).
            - `duration`: Duration of the audio in seconds.
    """
    assert use_as in ["train", "dev", "test"], f" Wrong value for `use_as`. You specified {use_as = }."

    logger.info("Compiling MediaSpeech (AR) manifests...")
    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"Manifest path: {manifest_path}")
    logger.info(f"Using dataset as a {use_as} split.")

    wav_directory = join(dataset_path, "wav")
    makedirs(wav_directory, exist_ok=True)
    records = []
    for flac_file in tqdm(glob(join(dataset_path, "*.flac")), desc="Resampling FLAC", unit=" file"):
        wav_file = join(wav_directory, flac_file.split("/")[-1].replace(".flac", ".wav"))
        resample_and_convert_to_wav(
            input_audio_file=join(dataset_path, flac_file),
            output_wav_path=wav_file,
            overwrite=False
        )
        duration = get_wav_duration(wav_file)
        segment = {
            "ID": flac_file.replace("/", "_").replace(".wav", ""),
            "wav": wav_file,
            "dialect": _DIALECT,
            "start": 0,
            "end": int(duration * DEFAULT_SAMPLE_RATE),
            "duration": duration,
        }
        records.append(segment)

    number_flac_files = len(glob(join(dataset_path, "*.flac")))
    number_wav_files = len(glob(join(wav_directory, "*.wav")))
    assert number_flac_files == number_wav_files, \
        f"The number of FLAC files ({number_flac_files}) and WAV files ({number_wav_files}) are not equal."

    records_to_csv(content=records, manifest_path=join(manifest_path, f"media_speech_ar_{use_as}.csv"))
    logger.info("MediaSpeech (AR) manifests creation complete.")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Process the MediaSpeech (AR) corpus.")
    parser.add_argument('--dataset_path', type=str,
                        default='MediaSpeech_AR', help='Path to the dataset')
    parser.add_argument('--manifest_path', type=str, default='./manifests', help='Path to save the manifest file')
    parser.add_argument(
        '--use_as',
        type=str,
        default='train',
        help='Intended use for the dataset (train, dev, or test).')
    args = parser.parse_args()

    prepare_media_speech_ar(
        dataset_path=args.dataset_path,
        manifest_path=args.manifest_path,
        use_as=args.use_as
    )
