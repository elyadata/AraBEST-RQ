"""
MIXAT Dataset Parsing Script
===================================================================

This script parses the MIXAT wav files, and generates a manifest for this recipe.
Optionally, can also add transcripts.

Reference:
----------
For more details, refer to the paper: https://arxiv.org/abs/2405.02578
The dataset is downloadable by following this link: https://github.com/mbzuai-nlp/mixat

Important Notes:
----------------
- This script assumes that you have already downloaded the Mixat dataset.
- For this script to work without modifications, unzip both dataset parts into a single
directory (e.g.: "Mixat/wav").
- If you want to prepare the dataset for ASR, please include the metadata.csv file in the
root directory of the dataset.

Usage:
------
    python -m data_prep.datasets.mixat --dataset_path /path/to/dataset --manifest_path /path/to/manifest

Arguments:
----------
    --dataset_path      :   Path to the dataset containing audio files
                            (default: Mixat)
    --manifest_path     :   Directory to save the generated CSV manifest files
                            (default: ./manifests)
    --add_transcripts   :   Whether to include transcripts.

Author:
-------
Haroun Elleuch, 2024
"""

from glob import glob
from logging import getLogger
from os import makedirs, PathLike
from os.path import exists, join
from typing import Dict, List, Union

from pandas import DataFrame, read_csv

from data_prep import DEFAULT_SAMPLE_RATE, CountryDialect
from data_prep.utils.parsing import compile_records_from_file_list, records_to_csv, \
    resample_dataset_and_compile_segments, \
    data_frame_to_csv

logger = getLogger(__name__)

_DIALECT = CountryDialect.UAE


def parse_transcripts(
        metadata_file: Union[str, PathLike],
        parsed_records: List[Dict]
) -> DataFrame:
    """
    Parses transcript data by merging metadata with parsed records on the 'ID' column.

    Args:
        metadata_file (Union[str, PathLike]): Path to the CSV file containing metadata.
        parsed_records (List[Dict]): A list of dictionaries containing parsed transcript records.

    Returns:
        DataFrame: A DataFrame containing merged data with the selected columns: 'ID', 'start', 'end', 'duration',
                    'dialect', and 'transcript'.
    """
    metadata = read_csv(metadata_file)
    metadata["audio_path"] = metadata["audio_path"].str.replace(".wav", "")
    metadata.rename(columns={"audio_path": "ID"}, inplace=True)
    records = DataFrame(parsed_records)
    asr_data = metadata.merge(records, on='ID', how='inner')

    return asr_data[["ID", "wav", "start", "end", "duration", "dialect", "transcript"]]


def prepare_mixat(
        dataset_path: Union[str, PathLike],
        manifest_path: Union[str, PathLike],
        add_transcripts: bool = False,
        do_resampling: bool = True,
) -> None:
    """
    Prepares the Mixat dataset manifests by processing the train, dev, and test splits and saving them as CSV files.

    Args:
        dataset_path (Union[str, PathLike]): Path to the root directory of the MIXAT dataset.
        manifest_path (Union[str, PathLike]): Path to the directory where the generated manifests (CSV files) will be saved.
        add_transcripts (bool): Whether to include transcripts.
        do_resampling (bool): Whether to perform resampling of the original data.

    Raises:
        FileNotFoundError: If the provided dataset path does not exist.
    """
    logger.info("Compiling MIXAT manifest...")
    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"Manifest path: {manifest_path}")
    logger.info(f"For ASR: {add_transcripts}")

    if not exists(dataset_path):
        logger.error(f"Dataset path {dataset_path} does not exist.")
        raise FileNotFoundError(f"Dataset path {dataset_path} does not exist.")

    makedirs(manifest_path, exist_ok=True)

    original_wav_files = join(dataset_path, "wav")
    resampled_wav_path = join(dataset_path, "wav_16khz")
    makedirs(resampled_wav_path, exist_ok=True)

    if do_resampling:
        records = resample_dataset_and_compile_segments(
            original_audio_path=original_wav_files,
            resampled_audio_path=resampled_wav_path,
            dialect=_DIALECT,
            input_audio_extension="wav"
        )
    else:
        records = compile_records_from_file_list(
            assumed_sample_rate=DEFAULT_SAMPLE_RATE,
            dialect=_DIALECT,
            dataset_path=dataset_path,
            files=glob(join(resampled_wav_path, "*.wav")),
            id_strategy="filename"
        )

    if add_transcripts:
        logger.info("Adding transcripts...")
        asr_data = parse_transcripts(metadata_file=join(dataset_path, "metadata.csv"), parsed_records=records)
        data_frame_to_csv(df=asr_data, manifest_path=join(manifest_path, "mixat_train.csv"))

    else:
        records_to_csv(content=records, manifest_path=join(manifest_path, "mixat_train.csv"))

    logger.info("MIXAT manifest creation complete.")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Process MIXAT dataset.")
    parser.add_argument('--dataset_path', type=str,
                        default='Mixat', help='Path to the dataset')
    parser.add_argument('--manifest_path', type=str, default='./manifests',
                        help='Path to save the manifest file')
    parser.add_argument('--add_transcripts', action='store_true',
                        help='Whether to include transcripts.')
    parser.add_argument('--do_resampling', action='store_true',
                        help='Whether to resample audio files.')
    args = parser.parse_args()
    prepare_mixat(
        dataset_path=args.dataset_path,
        manifest_path=args.manifest_path,
        add_transcripts=args.add_transcripts,
        do_resampling=args.do_resampling
    )
