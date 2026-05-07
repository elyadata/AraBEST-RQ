"""
MIXAT-TRI Dataset Download and Preparation Script
===================================================================

This script downloads the HuggingFace version of the Mixat-tri dataset (not the github version)
and extracts audio files (re-sampled to 16 kHz) and prepares Speechbrain manifests.

Reference:
----------
For more details, refer to the paper: https://arxiv.org/abs/2405.02578
The dataset is downloadable by following this link: https://huggingface.co/datasets/sqrk/mixat-tri

Important Notes:
----------------
- This script will download the data automatically for you.
- This dataset is not the github version. For the original Mixat, please refer to the `mixat.py` script

Usage:
------
    python -m data_prep.datasets.mixat_tri \
        --output_dir=<output_dir> \
        --manifest_path=<manifest_path> \
        --cache_dir=<cache_dir> \
        --delete_cache

Arguments:
----------
    --output_dir    :   Directory to save the processed data
                        (default: Mixat_tri)
    --manifest_path :   Directory to save the generated CSV manifest files
                        (default: ./manifests)
    --cache_dir     :   Directory to use for Hugging Face dataset cache.
                        (default: ./<output_dir>/dataset_cache)
    --delete_cache  :   Delete the Hugging Face dataset cache directory after processing.
                        (default: False)

Author:
-------
Haroun Elleuch, 2025
"""

import logging
import os
import tempfile
from logging import getLogger
from os import PathLike, makedirs, path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
import soundfile as sf
from datasets import Dataset, DatasetDict, load_dataset
from tqdm import tqdm

from data_prep import DEFAULT_SAMPLE_RATE, CountryDialect
from data_prep.utils.audio import get_wav_duration, resample_and_convert_to_wav
from data_prep.utils.text import clean_dataframe_text_column
from data_prep.utils.io_dirs import cleanup_cache

logging.basicConfig(level=logging.INFO)
logger = getLogger(__name__)

_DIALECT = CountryDialect.UAE
_SEED = 42
_DEFAULT_DEV_DURATION_HOURS = 2.0
_DURATION_TOLERANCE_SECONDS = 0.1
_DATASET_URL = "sqrk/mixat-tri"


def setup_directories(output_dir: Union[str, PathLike], manifest_path: Union[str, PathLike],
                      cache_dir: Optional[Union[str, PathLike]] = None) -> str:
    """
    Set up required directories and return the cache directory path.

    Args:
        output_dir: Base output directory
        manifest_path: Directory for manifest files
        cache_dir: Optional cache directory path

    Returns:
        Resolved cache directory path
    """
    output_dir = str(output_dir)
    manifest_path = str(manifest_path)
    resolved_cache_dir = cache_dir or os.path.join(output_dir, "dataset_cache")

    # Create directories
    makedirs(resolved_cache_dir, exist_ok=True)
    makedirs(manifest_path, exist_ok=True)
    makedirs(output_dir, exist_ok=True)

    return str(resolved_cache_dir)


def load_mixat_dataset(cache_dir: str) -> DatasetDict:
    """
    Load the MIXAT-TRI dataset from HuggingFace.

    Args:
        cache_dir: Directory for dataset cache

    Returns:
        Loaded dataset dictionary
    """
    logger.info("Loading dataset from Hugging Face...")
    logger.info(f"Using cache directory: {cache_dir}")

    dataset = load_dataset(_DATASET_URL, cache_dir=cache_dir)

    if not isinstance(dataset, DatasetDict):
        dataset = DatasetDict({"train": dataset})
        logger.info(
            "Dataset is not a DatasetDict. Treating it as a single 'train' split.")

    return dataset


def create_manifest_dataframe(processed_data: List[Dict]) -> pd.DataFrame:
    """
    Create a properly formatted DataFrame for manifest export.

    Args:
        processed_data: List of dictionaries containing sample information

    Returns:
        Formatted DataFrame ready for manifest export
    """
    df = pd.DataFrame(processed_data)

    # Add required columns
    df['start'] = 0
    df['end'] = (df['duration'] * DEFAULT_SAMPLE_RATE).astype(int)
    df['dialect'] = _DIALECT.value

    # Reorder and rename columns for manifest format
    df = df[['id', 'wav', 'start', 'end', 'duration', 'dialect', 'transcript']]
    df.columns = ['ID', 'wav', 'start', 'end',
                  'duration', 'dialect', 'transcript']

    logger.info("Cleaning transcripts...")
    df = clean_dataframe_text_column(df)
    return df


def export_manifest(df: pd.DataFrame, primary_path: Union[str, PathLike],
                    secondary_path: Optional[Union[str, PathLike]] = None) -> None:
    """
    Export manifest DataFrame to CSV file(s).

    Args:
        df: DataFrame to export
        primary_path: Primary output path
        secondary_path: Optional secondary output path
    """
    makedirs(path.dirname(primary_path), exist_ok=True)
    df.to_csv(primary_path, index=False, sep=',')

    if secondary_path:
        makedirs(path.dirname(secondary_path), exist_ok=True)
        df.to_csv(secondary_path, index=False, sep=',')


def process_audio_sample(sample: Dict, sample_id: str, output_wav_path: str) -> Optional[Dict]:
    """
    Process a single audio sample: convert to WAV and extract metadata.

    Args:
        sample: Sample dictionary from dataset
        sample_id: Unique identifier for the sample
        output_wav_path: Path where the WAV file should be saved

    Returns:
        Dictionary with processed sample information, or None if processing failed
    """
    # Check if file already exists and is valid
    if os.path.exists(output_wav_path):
        try:
            duration = get_wav_duration(output_wav_path, DEFAULT_SAMPLE_RATE)
            logger.debug(
                f"Skipping audio conversion for {sample_id}: WAV already exists.")
            return {
                'id': sample_id,
                'wav': os.path.abspath(output_wav_path),
                'duration': duration,
                'transcript': sample['transcript']
            }
        except Exception as e:
            logger.warning(
                f"Error reading existing WAV for {sample_id}, re-processing: {e}")

    # Process the audio
    temp_input_wav_path = None
    try:
        # Create temporary file for intermediate processing
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_input_wav_path = temp_file.name
            sf.write(temp_input_wav_path,
                     sample['audio']['array'], sample['audio']['sampling_rate'])

        # Resample and convert to target format
        resample_and_convert_to_wav(
            input_audio_file=temp_input_wav_path,
            output_wav_path=output_wav_path,
            sample_rate=DEFAULT_SAMPLE_RATE,
            channels=1,
            overwrite=True
        )

        # Get duration and validate
        duration = get_wav_duration(output_wav_path, DEFAULT_SAMPLE_RATE)
        original_duration = sample['duration_ms'] / \
            1000  # Convert ms to seconds

        if abs(duration - original_duration) > _DURATION_TOLERANCE_SECONDS:
            logger.warning(
                f"Duration mismatch for {sample_id}: "
                f"expected {original_duration:.2f}s, got {duration:.2f}s"
            )

        return {
            'id': sample_id,
            'wav': os.path.abspath(output_wav_path),
            'duration': duration,
            'transcript': sample['transcript']
        }

    except Exception as e:
        logger.error(f"Error processing {sample_id}: {str(e)}")
        return None
    finally:
        # Clean up temporary file
        if temp_input_wav_path and os.path.exists(temp_input_wav_path):
            os.remove(temp_input_wav_path)


def process_dataset_split(split_dataset: Dataset, split_name: str,
                          output_dir: str, manifest_path: str) -> pd.DataFrame:
    """
    Process a single dataset split: convert audio files and create manifest.

    Args:
        split_dataset: Dataset split to process
        split_name: Name of the split (e.g., 'train', 'test')
        output_dir: Base output directory
        manifest_path: Directory for manifest files

    Returns:
        DataFrame containing the processed split data
    """
    logger.info(f"Processing {split_name} split...")

    # Create directories
    split_dir = path.join(output_dir, split_name)
    wav_dir = path.join(split_dir, "wav")
    makedirs(wav_dir, exist_ok=True)

    processed_data = []

    # Process each sample
    for i, sample in enumerate(tqdm(split_dataset, desc=f"Converting {split_name} audio")):
        sample_id = sample.get('id', f"{split_name}_{i:07d}")
        output_wav_path = os.path.join(wav_dir, f"{sample_id}.wav")

        result = process_audio_sample(sample, sample_id, output_wav_path)
        if result:
            processed_data.append(result)

    # Create and export manifest
    df = create_manifest_dataframe(processed_data)

    csv_path = path.join(split_dir, f"{split_name}.csv")
    manifest_file_path = path.join(
        manifest_path, f"mixat_tri_{split_name}.csv")
    export_manifest(df, csv_path, manifest_file_path)

    logger.info(
        f"Created {split_name} split with {len(processed_data)} samples")
    return df


def sample_internal_dev(train_df: pd.DataFrame,
                        target_duration_hours: float = _DEFAULT_DEV_DURATION_HOURS,
                        seed: int = _SEED) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Sample an internal development set from training data using duration-based sampling.

    Args:
        train_df: Original training DataFrame
        target_duration_hours: Target duration for dev set in hours
        seed: Random seed for reproducible sampling

    Returns:
        Tuple of (new_train_df, dev_df)
    """
    logger.info(
        f"Generating internal dev set (target: {target_duration_hours}h, seed: {seed})")

    # Shuffle data for random sampling
    shuffled_df = train_df.sample(
        frac=1, random_state=seed).reset_index(drop=True)

    # Select samples until target duration is reached
    target_duration_seconds = target_duration_hours * 3600
    cumulative_duration = shuffled_df['duration'].cumsum()

    # Find the cutoff point
    dev_mask = cumulative_duration <= target_duration_seconds
    if not dev_mask.any():
        logger.warning(
            "No samples fit within target duration. Taking first sample.")
        dev_mask.iloc[0] = True

    dev_df = shuffled_df[dev_mask].copy()
    new_train_df = shuffled_df[~dev_mask].copy()

    actual_duration = dev_df['duration'].sum()
    logger.info(
        f"Internal dev set: {len(dev_df)} samples, {actual_duration/3600:.2f}h")
    logger.info(f"Updated train set: {len(new_train_df)} samples")

    return new_train_df, dev_df


def generate_internal_dev_split(output_dir: str, manifest_path: str) -> None:
    """
    Generate internal development split from existing training data.

    Args:
        output_dir: Base output directory
        manifest_path: Directory containing manifest files
    """
    train_manifest_path = path.join(manifest_path, "mixat_tri_train.csv")

    if not os.path.exists(train_manifest_path):
        logger.error(f"Train manifest not found at {train_manifest_path}")
        return

    # Load training data and sample dev set
    train_df = pd.read_csv(train_manifest_path)
    new_train_df, dev_df = sample_internal_dev(train_df)

    # Export development set
    dev_csv_path = path.join(output_dir, "internal_dev", "internal_dev.csv")
    dev_manifest_path = path.join(manifest_path, "mixat_tri_dev.csv")
    makedirs(path.dirname(dev_csv_path), exist_ok=True)
    export_manifest(dev_df, dev_csv_path, dev_manifest_path)

    # Update training set
    train_csv_path = path.join(output_dir, "train", "train.csv")
    export_manifest(new_train_df, train_csv_path, train_manifest_path)


def prepare_mixat_tri(output_dir: Union[str, PathLike] = "./processed_data",
                      manifest_path: Union[str, PathLike] = "./manifests",
                      generate_internal_dev: bool = False,
                      cache_dir: Optional[Union[str, PathLike]] = None,
                      delete_cache: bool = False) -> None:
    """
    Main function to process the MixAT-TRI dataset.

    Args:
        output_dir: Directory where processed data will be saved
        manifest_path: Directory for manifest files
        generate_internal_dev: Whether to generate internal development set
        cache_dir: Directory for HuggingFace dataset cache
        delete_cache: Whether to delete cache after processing
    """
    try:
        # Load dataset
        dataset = load_mixat_dataset(cache_dir=cache_dir)

        # Process each split
        for split_name in dataset.keys():
            process_dataset_split(
                dataset[split_name],
                split_name,
                output_dir,
                manifest_path
            )
        # Generate internal dev set if requested
        if generate_internal_dev:
            generate_internal_dev_split(output_dir, manifest_path)

    finally:
        # Clean up cache if requested
        if delete_cache:
            cleanup_cache(cache_dir=cache_dir)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Process the MIXAT-TRI dataset.")
    parser.add_argument(
        '--output_dir', type=str,
        default='Mixat_tri',
        help='Directory to save the processed data'
    )
    parser.add_argument(
        '--manifest_path', type=str, default='./manifests',
        help='Directory to save the manifest files'
    )
    parser.add_argument(
        '--generate_internal_dev', action='store_true',
        help='Generate an internal validation split from training data'
    )
    parser.add_argument(
        '--cache_dir', type=str,
        default='Mixat_tri/dataset_cache',
        help='Directory for HuggingFace dataset cache (default: output_dir/dataset_cache)'
    )
    parser.add_argument(
        '--delete_cache', action='store_true',
        help='Delete the HuggingFace dataset cache after processing'
    )

    args = parser.parse_args()

    prepare_mixat_tri(
        output_dir=args.output_dir,
        manifest_path=args.manifest_path,
        generate_internal_dev=args.generate_internal_dev,
        cache_dir=args.cache_dir,
        delete_cache=args.delete_cache
    )
