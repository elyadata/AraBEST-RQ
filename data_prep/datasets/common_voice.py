"""
Mozilla Common Voice 16.1 (Arabic subset) Dataset Segment Compilation and Manifest Creation Script
==================================================================================================
This script processes audio data from the Mozilla Common Voice dataset by:
  - Extracting statistics from WAV files in the dataset.
  - Generating CSV manifest files with segment details for further analysis.

Reference:
---------
For more details, refer to this paper: https://arxiv.org/pdf/1912.06670

Important Notes:
----------------
- This script assumes that you have already downloaded the dataset.
- It can be downloaded by following this link: https://commonvoice.mozilla.org/en/datasets
- The script assumes that you have:
    1. Converted the MP3 audio files to the WAV format.
    2. Mapped the file paths in the TSV to reflect their subfolders (e.g., from `common_voice_ar_24032301.mp3` to `00/common_voice_ar_24032301.mp3`).

Usage:
------
Run the script from the command line:
    python -m data_prep.datasets.common_voice --root_common_voice_path /path/to/dataset --manifest_path /path/to/manifest --language ar --max_hours_duration 10 --include_other_tsv

Alternatively, you can import the `prepare_common_voice` function into your Python script:
    from common_voice import prepare_common_voice
    prepare_common_voice(
        root_common_voice_path="/path/to/dataset",
        manifest_path="/path/to/manifest",
        language="ar",
        max_hours_duration=10,
        include_other_tsv=True
    )

Arguments:
----------
  --root_common_voice_path : Root directory containing the CommonVoice dataset (required)
                             (default: dataset/CommonVoice/cv-corpus-16.1-2023-12-06)
  --manifest_path          : Directory to save the generated CSV manifest files
                             (default: ./manifests)
  --language               : Language code of the subset to process (default: "ar")
  --max_hours_duration     : Limit the CSVs to include the first N hours of audio (optional)
  --include_other_tsv      : If set, includes the "other.tsv" file in the training data split (optional)

Author:
-------
Haroun Elleuch, 2024
"""

from logging import getLogger
from os import PathLike, makedirs
from os.path import exists, join
from typing import Dict, List, Optional, Union

from pandas import DataFrame, concat, read_csv
from tqdm import tqdm

from data_prep import DEFAULT_SAMPLE_RATE, ExtraLanguage, RegionDialect
from data_prep.utils.gender_id import get_gender
from data_prep.utils.parsing import data_frame_to_csv
from data_prep.utils.text import clean_dataframe_text_column

logger = getLogger(__name__)

_LANGUAGE_MAP = {
    "ar": RegionDialect.MSA,
    "en": ExtraLanguage.EN,
    "fr": ExtraLanguage.FR,
    "it": ExtraLanguage.IT,
    "sp": ExtraLanguage.SP,
    "ml": ExtraLanguage.ML
}

_MANIFEST_DTYPES = {
    "client_id": "string",  # Unique identifier for the client
    "path": "string",       # Path to the audio file
    "sentence": "string",   # The transcribed sentence
    "gender": "string",     # Gender (e.g., "male", "female")
    "segment": "string",    # Optional segmentation info
}


def join_and_check_existence(
        parent_dir: Union[str, PathLike],
        child_dir: Union[str, PathLike]
) -> str:
    """
    Joins a parent directory with a child directory and checks if the resulting path exists.

    This function combines the given `parent_dir` and `child_dir` to form a new path.
    If the new path does not exist, a `FileNotFoundError` is raised.

    Args:
        parent_dir (Union[str, PathLike]): The parent directory to be joined.
        child_dir (Union[str, PathLike]): The child directory to be appended to the parent directory.

    Returns:
        str: The full path formed by joining `parent_dir` and `child_dir`.

    Raises:
        FileNotFoundError: If the resulting path does not exist.
    """

    new_path = join(parent_dir, child_dir)
    if not exists(new_path):
        raise FileNotFoundError(f"Path {new_path} does not exist.")

    return new_path


def sample_gender_data_iteratively(gender_df: DataFrame, max_duration_seconds: Union[int, float]):
    """
    Samples gender-based data iteratively to meet a specified maximum duration.

    This function samples segments from different speakers in a round-robin manner until the total sampled duration reaches the `max_duration_seconds`. It ensures that the sampled segments are of the specified gender and respects the maximum duration constraint.

    Args:
        gender_df (DataFrame): A DataFrame containing the audio segments with speaker identifiers, durations, and gender information.
        max_duration_seconds (Union[int, float]): The maximum total duration (in seconds) for the sampled data.

    Returns:
        list: A list of dictionaries, where each dictionary represents a sampled segment with speaker, gender, and duration details.

    """

    sampled_data = []
    total_duration_seconds = 0
    speakers = gender_df['client_id'].unique()
    speaker_iters = {speaker: iter(gender_df[gender_df['client_id'] == speaker].itertuples()) for speaker in speakers}
    pbar = tqdm(total=max_duration_seconds, desc=f"Sampling {gender_df['gender'].iloc[0]}",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [Duration: {elapsed}<{remaining}, Sampled: {rate_fmt}]")

    while total_duration_seconds < max_duration_seconds:
        no_segments_added = True

        # Iterate over speakers in a round-robin manner
        for speaker in speakers:
            if speaker not in speaker_iters:  # Skip if this speaker is exhausted
                continue

            try:
                row = next(speaker_iters[speaker])  # Get the next segment for the speaker
                if total_duration_seconds + row.duration <= max_duration_seconds:
                    sampled_data.append(row._asdict())
                    total_duration_seconds += row.duration
                    pbar.update(row.duration)
                    no_segments_added = False
                else:
                    break
            except StopIteration:
                del speaker_iters[speaker]  # Remove speaker if no more segments
                continue

        if no_segments_added:  # Exit if no segments could be added in this round
            break

    pbar.close()
    return sampled_data


def stratified_sample_by_gender(
        data_df: DataFrame,
        max_duration_hours: float,
) -> List[Dict]:
    """
    Performs stratified sampling by gender to generate a balanced dataset within a specified maximum duration.

    This function divides the data into male and female segments, sorts them by 'path' (to prioritize more recent segments),
    and samples data iteratively for each gender until half of the specified `max_duration_hours` is reached for each gender.
    It ensures that the total sampled data respects the duration constraint.

    Args:
        data_df (DataFrame): A DataFrame containing the audio segments with speaker identifiers, durations, and gender information.
        max_duration_hours (float): The maximum total duration for the sampled data in hours.

    Returns:
        List[Dict]: A list of dictionaries representing the sampled audio segments, including speaker, gender, and duration details.

    """

    # Split the dataset by gender
    male_df = data_df[data_df['gender'] == 'male']
    female_df = data_df[data_df['gender'] == 'female']

    # Sort by 'path' to get the most recent segments (from bottom)
    male_df = male_df.sort_values(by='path', ascending=False)
    female_df = female_df.sort_values(by='path', ascending=False)

    # Calculate max_duration in seconds
    max_duration_seconds = max_duration_hours * 3600  # Convert hours to seconds

    # Sample male and female data with half of the max_duration allocated to each gender
    male_sampled_data = sample_gender_data_iteratively(male_df, max_duration_seconds / 2)
    female_sampled_data = sample_gender_data_iteratively(female_df, max_duration_seconds / 2)

    # Combine male and female samples
    combined_sampled_data = male_sampled_data + female_sampled_data

    # Handle case where we run out of segments before reaching max_duration
    total_duration_seconds = sum(row['duration'] for row in combined_sampled_data)
    if total_duration_seconds < max_duration_seconds:
        logger.warning(
            f"Warning: Total duration {total_duration_seconds} seconds is less than the max duration {max_duration_seconds} seconds.")

    return combined_sampled_data


def compile_data(
        data_tsvs: List[str],
        duration_tsv: str,
        sample_rate: int,
        dataset_path: str,
        dialect: str,
        tmp_file: Union[str, PathLike, None] = None,
) -> DataFrame:
    """
    Compiles and processes data from multiple TSV files into a single DataFrame.

    This function reads in multiple TSV files containing audio segment metadata and duration information,
    merges them based on file names, and adds new columns such as 'ID', 'start', 'end', 'wav', and 'dialect'.
    It also converts the duration from milliseconds to seconds and ensures that the corresponding audio file paths are valid.

    Args:
        data_tsvs (List[str]): A list of paths to TSV files containing the audio segment metadata.
        duration_tsv (str): The path to the TSV file containing the duration information for the audio segments.
        sample_rate (int): The sample rate to calculate the 'end' time for each audio segment.
        dataset_path (str): The base path where the audio files are stored.
        dialect (str): The dialect label to be applied to all rows in the dataset.
        tmp_file: Optional[Union[str, PathLike]]: Path of tmp file to load data from and skip processing.

    Returns:
        DataFrame: A DataFrame containing the merged and processed data.

    """
    if tmp_file:
        logger.info(f"Using cached data from {tmp_file}")
        return read_csv(tmp_file, low_memory=False)

    data_dfs = [read_csv(tsv, sep='\t', dtype=_MANIFEST_DTYPES, usecols=[col for col in _MANIFEST_DTYPES.keys()],
                         low_memory=False) for tsv in data_tsvs]
    data_df = concat(data_dfs, ignore_index=True)

    duration_df = read_csv(duration_tsv, sep='\t')

    data_df['file_name'] = data_df['path'].apply(lambda x: x.split("/")[-1])

    merged_df = data_df.merge(duration_df, left_on='file_name', right_on='clip', how='left')
    merged_df["ID"] = merged_df['path'].apply(lambda x: x.split("/")[-1].replace(".mp3", "")).astype(str)
    merged_df["start"] = 0
    merged_df["duration[ms]"] = merged_df["duration[ms]"].apply(lambda x: int(x / 1000.0)).astype(float)
    merged_df = merged_df.rename(columns={'duration[ms]': 'duration'})
    merged_df["end"] = merged_df['duration'].apply(lambda x: x * sample_rate).astype(int)
    merged_df["wav"] = merged_df["path"].apply(lambda x: join_and_check_existence(
        join(dataset_path, "clips_wav"), x.replace(".mp3", ".wav"))).astype(str)
    merged_df["dialect"] = dialect

    merged_df = merged_df.rename(columns={'sentence': 'transcript'})

    logger.info("Cleaning transcripts...")
    merged_df = clean_dataframe_text_column(merged_df)    

    return merged_df


def prepare_common_voice(
        root_common_voice_path: Union[str, PathLike],
        manifest_path: Union[str, PathLike],
        language: str = "ar",
        include_other_tsv: bool = True,
        max_hours_duration: Optional[int] = None,
        add_transcripts: bool = False,
        stratified_sampling: bool = False,
        automatic_gender_id: bool = False,
        gender_id_batch_size: int = 32,
        use_tmp_files: bool = False,
) -> None:
    """
    Prepares the Common Voice dataset by compiling manifests, optionally applying gender identification, and performing
    stratified sampling.

    This function processes the Common Voice dataset for a specified language, compiles training, development, and test
    manifests, and performs optional operations such as stratified sampling, gender identification, and limiting the
    dataset to a certain duration. The function outputs CSV manifests ready for use in training machine learning models.

    Args:
        root_common_voice_path (Union[str, PathLike]): The root directory containing the Common Voice dataset.
        manifest_path (Union[str, PathLike]): The path where the generated manifests will be saved.
        language (str): The language code for the dataset (default is "ar").
        include_other_tsv (bool): Whether to include the "other.tsv" file for training data (default is True).
        max_hours_duration (Optional[int]): The maximum number of hours of data to include (default is None, meaning no limit).
        add_transcripts (bool): Whether to include the transcript column in the manifests (default is False).
        stratified_sampling (bool): Whether to perform stratified sampling based on gender and speaker diversity (default is False).
        automatic_gender_id (bool): Whether to automatically identify gender for speakers without annotations (default is False).
        gender_id_batch_size (int): The batch size for automatic gender identification (default is 32).
        use_tmp_files (bool): Check for temporary files to use to skip steps.

    Returns:
        None: This function does not return anything. It saves the generated manifests to the specified `manifest_path`.

    Raises:
        FileNotFoundError: If the specified dataset path does not exist.
        Exception: Any other issues during manifest creation are logged as errors.

    """

    dialect = _LANGUAGE_MAP.get(language, None)
    if dialect is None:
        logger.warning(f"Unsupported language used: {language}.")

    if dialect in [ExtraLanguage.EN, ExtraLanguage.FR] and not stratified_sampling:
        logger.warning(f"This language is supposed to be sampled: {str(dialect)}")

    if dialect == ExtraLanguage.FR and not automatic_gender_id:
        logger.warning("This language has very few samples with gender annotations. Enabling gender ID is recommended.")

    logger.info(f"Compiling CommonVoice/{language} manifests...")
    dataset_path = join(root_common_voice_path, language)
    logger.info(f"Dataset path: {dataset_path}")
    logger.info(f"Manifest path: {manifest_path}")
    if max_hours_duration is not None:
        logger.info(f"Limiting extraction to the first {max_hours_duration} hours of audio.")

    if not exists(dataset_path):
        logger.error(f"Dataset path {dataset_path} does not exist.")
        raise FileNotFoundError(f"Dataset path {dataset_path} does not exist.")

    tmp_manifest_path = join(manifest_path, "tmp")
    makedirs(manifest_path, exist_ok=True)
    makedirs(tmp_manifest_path, exist_ok=True)

    export_columns = ["ID", "gender", "dialect", "wav", "start", "end", "duration"]
    if add_transcripts:
        export_columns.append("transcript")

    duration_tsv = join(dataset_path, "clip_durations.tsv")

    logger.info("Generating train manifest...")
    train_tsvs = [join(dataset_path, "train.tsv")]
    if include_other_tsv:
        train_tsvs.append(join(dataset_path, "other.tsv"))
    logger.info(f"Reading train data from: {train_tsvs}")

    tmp_csv_before_gender_id = join(tmp_manifest_path, f"cv_train_{language}_no_gender.csv")
    train_csv = join(manifest_path, f"common_voice_{language}_train.csv")
    logger.info("Compiling data...")

    tmp_csv = None
    if use_tmp_files and exists(tmp_csv_before_gender_id):
        tmp_csv = tmp_csv_before_gender_id

    train_data = compile_data(
        dataset_path=dataset_path,
        dialect=dialect,
        data_tsvs=train_tsvs,
        duration_tsv=duration_tsv,
        sample_rate=DEFAULT_SAMPLE_RATE,
        tmp_file=tmp_csv,
    )

    if max_hours_duration is None or max_hours_duration <= 0:
        # No need to sample hours nor perform gender ID.
        data_frame_to_csv(
            df=train_data[export_columns],
            manifest_path=train_csv
        )
    else:
        # We need to sample an amount of hours of speech:*
        # First save a tmp file
        if tmp_csv is None:
            data_frame_to_csv(df=train_data, manifest_path=tmp_csv_before_gender_id)

        # Labelling data automatically.
        if automatic_gender_id:
            logger.info("Performing Automatic Gender Identification.")
            gender_manifest = join(tmp_manifest_path, f"cv_train_{language}_auto_gender.csv")

            get_gender(
                csv_manifest=tmp_csv_before_gender_id,
                output_file=gender_manifest,
                batch_size=gender_id_batch_size
            )
            train_data = read_csv(gender_manifest, low_memory=False)
            train_data['gender'] = train_data['gender'].fillna(train_data['predicted_gender'])
            logger.info(f"Gender prediction applied, filled missing values.")

        logger.info("Performing stratified sampling in terms of gender with speaker diversity.")
        sampled_data = DataFrame(
            stratified_sample_by_gender(
                data_df=train_data,
                max_duration_hours=max_hours_duration
            )
        )
        data_frame_to_csv(
            df=sampled_data[export_columns],
            manifest_path=join(manifest_path, f"common_voice_{language}_train.csv")
        )

    for split in ["dev", "test"]:
        logger.info(f"Generating {split} manifest...")
        split_data = compile_data(
            dataset_path=dataset_path,
            dialect=dialect,
            data_tsvs=[join(dataset_path, f"{split}.tsv")],
            duration_tsv=duration_tsv,
            sample_rate=DEFAULT_SAMPLE_RATE,
        )

        split_manifest = join(manifest_path, f"common_voice_{language}_{split}.csv")
        data_frame_to_csv(df=split_data[export_columns], manifest_path=split_manifest)

    logger.info(f"CommonVoice/{language} manifests creation complete.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess a CommonVoice subset.")
    parser.add_argument('--root_common_voice_path', type=str,
                        default=' /lustre/fsmisc/dataset/CommonVoice/cv-corpus-16.1-2023-12-06',
                        help='Root directory of the CommonVoice dataset')
    parser.add_argument('--manifest_path', type=str,
                        default='./manifests',
                        help='Path to save the manifest files')
    parser.add_argument('--language', type=str, default='ar',
                        help='Language code for the subset to be processed (default: "ar")')
    parser.add_argument('--max_hours_duration', type=int, default=None,
                        help='Limit the CSVs to include the first N hours of audio')
    parser.add_argument('--include_other_tsv', action='store_true',
                        help='If set, includes the "other.tsv" for the train split')
    parser.add_argument('--add_transcripts', action='store_true',
                        help='If set, includes the the transcripts.')
    parser.add_argument('--stratified_sampling', action='store_true',
                        help='If set, performs stratified sampling in terms of gender.')
    parser.add_argument('--automatic_gender_id', action='store_true',
                        help='If set, uses a gender ID model to label speaker genders for unlabelled rows.')
    parser.add_argument('--gender_id_batch_size', type=int, default=32,
                        help='Batch size for automatic gender . Ignore if not performing Automatic Gender Identification.')
    parser.add_argument('--use_tmp_files', action='store_true',
                        help='If set, tries to load previously compiled data from cache directory.')

    args = parser.parse_args()

    prepare_common_voice(
        root_common_voice_path=args.root_common_voice_path,
        manifest_path=args.manifest_path,
        language=args.language,
        max_hours_duration=args.max_hours_duration,
        include_other_tsv=args.include_other_tsv,
        add_transcripts=args.add_transcripts,
        stratified_sampling=args.stratified_sampling,
        automatic_gender_id=args.automatic_gender_id,
        gender_id_batch_size=args.gender_id_batch_size,
        use_tmp_files=args.use_tmp_files
    )
