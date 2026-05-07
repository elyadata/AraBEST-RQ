from os import PathLike
from typing import Union, List, Dict

from data_prep.utils.parsing import convert_duration
from pandas import DataFrame, read_csv


def get_total_manifest_duration(csv_path: Union[str, PathLike]) -> str:
    """
    This function reads a dataset manifest CSV, calculates the total duration of all samples,
    and returns the duration formatted as a human-readable string.

    Args:
        csv_path (Union[str, PathLike]): Path to the CSV file containing the dataset manifest.
            The manifest should have the following column:
                - 'duration': The duration of each audio sample in seconds.

    Returns:
        str: The total duration of all samples in the manifest.
    """
    df = read_csv(csv_path)

    return convert_duration(df["duration"].sum())


def print_dialect_durations_in_manifest(csv_path: Union[str, PathLike]):
    """
    Print the duration and number of samples for each unique dialect in a dataset manifest.

    This function reads a dataset manifest CSV, calculates the total duration (in hours) for each dialect,
    and prints the number of samples and their respective durations. Additionally, it calculates and displays
    the overall total duration of all dialects in the dataset.

    Args:
        csv_path (Union[str, PathLike]): Path to the CSV file containing the dataset manifest. The manifest should
            have the following columns:
                - 'dialect': The dialect label for each sample.
                - 'duration': The duration of each sample in seconds.

    Returns:
        None
    """
    data = {}
    df = read_csv(csv_path)
    total_duration = 0
    for dial in list(df.dialect.unique()):
        dial_duration = sum(df[df['dialect'] == dial]['duration'] / 3600)
        total_duration += dial_duration

        data[dial] = dial_duration
        print(f"{dial}: {len(df[df['dialect'] == dial])} samples | duration: {round(dial_duration, 2)}")

    print(f"{round(total_duration, 2) = }")


def get_dialect_duration_from_records(records: List[Dict], dialect: str) -> float:
    """
    Calculate the total duration for a specific dialect from a list of records.

    Args:
        records (List[Dict]): A list of dictionaries representing dataset records.
                              Each record must contain 'dialect' and 'duration' keys.
        dialect (str): The target dialect to calculate the total duration for.

    Returns:
        float: The total duration (in seconds) of all records for the specified dialect.
               Returns 0.0 if no records match the given dialect or if the input is empty.

    Raises:
        ValueError: If the input records do not contain the required keys 'dialect' or 'duration'.
    """
    if not records:
        return 0.0

    df = DataFrame(records)

    if not {'dialect', 'duration'}.issubset(df.columns):
        raise ValueError("Each record must contain 'dialect' and 'duration' keys.")

    return df[df["dialect"] == dialect]["duration"].sum()
