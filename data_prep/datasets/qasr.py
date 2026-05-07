"""
QASR Dataset Parsing Script
===================================================================

This script parses the QASR (Qatar Arabic Speech Recognition) dataset annotations (in XML format),
associates them with corresponding WAV files, and generates a manifest for this recipe.

Reference:
----------
For more details, refer to the paper: https://arxiv.org/abs/2106.13000
The dataset is downloadable by following this link: https://arabicspeech.org/resources/qasr

Important Notes:
----------------
- This script assumes that you have already downloaded the QASR dataset.

Usage:
------
Run the script from the command line:
    python -m data_prep.datasets.qasr --xml_directory <XML_DIRECTORY> --wav_directory <WAV_DIRECTORY> --manifest_path <MANIFEST_PATH>

Alternatively, you can import the `prepare_qasr` function into your Python script:
    from qasr import prepare_qasr
    prepare_qasr(xml_directory="/path/to/xml_directory", wav_directory="/path/to/wav_directory", manifest_path="/path/to/manifest")

Arguments:
----------
    --xml_directory (str): Path to the XML directory containing QASR annotations.
        (default: 'QASR/mgb2.1/release/train_20210109/xml')
    --wav_directory (str): Path to the directory containing the corresponding WAV files.
        (default: 'QASR/alt/arabic-speech-web/mgb2.1/wav')
    --manifest_path (str): Path to save the manifest CSV file.
        (default: './manifests')

Author:
-------
Haroun Elleuch, 2024
"""

from glob import glob
from logging import getLogger
from os import PathLike, makedirs
from os.path import exists, join
from typing import Union

from tqdm import tqdm

from data_prep import DEFAULT_SAMPLE_RATE
from data_prep.utils.parsing import parse_xml, records_to_csv

logger = getLogger(__name__)


def prepare_qasr(  # TODO: Add transcript parsing toggle
        xml_directory: Union[str, PathLike],
        wav_directory: Union[str, PathLike],
        manifest_path: Union[str, PathLike]
) -> None:
    """
    Prepares a QASR manifest by parsing XML annotation files and associating them with corresponding WAV files.

    This function processes XML files containing segment annotations, extracts relevant metadata, and
    generates a CSV manifest compatible with SpeechBrain. It verifies the existence of the specified
    directories, reads the XML files, and creates a manifest with the segments.

    Args:
        xml_directory (Union[str, PathLike]): The directory containing XML annotation files.
        wav_directory (Union[str, PathLike]): The directory containing the corresponding WAV audio files.
        manifest_path (Union[str, PathLike]): The directory where the generated manifest CSV will be saved.

    Raises:
        FileNotFoundError: If either the XML or WAV directory does not exist.
    """
    logger.info("Compiling QASR manifest...")
    logger.info(f"XML directory: {xml_directory}")
    logger.info(f"WAV directory: {wav_directory}")
    logger.info(f"Manifest directory: {manifest_path}")

    # Check if XML directory exists
    if not exists(xml_directory):
        logger.error(f"XML directory {xml_directory} does not exist.")
        raise FileNotFoundError(f"XML directory {xml_directory} does not exist.")

    # Check if WAV directory exists
    if not exists(wav_directory):
        logger.error(f"WAV directory {wav_directory} does not exist.")
        raise FileNotFoundError(f"WAV directory {wav_directory} does not exist.")

    makedirs(manifest_path, exist_ok=True)

    xml_files = glob(join(xml_directory, "*.xml"))
    records = []

    for xml_file in tqdm(xml_files, desc="Parsing XML annotations", unit="file"):
        records.extend(
            parse_xml(
                parse_text=False,
                sample_rate=DEFAULT_SAMPLE_RATE,
                xml_file=xml_file,
                wav_directory=wav_directory
            )
        )

    records_to_csv(content=records, manifest_path=join(manifest_path, "qasr_train.csv"))
    logger.info("QASR manifest creation complete.")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Process QASR dataset.")
    parser.add_argument(
        '--xml_directory',
        type=str,
        default='QASR/mgb2.1/release/train_20210109/xml',
        help='Path to the XML directory of QASR annotations.')
    parser.add_argument(
        '--wav_directory',
        type=str,
        default='QASR/alt/arabic-speech-web/mgb2.1/wav',
        help='Path to WAV files directory.'
    )
    parser.add_argument(
        '--manifest_path',
        type=str,
        default='./manifests',
        help='Path to save the manifest file'
    )
    args = parser.parse_args()

    prepare_qasr(
        xml_directory=args.xml_directory,
        wav_directory=args.wav_directory,
        manifest_path=args.manifest_path
    )
