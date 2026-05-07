import argparse
import logging
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import torchaudio
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler()])

logger = logging.getLogger(__name__)


def get_sampling_rate(file_path):
    try:
        _, sr = torchaudio.load(file_path)
        if sr != 16000:
            logger.warning(f"File {file_path} has a sampling rate of {sr} Hz (Expected: 16000 Hz)")
        return sr
    except Exception as e:
        logger.error(f"Error reading {file_path}: {e}")
        return None


def check_sampling_rates(csv_file):
    logger.info("Loading CSV file...")
    df = pd.read_csv(csv_file)

    # Ensure the 'wav' column exists
    if 'wav' not in df.columns:
        raise ValueError("The CSV file does not contain a 'wav' column.")

    logger.info("Extracting unique file paths...")
    file_paths = set(df['wav'].dropna().unique())
    logger.info(f"Found {len(file_paths)} unique audio files.")

    sampling_rates = set()

    logger.info("Starting parallel processing to check sampling rates...")
    with ThreadPoolExecutor() as executor:
        results = list(
            tqdm(
                executor.map(
                    get_sampling_rate,
                    file_paths),
                total=len(file_paths),
                desc="Processing Files"))
        sampling_rates.update(filter(None, results))

    logger.info("Processing completed.")
    logger.info("Unique Sampling Rates:")
    for rate in sorted(sampling_rates):
        logger.info(f"- {rate} Hz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check sampling rates of audio files listed in a CSV file.")
    parser.add_argument("csv_file", type=str, help="Path to the CSV file",
                        default="../../manifests/train.csv", nargs="?")
    args = parser.parse_args()

    logger.info("Starting sampling rate check...")
    check_sampling_rates(args.csv_file)
    logger.info("Sampling rate check completed.")
