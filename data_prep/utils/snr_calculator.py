import csv
import logging
import os
import sys

import numpy as np
from scipy.io import wavfile
from tqdm import tqdm


def compute_snr_segment(wav_path, start_frame, stop_frame):
    """Compute SNR for a segment of a wav file using frame indices."""
    sample_rate, data = wavfile.read(wav_path)

    if sample_rate != 16_000:
        raise ValueError(f"The sample rate is not the expected 16 khz, obtained value: {sample_rate}")

    if data.ndim > 1:
        data = data.mean(axis=1)  # Convert to mono if stereo

    segment = data[start_frame:stop_frame]

    if len(segment) == 0:
        raise ValueError("Empty segment (check start/stop values)")

    signal_power = np.mean(segment ** 2)
    noise = segment - np.mean(segment)
    noise_power = np.mean(noise ** 2)

    if noise_power == 0:
        raise ValueError("Zero noise power, invalid SNR")

    snr = 10 * np.log10(signal_power / noise_power)
    return snr


def load_processed_ids(output_csv_path):
    """Load processed segment IDs from existing output CSV."""
    processed_ids = set()
    if os.path.exists(output_csv_path):
        with open(output_csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                processed_ids.add(row["ID"])
    return processed_ids


def process_csv(input_csv_path, output_csv_path):
    """Compute SNR for each segment defined in the CSV file."""
    processed_ids = load_processed_ids(output_csv_path)
    is_new_file = not os.path.exists(output_csv_path)

    with open(input_csv_path, "r", newline="") as infile, \
            open(output_csv_path, "a", newline="") as outfile:

        reader = list(csv.DictReader(infile))
        fieldnames = reader[0].keys()
        if "snr" not in fieldnames:
            fieldnames = list(fieldnames) + ["snr"]

        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        if is_new_file:
            writer.writeheader()

        for row in tqdm(reader, desc="Computing SNR", unit="seg"):
            seg_id = row["ID"]

            if seg_id in processed_ids:
                logging.info(f"Skipping already processed segment: {seg_id}")
                continue

            try:
                wav_path = row["wav"]
                start_frame = int(row["start"])
                stop_frame = int(row["end"])

                snr = compute_snr_segment(wav_path, start_frame, stop_frame)
                row["snr"] = f"{snr:.2f}"
                logging.info(f"{seg_id}: SNR = {row['snr']} dB")
            except Exception as e:
                logging.warning(f"{seg_id}: Error - {str(e)}")
                row["snr"] = "error"

            writer.writerow(row)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python snr_calculator.py input_segments.csv output_results.csv")
        sys.exit(1)

    input_csv = sys.argv[1]
    output_csv = sys.argv[2]

    process_csv(input_csv, output_csv)
    logging.info(f"SNR computation complete. Results saved to {output_csv}")
