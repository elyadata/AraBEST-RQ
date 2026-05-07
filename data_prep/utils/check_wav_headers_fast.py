import argparse
import pandas as pd
import os
from tqdm import tqdm
import torchaudio
import csv


def parse_args():
    parser = argparse.ArgumentParser(description="Fast sanity check of audio manifest.")
    parser.add_argument(
        "--manifest",
        type=str,
        default="/lustre/fswork/projects/rech/slp/uxx18ce/arabic_ssl/manifests/train.csv",
        help="Path to the CSV manifest containing audio file paths (column 'wav')",
    )
    parser.add_argument(
        "--output_bad",
        type=str,
        default="/lustre/fswork/projects/rech/slp/uxx18ce/bad_ssl_audios.csv",
        help="Path to save rows with missing or unreadable audio",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of rows to check (for faster testing)",
    )
    return parser.parse_args()

def main():
    args = parse_args()

    print(f"📄 Loading manifest: {args.manifest}")
    df = pd.read_csv(args.manifest)

    if args.limit:
        df = df.head(args.limit)
        print(f"🔍 Limiting check to first {args.limit} entries.")

    output_dir = os.path.dirname(args.output_bad)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # Open output_bad in append mode and write headers only if file doesn't exist
    file_exists = os.path.exists(args.output_bad)
    with open(args.output_bad, mode='a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(df.columns) + ["error"])
        if not file_exists:
            writer.writeheader()

        for _, row in tqdm(df.iterrows(), total=len(df)):
            wav_path = row["wav"]
            error = None

            if not os.path.exists(wav_path):
                error = "Missing file"
            else:
                try:
                    torchaudio.info(wav_path, backend="soundfile")
                except Exception as e:
                    error = str(e)

            if error:
                row_dict = row.to_dict()
                row_dict["error"] = error
                writer.writerow(row_dict)
                print(f"❌ Error: {error} | File: {wav_path}")

    print("✅ Done checking manifest.")

if __name__ == "__main__":
    main()
