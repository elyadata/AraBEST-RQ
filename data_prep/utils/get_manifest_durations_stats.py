import pandas as pd
import argparse


def analyze_duration(csv_file):
    # Load the CSV file
    df = pd.read_csv(csv_file)

    # Ensure the 'duration' column exists and is of type float
    if 'duration' not in df.columns:
        raise ValueError("The CSV file does not contain a 'duration' column.")

    df['duration'] = pd.to_numeric(df['duration'], errors='coerce')  # Convert to float, handling errors
    df = df.dropna(subset=['duration'])  # Drop rows with NaN values in duration

    if df.empty:
        raise ValueError("No valid 'duration' values found in the dataset.")

    # Compute statistics
    total_duration=df['duration'].sum()
    min_duration = df['duration'].min()
    max_duration = df['duration'].max()
    mean_duration = df['duration'].mean()
    std_dev_duration = df['duration'].std()
    quartile_25 = df['duration'].quantile(0.25)
    median_duration = df['duration'].median()
    quartile_75 = df['duration'].quantile(0.75)
    quartile_80 = df['duration'].quantile(0.80)
    quartile_90 = df['duration'].quantile(0.90)
    quartile_99 = df['duration'].quantile(0.99)

    # Print results
    hours, remainder = divmod(int(total_duration), 3600)
    minutes, seconds = divmod(remainder, 60)
    formatted_duration = f"{hours:02}:{minutes:02}:{seconds:02}"
    print(f"Total Duration: {total_duration:.2f} seconds = {formatted_duration}")
    print()
    print(f"Minimum Duration: {min_duration}")
    print(f"Maximum Duration: {max_duration}")
    print(f"Mean Duration: {mean_duration}")
    print(f"Standard Deviation: {std_dev_duration}")
    print()
    print(f"25th Percentile (Q25): {quartile_25}")
    print(f"Median Duration: {median_duration}")
    print(f"75th Percentile (Q75): {quartile_75}")
    print(f"80th Percentile (Q80): {quartile_80}")
    print(f"90th Percentile (Q90): {quartile_90}")
    print(f"99th Percentile (Q99): {quartile_99}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze duration column in a CSV file.")
    parser.add_argument("csv_file", type=str, help="Path to the CSV file", default="../../manifests/train.csv", nargs="?")
    args = parser.parse_args()

    analyze_duration(args.csv_file)
