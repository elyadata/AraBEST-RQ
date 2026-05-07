# Dataset Preparation Pipeline for ASR and SSL

## Overview

This pipeline automates the preparation and combination of multiple Arabic speech datasets for **Automatic Speech
Recognition (ASR)** and **Self-Supervised Learning (SSL)** tasks. It processes each dataset, generates CSV manifests,
and combines them into unified datasets for training and evaluation.

This tool supports datasets like **MASC**, **Common Voice**, **LibriVox**, **ADI17**, and others, making it easy to
integrate diverse sources into a cohesive dataset.
The exhaustive list of supported datasets is provided in the [catalog](DATASET_CATALOG.md).

---

## Features

- **Dataset Preparation**: Handles data cleaning, splitting, and standardization for individual datasets.
- **Manifest Combination**: Combines manifests across datasets for `train`, `dev`, and `test` splits.
- **Configurable Parameters**: YAML-based configuration allows you to set parameters like segment duration, sampling
  rate, and dataset-specific options.
- **Error Handling**: Ensures datasets are validated before processing and provides detailed logging for
  troubleshooting.

---

## Prerequisites

1. **Required Libraries**:
   Install additional dependencies needed for data preparation using:
   ```bash
   pip install -r ../additional_requirements.txt
   ```
   Make sure you have `FFMPEG` installed on your system and added to your `PATH` environment variable.
2. **Datasets**:
    - Ensure all datasets are downloaded and stored in the paths specified in the `config.yaml` file.
    - Refer to the dataset-specific preparation scripts (e.g., `common_voice.py`, `masc.py`) for dataset requirements
      and preprocessing instructions.

---

## Pipeline Setup

1. **Prepare the Configuration File**:
    - Open `config.yaml` and specify the paths to your datasets and manifest directory.
    - Set parameters like `max_segment_duration`, `min_segment_duration`, and dataset-specific options.

   Example:
   ```yaml
   max_segment_duration: 10.0
   min_segment_duration: 2.0
   
   datasets:
     masc:
       dataset_path: "/path/to/MASC"
       include_transcripts: true
     common_voice:
       dataset_path: "/path/to/CommonVoice"
   manifest_path: "/path/to/save/manifests"
   ```

3. **Run the Pipeline**:
   Execute the main script to process and combine datasets:
   ```bash
   cd ..
   conda activate arabic_ssl
   python -m data_prep.prepare_all data_prep/config.yaml
   ```

---

## Expected Outputs

- CSV manifests for each dataset and split (`train`, `dev`, `test`) saved in the specified `manifest_path`.
- A single combined manifest for each split (e.g., `train.csv`, `dev.csv`, `test.csv`).

---

## Notes on Duration

The time required to run the pipeline depends on:

1. **Size of the Datasets**:
    - Larger datasets may take several hours to process.
2. **Hardware Resources**:
    - Multi-threaded processing is not implemented; faster storage and CPUs will help reduce runtime.
3. **Preprocessing Steps**:
    - Splitting long segments, cleaning invalid files, and combining manifests can be time-consuming.

---

## Troubleshooting

- **Dataset Not Found**:
    - Ensure the `dataset_path` in `config.yaml` points to the correct directory.
- **Dependencies Missing**:
    - Ensure all dependencies are installed using `pip install -r ../additional_requirements.txt`.
- **Long Processing Time**:
    - Consider processing datasets individually using their corresponding preparation scripts.

---

## License

All datasets are subject to their own licenses.
