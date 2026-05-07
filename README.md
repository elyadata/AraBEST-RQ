# **Arabic Speech SSL**

This repository contains tools and resources for **Arabic Speech Self-Supervised Learning (SSL)**, including modules for
**data preparation**, **model training** using **SpeechBrain**. The goal is to facilitate research and development in
Arabic speech processing.

---

## **Table of Contents**

- [**Arabic Speech SSL**](#arabic-speech-ssl)
    - [**Table of Contents**](#table-of-contents)
    - [**Overview**](#overview)
    - [**Features**](#features)
    - [**Installation and Setup**](#installation-and-setup)
        - [**Prerequisites**](#prerequisites)
        - [**Setup**](#setup)
    - [**Data Preparation**](#data-preparation)
    - [**Model Training with SpeechBrain**](#model-training-with-speechbrain)
    - [**Citation**](#citation)
    - [**License**](#license)

---

## **Overview**

This repository includes:

- **Data Preparation Module**: Scripts to preprocess raw audio and text data into a format compatible with SpeechBrain
  recipes.
- **SpeechBrain Recipes**: Custom recipes for training Arabic SSL models.

The focus is on handling **Arabic dialectal diversity**, enabling efficient **SSL** training with large-scale datasets.

---

## **Features**

- Support for Arabic speech datasets (e.g., **ADI-17**, custom dialect datasets).
- Utilities for audio preprocessing, clustering, and segmentation.
- Integration with **SpeechBrain** for model training.

---

## **Installation and Setup**

### **Prerequisites**

Ensure the following dependencies are installed:

- Python >= 3.8
- [SpeechBrain](https://github.com/speechbrain/speechbrain)
- ffmpeg (for audio processing)
- PyTorch (version compatible with your GPU/CPU)

### **Setup**

Clone this repository and set up the environment:

```bash
# Clone the repository
git clone https://github.com/helleuch/arabic_ssl.git
cd arabic_ssl

# Create a virtual environment (Eg. using conda)
conda create -n arabic_ssl python=3.11
conda activate arabic_ssl  
```

Install speechbrain:

- from PyPi:

``` bash
pip install speechbrain 
```

- Or from source (recommended):

```bash
cd .. # Or another root directory of your choice
git clone https://github.com/speechbrain/speechbrain.git
cd speechbrain
pip install -r requirements.txt
pip install --editable .
```

Install project dependencies:

```bash
cd ../arabic_ssl # Go back to this project's directory
pip install -r additional_requirements.txt
```

Ensure **ffmpeg** is available in your system path.

- Linux:

```bash
sudo apt update
sudo apt install ffmpeg
ffmpeg -version # To verify installation
```

- Mac:

```bash
brew install ffmpeg
ffmpeg -version
```

- Windows:

```bash
winget install --id=Gyan.FFmpeg  -e # Using WinGet
```

**Note:** There are alternative ways to install FFMPEG you can learn more on
the [official website](https://ffmpeg.org/).

---

## **Data Preparation**

Generate SpeechBrain-compatible CSV files with columns like `ID`, `wav`, `start`, `end`, `duration`, and `dialect` for
more than 20 Arabic
speech datasets !  
For more details, refer to the [data preparation guide](data_prep/README.md). All supported datasets are listed in
the [catalog](data_prep/DATASET_CATALOG.md).

## **Model Training with SpeechBrain**

Use the provided **SpeechBrain recipe** to train SSL models for Arabic dialect identification. The recipe
uses [SpeechBrain's BestRQ implementation](https://github.com/speechbrain/speechbrain/tree/dc57e8fbece1bc042d4bbd09a9315f2cb41bad69/recipes/LibriSpeech/self-supervised-learning/BEST-RQ)

---

## **Citation**

If you use this project in your research, please cite: TBD.

<!-- ```bibtex
@misc{elleuch2026arabestrqmultidialectalarabic,
      title={Ara-Best-RQ: Multi Dialectal Arabic SSL}, 
      author={Haroun Elleuch and Ryan Whetten and Salima Mdhaffar and Yannick Estève and Fethi Bougares},
      year={2026},
      eprint={2603.21900},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2603.21900}, 
}

