"""
==============================================================================
Gender Classification using Wav2Vec2 for Speech Segments

This script performs gender classification on speech segments stored in a CSV
manifest file. It utilizes the Wav2Vec2 model for sequence classification and
outputs the predicted gender labels to a CSV file.

Note: The script requires a pre-trained Wav2Vec2 model for gender recognition
and processes the dataset in batches for efficient inference.

To run this script: execute the following command:
`python script.py --manifest_file <path_to_manifest> --output_file <path_to_output_csv> --model_source <model_path> --batch_size <batch_size>`

Author:
-------
Haroun Elleuch, 2024
==============================================================================
"""

import argparse
import os
from logging import getLogger
from os import PathLike
from pathlib import Path
from typing import Union, Dict, List, Optional

import torch
from data_prep.utils.gpu import get_vram
from pandas import DataFrame, read_csv
from torch import device
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification, PreTrainedModel

from data_prep import DEFAULT_SAMPLE_RATE
from speechbrain.dataio.dataio import read_audio

logger = getLogger(__name__)


class GenderIDDataset(torch.utils.data.Dataset):
    """
    Custom Dataset class to load and prepare audio files for gender classification.

    Args:
        df (DataFrame): DataFrame containing the manifest information (ID, wav, start, end, etc.).
        sampling_rate (int, optional): The desired sampling rate for audio files. Defaults to `DEFAULT_SAMPLE_RATE`.
        max_audio_len (int, optional): Maximum length of audio to be processed in seconds. Defaults to 30 seconds.
    """

    def __init__(
            self,
            df: DataFrame,
            sampling_rate: int = DEFAULT_SAMPLE_RATE,
            max_audio_len: int = 30,
    ):
        self.df = df
        self.sampling_rate = sampling_rate
        self.max_audio_len = max_audio_len * sampling_rate

    def __len__(self):
        """
        Return the length of the dataset.

        Returns:
           int: The number of samples in the dataset.
        """
        return len(self.df)

    def __getitem__(self, idx: int):
        """
        Retrieve an item from the dataset given an index.

        Args:
            idx (int): Index of the sample to retrieve.

        Returns:
            dict: A dictionary containing input values for the model and other metadata.
        """
        row = self.df.iloc[idx]
        speech_array = read_audio({
            "file": row['wav'],
            "start": row["start"],
            "end": min(row["end"], row["start"] + self.max_audio_len)
        })

        item = row.to_dict()

        item["input_values"] = speech_array
        item["attention_mask"] = None

        return item


class CollateFunc:
    """
    Custom collate function to process batches of data for the model.

    Args:
        processor (Wav2Vec2FeatureExtractor): The feature extractor for Wav2Vec2 model.
        padding (Union[bool, str], optional): Padding configuration. Defaults to True.
        return_attention_mask (bool, optional): Whether to return attention mask. Defaults to False.
        sampling_rate (int, optional): Sampling rate of audio data. Defaults to `DEFAULT_SAMPLE_RATE`.
        pad_to_multiple_of (Optional[int], optional): Padding size. Defaults to None.
        max_length (Optional[int], optional): Maximum sequence length. Defaults to None.
    """

    def __init__(
            self,
            processor: Wav2Vec2FeatureExtractor,
            padding: Union[bool, str] = True,
            return_attention_mask: bool = False,
            sampling_rate: int = DEFAULT_SAMPLE_RATE,
            pad_to_multiple_of: Optional[int] = None,
            max_length: Optional[int] = None,
    ):
        self.sampling_rate = sampling_rate
        self.processor = processor
        self.padding = padding
        self.pad_to_multiple_of = pad_to_multiple_of
        self.return_attention_mask = return_attention_mask
        self.max_length = max_length

    def __call__(self, batch: List[Dict]):
        """
        Process a batch of data by padding and preparing it for the model.

        Args:
            batch (List[Dict]): List of dictionaries, each containing a speech sample.

        Returns:
            dict: A dictionary containing processed input values and attention mask.
        """
        input_values = [item["input_values"] for item in batch]
        input_values = pad_sequence(input_values, batch_first=True)

        # Process the input_values using the processor
        processed_batch = self.processor(
            input_values,
            sampling_rate=self.sampling_rate,
            return_tensors="pt",
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_attention_mask=self.return_attention_mask,
        )

        # Collect all keys and values from the batch
        all_keys = {key: [item[key] for item in batch] for key in batch[0].keys()}

        # Add processed input_values and attention_mask to the dictionary
        all_keys["input_values"] = processed_batch.input_values
        if self.return_attention_mask:
            all_keys["attention_mask"] = processed_batch.attention_mask if self.return_attention_mask else None

        return all_keys


def predict(
        dataloader: DataLoader,
        model: PreTrainedModel,
        output_file: Union[str, PathLike],
        device: Union[str, device],
        id2label: dict
):
    """
    Perform inference using the given model and save the predictions to a CSV file.

    Args:
        dataloader (DataLoader): DataLoader for the dataset to be classified.
        model (PreTrainedModel): Pretrained model used for classification.
        output_file (Union[str, PathLike]): Path to the output CSV file to store predictions.
        device (Union[str, device]): Device to run the inference on (e.g., 'cpu' or 'cuda').
        id2label (dict): Dictionary mapping predicted label indices to human-readable labels.
    """
    model.to(device)
    model.eval()
    pbar = tqdm(dataloader, desc="Classifying segments...", unit="utt.")

    with torch.no_grad():
        for batch in pbar:
            input_values = batch['input_values'].to(device)
            input_values = input_values.permute(1, 0, 2)
            attention_mask = None
            try:
                logits = model(input_values.squeeze(1), attention_mask=attention_mask).logits
                scores = F.softmax(logits, dim=-1)
                batch_predictions = torch.argmax(scores, dim=1).cpu().detach().numpy()
                pbar.set_postfix(memory=get_vram())

                batch_results = []
                for i, predicted_gender in enumerate(batch_predictions):
                    row = {key: batch[key][i] for key in batch if key not in ["input_values", "attention_mask"]}
                    row["predicted_gender"] = id2label[predicted_gender]
                    batch_results.append(row)

                # Save batch results to CSV
                batch_df = DataFrame(batch_results)
                batch_df.to_csv(output_file, mode='a', header=not Path(output_file).exists(), index=False)
            except RuntimeError as cuda_error:
                if "CUDA out of memory" in str(cuda_error):
                    logger.warning(f"CUDA OOM error for batch: {batch['ID']}")
                    torch.cuda.empty_cache()  # Clear the CUDA cache to free memory
                    continue
                else:
                    raise cuda_error

    logger.info(f"Results saved to {output_file}.")


def get_gender(
        csv_manifest: Union[str, PathLike],
        output_file: Union[str, PathLike],
        label2id: Optional[Dict] = None,
        id2label: Optional[Dict] = None,
        device: Union[str, device, None] = None,
        model_name_or_path: str = "alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech",
        num_labels: int = 2,
        batch_size: int = 16,
):
    """
    Main function to perform gender classification on audio data.

    Args:
        csv_manifest (Union[str, PathLike]): Path to the CSV manifest file containing audio segments.
        output_file (Union[str, PathLike]): Path to save the output CSV file with predictions.
        label2id (Optional[Dict], optional): Mapping of gender labels to ID. Defaults to {"female": 0, "male": 1}.
        id2label (Optional[Dict], optional): Mapping of ID to human-readable gender labels. Defaults to {0: "female", 1: "male"}.
        device (Union[str, device, None], optional): The device to run inference on. Defaults to "cuda" if available, else "cpu".
        model_name_or_path (str, optional): The pretrained model path. Defaults to "alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech".
        num_labels (int, optional): Number of output labels (genders). Defaults to 2.
        batch_size (int, optional): Batch size for inference. Defaults to 16.
    """
    if label2id is None:
        label2id = {"female": 0, "male": 1}
    if id2label is None:
        id2label = {0: "female", 1: "male"}
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}.")

    logger.info("Loading model.")
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name_or_path)
    model = Wav2Vec2ForSequenceClassification.from_pretrained(
        pretrained_model_name_or_path=model_name_or_path,
        num_labels=num_labels,
        label2id=label2id,
        id2label=id2label,
    )

    # Load existing IDs to skip
    existing_ids = set()
    if Path(output_file).exists():
        existing_df = read_csv(output_file)
        existing_ids = set(existing_df["ID"])

    if len(existing_ids) > 0:
        logger.info(f"Skipping {len(existing_ids)} segments already processed.")

    # Load and filter data
    df = read_csv(csv_manifest, low_memory=False)
    df = df[~df["ID"].isin(existing_ids)]
    dataset = GenderIDDataset(df=df, max_audio_len=30)

    data_collator = CollateFunc(
        processor=feature_extractor,
        padding=True,
        sampling_rate=16000,
        return_attention_mask=False,
    )

    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        collate_fn=data_collator,
        shuffle=False,
    )

    predict(dataloader=dataloader, model=model, output_file=output_file, device=device, id2label=id2label)


def run_gender_id(
        csv_manifest: Union[str, os.PathLike],
        output_file: Union[str, os.PathLike],
        model_source: Union[str, os.PathLike] = "alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech",
        batch_size: int = 16
):
    """
    Set up and run the gender identification inference process.

    This function prepares the environment for gender identification on audio data,
    loading a pre-trained Wav2Vec2 model, reading the provided CSV manifest,
    and calling the `get_gender` function to make predictions and save results.

    Args:
        csv_manifest (Union[str, os.PathLike]): Path to the input dataset manifest CSV file.
        output_file (Union[str, os.PathLike]): Path to save the inference results CSV.
        model_source (Union[str, os.PathLike], optional): Path to the pre-trained Wav2Vec2 model (default:
            "alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech").
        batch_size (int, optional): Batch size for inference (default: 16).

    """
    logger.info("Setting up.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    label2id = {"female": 0, "male": 1}
    id2label = {0: "female", 1: "male"}

    output_dir = os.path.dirname(output_file)
    os.makedirs(output_dir, exist_ok=True)

    get_gender(
        model_name_or_path=model_source,
        csv_manifest=csv_manifest,
        output_file=output_file,
        label2id=label2id,
        id2label=id2label,
        device=device,
        num_labels=2,
        batch_size=batch_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dialect Classification Inference Script")
    parser.add_argument("--manifest_file", required=True, help="Path to the input dataset manifest CSV")
    parser.add_argument("--output_file", required=True, help="Path for saving inference results CSV")
    parser.add_argument("--model_source", required=True, help="Path to the pretrained model source")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for inference")
    args = parser.parse_args()

    run_gender_id(
        csv_manifest=args.manifest_file,
        output_file=args.output_file,
        model_source=args.model_source,
        batch_size=args.batch_size
    )
