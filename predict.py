import argparse
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from peft import PeftModel


MODEL_NAME = "facebook/esm2_t6_8M_UR50D"
HIDDEN_SIZE = 320
NUM_CLASSES = 10
MAX_LENGTH = 1024

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "final_lora_model"
ADAPTER_DIR = MODEL_DIR / "lora_adapter"
CLASSIFIER_PATH = MODEL_DIR / "classifier.pth"

AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWYBXZJUO")


def clean_sequence(sequence):
    sequence = "".join(sequence.split()).upper()

    if sequence.endswith("*"):
        sequence = sequence[:-1]

    if not sequence:
        raise ValueError("The protein sequence is empty.")

    invalid = sorted(set(sequence) - AMINO_ACIDS)
    if invalid:
        raise ValueError(
            f"Unsupported characters in sequence: {invalid}"
        )

    return sequence


def read_fasta(fasta_path):
    records = []
    current_name = None
    current_sequence = []

    with open(fasta_path, "r") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            if line.startswith(">"):
                if current_name is not None:
                    records.append(
                        (current_name, clean_sequence(
                            "".join(current_sequence)
                        ))
                    )

                current_name = line[1:].strip() or f"Sequence_{len(records)+1}"
                current_sequence = []
            else:
                if current_name is None:
                    raise ValueError(
                        "Invalid FASTA file: sequence data must follow a header beginning with >."
                    )
                current_sequence.append(line)

    if current_name is not None:
        records.append(
            (current_name, clean_sequence("".join(current_sequence)))
        )

    if not records:
        raise ValueError("No protein sequences were found in the FASTA file.")

    return records


def load_model(device):
    if not ADAPTER_DIR.exists():
        raise FileNotFoundError(f"LoRA adapter not found: {ADAPTER_DIR}")

    if not CLASSIFIER_PATH.exists():
        raise FileNotFoundError(
            f"Classifier weights not found: {CLASSIFIER_PATH}"
        )

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))

    base_model = AutoModel.from_pretrained(MODEL_NAME)
    protein_model = PeftModel.from_pretrained(
        base_model,
        str(ADAPTER_DIR)
    )

    classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(HIDDEN_SIZE, NUM_CLASSES)
    )

    classifier_state = torch.load(
        CLASSIFIER_PATH,
        map_location="cpu",
        weights_only=True
    )
    classifier.load_state_dict(classifier_state)

    protein_model.to(device)
    classifier.to(device)

    protein_model.eval()
    classifier.eval()

    return tokenizer, protein_model, classifier


def predict(records):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer, protein_model, classifier = load_model(device)

    sequences = [sequence for _, sequence in records]

    encoded = tokenizer(
        sequences,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    with torch.no_grad():
        outputs = protein_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        embeddings = outputs.last_hidden_state

        mask = attention_mask.unsqueeze(-1).to(embeddings.dtype)

        pooled_embeddings = (
            (embeddings * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1)
        )

        logits = classifier(pooled_embeddings)
        probabilities = torch.softmax(logits, dim=1)

        confidences, predicted_classes = probabilities.max(dim=1)

    print(f"Device: {device}")
    print("\nPrediction results")
    print("-" * 55)

    for (name, sequence), predicted_class, confidence in zip(
        records,
        predicted_classes.cpu().tolist(),
        confidences.cpu().tolist()
    ):
        print(f"Sequence: {name}")
        print(f"Sequence length: {len(sequence)}")
        print(f"Predicted class ID: {predicted_class}")
        print(f"Confidence: {confidence:.4f} ({confidence * 100:.2f}%)")
        print("-" * 55)


def main():
    parser = argparse.ArgumentParser(
        description="Predict protein localization class using ESM-2 with LoRA."
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--sequence",
        type=str,
        help="A raw amino acid protein sequence."
    )
    group.add_argument(
        "--fasta",
        type=str,
        help="Path to a FASTA file containing protein sequences."
    )

    args = parser.parse_args()

    if args.sequence:
        records = [
            ("Input_Sequence", clean_sequence(args.sequence))
        ]
    else:
        records = read_fasta(args.fasta)

    predict(records)


if __name__ == "__main__":
    main()
