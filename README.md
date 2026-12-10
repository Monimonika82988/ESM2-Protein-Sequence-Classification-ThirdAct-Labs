# Protein Sequence Classification Using ESM-2

## Project Overview
This project classifies protein sequences into 10 subcellular-localization classes using ESM-2.

Two approaches were implemented:
1. Frozen ESM-2 embeddings with a trainable classification head.
2. LoRA fine-tuning of ESM-2 with a trainable classification head.

## Dataset
- Source: https://huggingface.co/datasets/SaProtHub/Dataset-Subcellular_Localization-DeepLoc
- Download date: December 2026; exact date was not recorded.
- Original records: 13,150
- Cleaned unique sequences: 12,870
- Number of classes: 10
- Input: Protein amino-acid sequences
- Target: Numeric subcellular-localization class ID

### Class Distribution
| Class ID | Sequences |
|---:|---:|
| 0 | 3,647 |
| 1 | 2,353 |
| 2 | 1,787 |
| 3 | 1,473 |
| 4 | 1,263 |
| 5 | 828 |
| 6 | 720 |
| 7 | 341 |
| 8 | 306 |
| 9 | 152 |
| **Total** | **12,870** |

## Data Preparation and Leakage Prevention
- MMseqs2 clustering: 30% minimum sequence identity and 80% coverage.
- Group-aware stratified splitting using StratifiedGroupKFold.
- Cluster IDs were used as groups.
- No cluster overlap was detected between the three splits.

| Split | Sequences |
|---|---:|
| Training | 10,280 |
| Validation | 1,287 |
| Testing | 1,303 |

## Model Configuration
- Backbone: facebook/esm2_t6_8M_UR50D
- Hidden size: 320
- Maximum token length: 1,024
- Output classes: 10
- Pooling: Attention-mask-aware mean pooling

### Frozen Baseline
- Frozen ESM-2 backbone
- Classification head: Dropout(0.2) + Linear(320, 10)
- Optimizer: Adam
- Learning rate: 0.001
- Weight decay: 0.0001
- Epochs: 15
- Loss: Weighted cross-entropy

### LoRA Fine-Tuning
- LoRA rank: 8
- LoRA alpha: 16
- LoRA dropout: 0.1
- Target modules: query and value
- LoRA learning rate: 0.00001
- Classification-head learning rate: 0.001
- Optimizer: AdamW
- Weight decay: 0.01
- Epochs: 5
- Gradient clipping: 1.0

## Test Results
| Metric | Frozen baseline | LoRA fine-tuned |
|---|---:|---:|
| Accuracy | 0.6094 | 0.6807 |
| Macro Precision | 0.5160 | 0.6327 |
| Macro Recall | 0.5543 | 0.5579 |
| Macro F1 | 0.5235 | 0.5690 |
| Macro ROC-AUC | 0.9042 | 0.9220 |
| Macro PR-AUC | 0.5272 | 0.6048 |

The LoRA model improved accuracy, Macro-F1, Macro ROC-AUC, and Macro PR-AUC.
Classes 8 and 9 remain challenging. Class imbalance and sequence similarity are possible contributing factors, not confirmed causes.

## Training Curves and Error Analysis
- loss_curves.png: Training and validation loss curves.
- lora_confusion_matrix.png: LoRA confusion matrix.
- model_comparison.csv: Model metric comparison.
- lora_error_analysis.csv: Class-wise error analysis.
- five_misclassified_sequences.csv: Five selected misclassified test sequences.

## Model Artifacts
- final_lora_model/lora_adapter/: LoRA adapter weights and configuration.
- final_lora_model/classifier.pth: Classification-head weights.
- final_lora_model/model_metadata.json: Model configuration and metrics.
- lora_best_model.pth: Best training checkpoint.

## Inference
Raw sequence:
```bash
python predict.py --sequence "MKWVTFISLLFLFSSAYS"
```

FASTA file:
```bash
python predict.py --fasta input.fasta
```

The script returns a numeric predicted class ID and softmax confidence.

## Installation
```bash
pip install -r requirements.txt
```
A compatible PyTorch installation is required. A CUDA-enabled build is recommended for GPU inference.

## Limitations
- Class labels are numeric IDs; consult the dataset's official label mapping for biological names.
- Sequences longer than 1,024 tokens may be truncated.
- Class imbalance affects minority-class performance.
- Softmax confidence is not necessarily calibrated.
- Performance on this test set does not guarantee performance on all unseen proteins.

## Environment
- Kaggle Tesla T4 GPU
- PyTorch 2.11.0+cu130
- PEFT 0.21.2
