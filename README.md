# Cross-Domain Robustness of Fine-Grained Multi-Label Persuasion Technique Detection

## Overview

This project investigates how well NLP models detect persuasion techniques across different text domains. It evaluates the impact of domain shift between online news articles and social media memes.

## Datasets

- **SemEval-2023 Task 3:** English online news paragraphs.
- **SemEval-2024 Task 4:** English meme text.

## Models

The project compares three categories of models:

- **Traditional ML:** TF-IDF with Logistic Regression and Linear SVC.
- **Deep Learning:** BiLSTM with pretrained word embeddings.
- **Transformers:** BERT, RoBERTa and DeBERTa-v3.

## Experimental Setup

Four evaluation conditions are used:

| Experiment | Training | Testing |
|---|---|---|
| E1 | News | News |
| E2 | Memes | Memes |
| E3 | News | Memes |
| E4 | Memes | News |

The evaluation includes Micro-F1, Macro-F1, precision, recall, training time and inference performance.

The project also investigates domain adaptation using Domain-Adversarial Neural Networks (DANN) with a Gradient Reversal Layer.

## Requirements

- Python
- PyTorch
- Transformers
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- SentencePiece
- Google Colab with Google Drive access

## Dataset Setup

Place the datasets in Google Drive using the following directory structure:

```text
DL_NLP_project/
├── 2023/
│   └── en/
└── 2024/
    └── subtask1/
```

Update the dataset paths in the notebook if your directory structure differs.

## Running the Project

1. Open the notebook in Google Colab.
2. Mount Google Drive.
3. Set the dataset paths.
4. Run the notebook cells in order.
5. Review the baseline model results.
6. Run the domain adaptation experiments when justified by the baseline results.
7. Review the evaluation metrics and cross-domain error analysis.

Experiment outputs and reproducibility records are saved in the `transformer_outputs` directory.




- Rishi Jain (I026)
- Lavanyansh Kain (I029)
- Aarya Mergu (I036)
