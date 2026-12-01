# Cross-Domain Sentiment Classification

## Overview

This project investigates the effectiveness of transfer learning for sentiment classification across different domains when labeled target-domain data is limited.

The objective is to train a sentiment classification model on movie reviews and evaluate its ability to generalize to product reviews, before improving its performance through domain adaptation.

## Objectives

- Develop a traditional machine learning baseline.
- Fine-tune a pre-trained DistilBERT model.
- Evaluate cross-domain generalization.
- Adapt the model using a limited number of labeled target-domain samples.
- Compare model performance before and after domain adaptation.

## Datasets

| Domain | Dataset | Sentiment labels |
|---|---|---|
| Source | IMDB Movie Reviews | Positive / Negative |
| Target | Amazon Product Reviews | Positive / Negative |

## Methodology

### 1. Data Preparation (ETL)

- Data extraction and cleaning.
- Removal of duplicates and conflicting labels.
- Training, validation and test set preparation.
- Data leakage prevention.

### 2. Traditional Machine Learning Baseline

- TF-IDF feature extraction.
- Logistic Regression classification.
- In-domain and cross-domain evaluation.

### 3. DistilBERT Fine-Tuning

- Pre-trained DistilBERT model.
- Maximum sequence length of 256 tokens.
- Fine-tuning on labeled IMDB reviews.
- Evaluation on IMDB and Amazon reviews.

### 4. Domain Adaptation

The source-trained DistilBERT model is further fine-tuned using 500 labeled Amazon reviews to investigate whether limited target-domain data can improve classification performance.

### 5. Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Weighted F1-score
- Confusion matrices

## Experimental Results

### Amazon Confusion Matrices

![Amazon Confusion Matrices](results/amazon_confusion_matrices.png)

### DistilBERT Learning Curves

![DistilBERT Learning Curves](results/distilbert_amazon_learning_curves.png)

## Technologies

- Python 3.11
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Jupyter Notebook

## Project Structure

```text
Cross-Domain-Sentiment-Classification/
├── 01_etl.ipynb
├── 02_baseline.ipynb
├── 03_distilbert.ipynb
├── 04_demo.ipynb
├── results/
│   ├── amazon_confusion_matrices.png
│   └── distilbert_amazon_learning_curves.png
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/ybre4K/Cross-Domain-Sentiment-Classification.git
cd Cross-Domain-Sentiment-Classification
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

GPU acceleration is recommended for DistilBERT training. The original experiments were conducted using PyTorch with CUDA 12.6.

## Usage

Execute the notebooks in the following order:

1. `01_etl.ipynb` — Data extraction and preprocessing.
2. `02_baseline.ipynb` — Traditional machine learning baseline.
3. `03_distilbert.ipynb` — Fine-tuning, domain adaptation and evaluation.
4. `04_demo.ipynb` — Interactive sentiment prediction demonstration.

Datasets and trained model weights are not included in the repository due to their size. They must be obtained or generated before running the corresponding experiments.

## Limitations

- Limited labeled target-domain data.
- Computational cost of Transformer fine-tuning.
- Input truncation due to the maximum sequence length.
- Evaluation limited to two domains.

## Academic Context

**University:** Mohammed V University — Faculty of Sciences, Rabat

**Module:** Transfer Learning for Data Mining

**Supervisor:** Prof. Mohammed Benkhalifa

**Author:** Youssef Atattou
