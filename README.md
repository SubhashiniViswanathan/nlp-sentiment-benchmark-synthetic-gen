# Hybrid Neural Network Benchmarking and Synthetic Data Generation for Sentiment Analysis

An end-to-end NLP benchmarking pipeline that evaluates and compares five hybrid deep learning architectures on binary sentiment classification (IMDB movie reviews), alongside a template-based synthetic data generator for scaling text classification datasets.

---

## Project Overview

Rather than relying on a single neural architecture, this project systematically benchmarks five recurrent, convolutional, and attention-based hybrid models using **3-Fold Stratified Cross-Validation**. It tracks both classification quality (Accuracy, Precision, Recall, F1-Score, ROC-AUC) and deployment readiness (training time and per-sample inference speed).

Additionally, it includes a synthetic dataset generation module capable of creating 100,000+ labeled sentiment samples (IMDB-style reviews and social media/Twitter-style text with hashtags and emojis) for data augmentation and pipeline stress-testing.

---

## Architectures Benchmarked

1. **BiLSTM + CNN:** Combines 1D Convolution (`Conv1D`) and `MaxPooling1D` for local n-gram feature extraction with a Bidirectional LSTM for sequential context.
2. **CNN + BiLSTM + Attention:** Adds a self-attention layer and `GlobalAveragePooling1D` on top of convolutional and recurrent layers to weight salient sentiment tokens.
3. **BiLSTM + Attention:** Uses Bidirectional LSTM sequences paired with an Attention mechanism to capture long-range dependencies.
4. **GRU + LSTM:** Stacks Bidirectional GRU and Bidirectional LSTM layers with heavy dropout regularization (`0.5`) for multi-level temporal modeling.
5. **Embedding + BiLSTM:** A clean baseline pairing trainable word embeddings (`256-dim`) with a Bidirectional LSTM classifier.

---

## Key Features

* **Automated Text Preprocessing:** Lowercasing, HTML tag removal, regex noise filtering, vocabulary capping (`50,000` tokens with `<OOV>` handling), and sequence padding (`max_len = 400`).
* **Rigorous Cross-Validation:** 3-Fold `StratifiedKFold` split with `EarlyStopping` and `ReduceLROnPlateau` callbacks to prevent overfitting.
* **Comprehensive Evaluation Suite:**
  * Classification Reports & Averaged Confusion Matrices across folds
  * Accuracy, Precision, Recall, F1-Score, and ROC-AUC metrics
  * Training/Validation Loss & Accuracy curves, ROC curves, and Precision-Recall curves
  * Overfitting/Underfitting automated diagnostic checks
* **Latency & Throughput Profiling:** Measures total training duration, inference latency (`ms/sample`), and throughput (`samples/sec`).
* **Synthetic Data Generator:** Generates balanced synthetic corpora (`50,000` IMDB-style reviews + `50,000` Twitter-style posts) for testing data pipelines at scale.

---

## Repository Structure

```text
├── sentiment_benchmarking.py      # Main training, 3-fold CV evaluation, and latency profiling script
├── synthetic_data_generator.py    # Synthetic IMDB & Twitter dataset generation script
├── model_comparison_results.csv   # Exported benchmark metrics across all 5 architectures
└── README.md                      # Project documentation