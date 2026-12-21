# =========================================================
# CLEAN, LEAK-FREE NLP MODEL COMPARISON PIPELINE
# =========================================================

import gc
import os
import re
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    auc,
)

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.layers import (
    Input,
    Embedding,
    Conv1D,
    MaxPooling1D,
    Bidirectional,
    LSTM,
    GRU,
    Dense,
    Dropout,
    Attention,
    GlobalAveragePooling1D,
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# =========================================================
# CONFIGURATION
# =========================================================

DATA_PATH = "/content/Cleaned_IMDB_Dataset_25k.csv"  # or "/content/IMDB Dataset.csv"
OUTPUT_DIR = "/content/comparison_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MAX_WORDS = 50000
MAX_LEN = 400
EPOCHS = 6
BATCH_SIZE = 128
N_SPLITS = 3
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)

# =========================================================
# LOAD & STANDARDIZE DATA
# =========================================================

def load_dataset(path: str) -> tuple[np.ndarray, np.ndarray]:
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin1")
    except pd.errors.ParserError:
        df = pd.read_csv(
            path,
            engine="python",
            on_bad_lines="warn",
            encoding="latin1",
        )

    # Support both IMDB (review/sentiment) and Synthetic (text/label) schemas
    if {"review", "sentiment"}.issubset(df.columns):
        text_col, label_col = "review", "sentiment"
    elif {"text", "label"}.issubset(df.columns):
        text_col, label_col = "text", "label"
    else:
        raise ValueError(f"Unsupported columns found: {list(df.columns)}")

    df = df[[text_col, label_col]].dropna().copy()

    def clean_text(text: str) -> str:
        text = str(text).lower()
        text = re.sub(r"<.*?>", " ", text)
        text = re.sub(r"[^a-z\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    df["clean_text"] = df[text_col].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0]

    if df[label_col].dtype == object:
        mapping = {"positive": 1, "negative": 0, "pos": 1, "neg": 0}
        labels = df[label_col].astype(str).str.lower().str.strip().map(mapping)
    else:
        labels = pd.to_numeric(df[label_col], errors="coerce")

    valid_mask = labels.isin([0, 1])
    df = df[valid_mask].copy()
    y = labels[valid_mask].astype(int).to_numpy()
    texts = df["clean_text"].to_numpy()

    print(f"Loaded {len(texts)} samples | Class distribution: {np.bincount(y).tolist()}")
    return texts, y


texts, y = load_dataset(DATA_PATH)

# Class distribution plot
plt.figure(figsize=(6, 4))
sns.countplot(x=y)
plt.xticks([0, 1], ["Negative (0)", "Positive (1)"])
plt.title("Class Distribution")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "class_distribution.png"), dpi=150)
plt.close()

# =========================================================
# MODEL ARCHITECTURES
# =========================================================

def build_bilstm_cnn() -> Model:
    inputs = Input(shape=(MAX_LEN,))
    x = Embedding(MAX_WORDS, 256)(inputs)
    x = Conv1D(128, 5, activation="relu")(x)
    x = MaxPooling1D(2)(x)
    x = Bidirectional(LSTM(128, dropout=0.2))(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation="sigmoid")(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=Adam(learning_rate=3e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_cnn_bilstm_attention() -> Model:
    inputs = Input(shape=(MAX_LEN,))
    x = Embedding(MAX_WORDS, 128)(inputs)
    x = Conv1D(128, 5, activation="relu")(x)
    x = MaxPooling1D(2)(x)
    x = Bidirectional(LSTM(128, return_sequences=True, dropout=0.2))(x)
    attn = Attention()([x, x])
    x = GlobalAveragePooling1D()(attn)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation="sigmoid")(x)

    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(learning_rate=1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    return model


def build_bilstm_attention() -> Model:
    inputs = Input(shape=(MAX_LEN,))
    x = Embedding(MAX_WORDS, 128)(inputs)
    x = Bidirectional(LSTM(128, return_sequences=True, dropout=0.2))(x)
    attn = Attention()([x, x])
    x = GlobalAveragePooling1D()(attn)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation="sigmoid")(x)

    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(learning_rate=1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    return model


def build_gru_lstm() -> Model:
    inputs = Input(shape=(MAX_LEN,))
    x = Embedding(MAX_WORDS, 128)(inputs)
    x = Bidirectional(GRU(128, return_sequences=True, dropout=0.2))(x)
    x = Bidirectional(LSTM(128, dropout=0.3))(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.5)(x)
    outputs = Dense(1, activation="sigmoid")(x)

    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(learning_rate=1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    return model


def build_embedding_bilstm() -> Model:
    inputs = Input(shape=(MAX_LEN,))
    x = Embedding(MAX_WORDS, 256)(inputs)
    x = Bidirectional(LSTM(128, dropout=0.2))(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation="sigmoid")(x)

    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(learning_rate=1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    return model


MODELS = {
    "BiLSTM + CNN": build_bilstm_cnn,
    "CNN + BiLSTM + Attention": build_cnn_bilstm_attention,
    "BiLSTM + Attention": build_bilstm_attention,
    "GRU + LSTM": build_gru_lstm,
    "Keras Embedding + BiLSTM": build_embedding_bilstm,
}

# =========================================================
# LEAK-FREE K-FOLD TRAINING & EVALUATION
# =========================================================

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

summary_rows = []
cm_rows = []
pooled_cms = {}
roc_curves = {}
pr_curves = {}

for model_name, build_fn in MODELS.items():
    print(f"\n{'=' * 65}")
    print(f"MODEL: {model_name}")
    print(f"{'=' * 65}")

    acc_scores, prec_scores, rec_scores, f1_scores, auc_scores = [], [], [], [], []
    fold_cms = []
    all_y_true, all_y_prob = [], []

    total_train_time = 0.0
    total_inf_time = 0.0
    total_test_samples = 0

    for fold, (train_idx, test_idx) in enumerate(skf.split(texts, y), start=1):
        X_train_raw, X_test_raw = texts[train_idx], texts[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Fit tokenizer strictly on training fold to prevent data leakage
        tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
        tokenizer.fit_on_texts(X_train_raw)

        X_train = pad_sequences(tokenizer.texts_to_sequences(X_train_raw), maxlen=MAX_LEN)
        X_test = pad_sequences(tokenizer.texts_to_sequences(X_test_raw), maxlen=MAX_LEN)

        model = build_fn()

        callbacks = [
            EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, min_lr=1e-6, verbose=0),
        ]

        t0 = time.perf_counter()
        history = model.fit(
            X_train,
            y_train,
            validation_split=0.2,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
            verbose=1,
        )
        train_time = time.perf_counter() - t0
        total_train_time += train_time

        # Overfitting / underfitting check using single prediction pass
        train_prob = model.predict(X_train, batch_size=BATCH_SIZE, verbose=0).ravel()
        train_pred = (train_prob >= 0.5).astype(int)
        train_acc = accuracy_score(y_train, train_pred)

        t_inf0 = time.perf_counter()
        y_prob = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0).ravel()
        inf_time = time.perf_counter() - t_inf0

        total_inf_time += inf_time
        total_test_samples += len(y_test)

        y_pred = (y_prob >= 0.5).astype(int)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob)

        acc_scores.append(acc)
        prec_scores.append(prec)
        rec_scores.append(rec)
        f1_scores.append(f1)
        auc_scores.append(roc_auc)

        fold_cms.append(confusion_matrix(y_test, y_pred, labels=[0, 1]))
        all_y_true.append(y_test)
        all_y_prob.append(y_prob)

        fit_status = (
            "OVERFITTING" if (train_acc - acc) > 0.10
            else "UNDERFITTING" if (train_acc < 0.70 and acc < 0.70)
            else "WELL-FITTED"
        )
        print(
            f"Fold {fold} | Train Acc: {train_acc:.4f} | Test Acc: {acc:.4f} | "
            f"F1: {f1:.4f} | ROC-AUC: {roc_auc:.4f} | {fit_status} | Time: {train_time:.1f}s"
        )

        # Save per-fold learning curves
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(history.history["loss"], label="Train Loss")
        axes[0].plot(history.history["val_loss"], label="Val Loss")
        axes[0].set_title(f"{model_name} - Fold {fold} Loss")
        axes[0].legend()

        axes[1].plot(history.history["accuracy"], label="Train Acc")
        axes[1].plot(history.history["val_accuracy"], label="Val Acc")
        axes[1].set_title(f"{model_name} - Fold {fold} Accuracy")
        axes[1].legend()

        plt.tight_layout()
        safe_name = re.sub(r"[^a-zA-Z0-9]+", "_", model_name).lower()
        plt.savefig(os.path.join(OUTPUT_DIR, f"{safe_name}_fold{fold}_curves.png"), dpi=140)
        plt.close()

        del model
        tf.keras.backend.clear_session()
        gc.collect()

    # Pooled OOF metrics & curves
    y_true_all = np.concatenate(all_y_true)
    y_prob_all = np.concatenate(all_y_prob)
    y_pred_all = (y_prob_all >= 0.5).astype(int)

    print(f"\nPooled Classification Report - {model_name}")
    print(classification_report(y_true_all, y_pred_all, target_names=["Negative", "Positive"], zero_division=0))

    pooled_cm = np.sum(fold_cms, axis=0)
    pooled_cms[model_name] = pooled_cm
    tn, fp, fn, tp = pooled_cm.ravel()
    total_cm = tn + fp + fn + tp

    cm_rows.append({
        "Model": model_name,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Pooled_Acc": (tp + tn) / total_cm if total_cm else 0.0,
        "Pooled_Prec": tp / (tp + fp) if (tp + fp) else 0.0,
        "Pooled_Rec": tp / (tp + fn) if (tp + fn) else 0.0,
    })

    fpr, tpr, _ = roc_curve(y_true_all, y_prob_all)
    roc_curves[model_name] = (fpr, tpr, auc(fpr, tpr))

    prec_curve, rec_curve, _ = precision_recall_curve(y_true_all, y_prob_all)
    pr_curves[model_name] = (rec_curve, prec_curve, auc(rec_curve, prec_curve))

    inf_ms_per_sample = (total_inf_time / total_test_samples) * 1000.0 if total_test_samples else np.nan
    throughput = (total_test_samples / total_inf_time) if total_inf_time > 0 else np.nan

    summary_rows.append({
        "Model": model_name,
        "Accuracy": float(np.mean(acc_scores)),
        "Precision": float(np.mean(prec_scores)),
        "Recall": float(np.mean(rec_scores)),
        "F1 Score": float(np.mean(f1_scores)),
        "ROC-AUC": float(np.mean(auc_scores)),
        "Total Train Time (s)": round(total_train_time, 2),
        "Inference (ms/sample)": round(inf_ms_per_sample, 4),
        "Throughput (samples/s)": round(throughput, 2),
    })

# =========================================================
# FINAL TABLES & DYNAMIC RECOMMENDATION
# =========================================================

results_df = (
    pd.DataFrame(summary_rows)
    .sort_values(by="F1 Score", ascending=False)
    .reset_index(drop=True)
)
cm_df = pd.DataFrame(cm_rows)

print("\n" + "=" * 80)
print("FINAL MODEL COMPARISON (3-FOLD CV MEANS)")
print("=" * 80)
print(results_df.round(4).to_string(index=False))

print("\n" + "=" * 80)
print("POOLED CONFUSION MATRIX SUMMARY")
print("=" * 80)
print(cm_df.round(4).to_string(index=False))

best = results_df.iloc[0]
tier = (
    "Excellent" if best["F1 Score"] > 0.88
    else "Good" if best["F1 Score"] > 0.85
    else "Moderate (tune hyperparameters/embeddings)"
)
print("\n" + "=" * 80)
print(f"BEST MODEL (by F1): {best['Model']}")
print(f"Accuracy: {best['Accuracy']:.4f} | F1: {best['F1 Score']:.4f} | ROC-AUC: {best['ROC-AUC']:.4f}")
print(f"Throughput: {best['Throughput (samples/s)']:.1f} samples/s | Train Time: {best['Total Train Time (s)']}s")
print(f"Rating: {tier}")
print("=" * 80)

# Save CSVs
results_df.to_csv(os.path.join(OUTPUT_DIR, "model_comparison_results.csv"), index=False)
cm_df.to_csv(os.path.join(OUTPUT_DIR, "confusion_matrix_summary.csv"), index=False)

# =========================================================
# SUMMARY PLOTS (F1, ROC, PR, CONFUSION MATRICES)
# =========================================================

plt.figure(figsize=(11, 5))
sns.barplot(data=results_df, x="Model", y="F1 Score")
plt.xticks(rotation=15)
plt.ylim(0, 1.05)
plt.title("Model Comparison - Mean F1 Score")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "f1_comparison.png"), dpi=150)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for name, (fpr, tpr, roc_val) in roc_curves.items():
    axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_val:.3f})")
axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
axes[0].set_title("Pooled ROC Curves")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend(fontsize=8)

for name, (rec_c, prec_c, pr_val) in pr_curves.items():
    axes[1].plot(rec_c, prec_c, label=f"{name} (AUC={pr_val:.3f})")
axes[1].set_title("Pooled Precision-Recall Curves")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "roc_pr_curves.png"), dpi=150)
plt.close()

fig, axes = plt.subplots(2, 3, figsize=(17, 10))
axes = axes.ravel()
for i, (name, cm) in enumerate(pooled_cms.items()):
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=axes[i],
        xticklabels=["Neg", "Pos"],
        yticklabels=["Neg", "Pos"],
    )
    axes[i].set_title(f"{name} (Pooled CM)")
    axes[i].set_xlabel("Predicted")
    axes[i].set_ylabel("Actual")
for j in range(len(pooled_cms), len(axes)):
    axes[j].set_visible(False)

plt.suptitle("Pooled Confusion Matrices Across Models", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrices.png"), dpi=150)
plt.close()

print(f"\nAll outputs saved to: {OUTPUT_DIR}")
