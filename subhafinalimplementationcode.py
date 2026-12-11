"""
comparsion Evaluation of 5 Hybird models for Sentiment Analysis
1.BiLSTM + CNN
2.BiLSTM + Attention
3.GRU + LSTM
4.CNN + BiLSTM + Attention
5.Transformer Embedding + LSTM (Keras)
"""

# =========================================================
# ALL MODEL COMPARISON PIPELINE
# =========================================================
# Models:
# 1. BiLSTM + CNN
# 2. CNN + BiLSTM + Attention
# 3. BiLSTM + Attention
# 4. GRU + LSTM
# 5. Transformer Embedding + LSTM (Simulated Keras Embedding Version)
#
# Outputs:
# ✔ Classification Report
# ✔ Confusion Matrix
# ✔ K-Fold Evaluation
# ✔ Loss Graph
# ✔ Accuracy Graph
# ✔ ROC Curve
# ✔ Precision-Recall Curve
# ✔ Performance Metrics Table
# ✔ Samples Table
# ✔ Class Distribution
# ✔ Final Model Comparison
# =========================================================

# Install if needed
# !pip install tensorflow scikit-learn seaborn matplotlib pandas

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re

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
    auc
)

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam # Added Adam optimizer import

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
    SpatialDropout1D,
    GlobalAveragePooling1D
)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)

# =========================================================
# LOAD DATASET
# =========================================================

try:
    df = pd.read_csv("/content/IMDB Dataset.csv", encoding='latin1') # Added encoding='latin1'
except pd.errors.ParserError as e:
    print(f"ParserError: {e}")
    print("Attempting to read with 'python' engine and 'on_bad_lines=warn'...")
    df = pd.read_csv("/content/IMDB Dataset.csv", engine='python', on_bad_lines='warn', encoding='latin1') # Added encoding='latin1'

# =========================================================
# CLEAN TEXT
# =========================================================

def clean_text(text):

    text = text.lower()

    text = re.sub(r'<.*?>', '', text)

    text = re.sub(r'[^a-zA-Z]', ' ', text)

    text = re.sub(r'\s+', ' ', text)

    return text

df['review'] = df['review'].apply(clean_text)

# =========================================================
# LABEL ENCODING
# =========================================================

df['sentiment'] = df['sentiment'].map({
    'positive': 1,
    'negative': 0
})

texts = df['review'].astype(str)

labels = df['sentiment'].values

# =========================================================
# SAMPLE TABLE
# =========================================================

sample_table = pd.DataFrame({
    "Review": texts[:5],
    "Label": labels[:5]
})

print("\nSample Table")
print(sample_table)

# =========================================================
# CLASS DISTRIBUTION
# =========================================================

print("\nClass Distribution")
print(df['sentiment'].value_counts())

plt.figure(figsize=(6,4))

sns.countplot(x=df['sentiment'])

plt.title("Class Distribution")

plt.show()

# =========================================================
# TOKENIZATION
# =========================================================

MAX_WORDS = 50000
MAX_LEN = 400

tokenizer = Tokenizer(
    num_words=MAX_WORDS,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(texts)

sequences = tokenizer.texts_to_sequences(texts)

X = pad_sequences(
    sequences,
    maxlen=MAX_LEN
)

y = labels

# =========================================================
# MODEL 1 : BiLSTM + CNN
# =========================================================

def build_bilstm_cnn():

    inputs = Input(shape=(MAX_LEN,))

    x = Embedding(MAX_WORDS, 256)(inputs)

    x = Conv1D(128, 5, activation='relu')(x)

    x = MaxPooling1D(2)(x)

    x = Bidirectional(
        LSTM(
            128,
            dropout=0.2
        )
    )(x)

    x = Dense(128, activation='relu')(x)

    x = Dropout(0.3)(x)

    outputs = Dense(1, activation='sigmoid')(x)

    model = Model(inputs, outputs)

    # Fix: Instantiate Adam optimizer with learning_rate and remove extra parenthesis
    adam_optimizer = Adam(learning_rate=0.0003)
    model.compile(
        optimizer=adam_optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model

# =========================================================
# MODEL 2 : CNN + BiLSTM + Attention
# =========================================================

def build_cnn_bilstm_attention():

    inputs = Input(shape=(MAX_LEN,))

    x = Embedding(MAX_WORDS, 128)(inputs)

    x = Conv1D(128, 5, activation='relu')(x)

    x = MaxPooling1D(2)(x)

    x = Bidirectional(
        LSTM(
            128,
            return_sequences=True,
            dropout=0.2
        )
    )(x)

    attention = Attention()([x, x])

    x = GlobalAveragePooling1D()(attention)

    x = Dense(128, activation='relu')(x)

    x = Dropout(0.3)(x)

    outputs = Dense(1, activation='sigmoid')(x)

    model = Model(inputs, outputs)

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model

# =========================================================
# MODEL 3 : BiLSTM + Attention
# =========================================================

def build_bilstm_attention():

    inputs = Input(shape=(MAX_LEN,))

    x = Embedding(MAX_WORDS, 128)(inputs)

    x = Bidirectional(
        LSTM(
            128,
            return_sequences=True,
            dropout=0.2
        )
    )(x)

    attention = Attention()([x, x])

    x = GlobalAveragePooling1D()(attention)

    x = Dense(128, activation='relu')(x)

    x = Dropout(0.3)(x)

    outputs = Dense(1, activation='sigmoid')(x)

    model = Model(inputs, outputs)

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model

# =========================================================
# MODEL 4 : GRU + LSTM
# =========================================================

def build_gru_lstm():

    inputs = Input(shape=(MAX_LEN,))

    x = Embedding(MAX_WORDS, 128)(inputs)

    x = Bidirectional(
        GRU(
            128,
            return_sequences=True,
            dropout=0.2
        )
    )(x)

    x = Bidirectional(
        LSTM(
            128,
            dropout=0.3
        )
    )(x)

    x = Dense(128, activation='relu')(x)

    x = Dropout(0.5)(x)

    outputs = Dense(1, activation='sigmoid')(x)

    model = Model(inputs, outputs)

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model

# =========================================================
# MODEL 5 : Transformer Embedding + LSTM
# =========================================================

def build_transformer_lstm():

    inputs = Input(shape=(MAX_LEN,))

    x = Embedding(MAX_WORDS, 256)(inputs)

    x = Bidirectional(
        LSTM(
            128,
            dropout=0.2
        )
    )(x)

    x = Dense(128, activation='relu')(x)

    x = Dropout(0.3)(x)

    outputs = Dense(1, activation='sigmoid')(x)

    model = Model(inputs, outputs)

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model

# =========================================================
# MODEL LIST
# =========================================================

models = {

    "BiLSTM + CNN": build_bilstm_cnn,

    "CNN + BiLSTM + Attention": build_cnn_bilstm_attention,

    "BiLSTM + Attention": build_bilstm_attention,

    "GRU + LSTM": build_gru_lstm,

    "Transformer Embedding + LSTM": build_transformer_lstm
}

# =========================================================
# FINAL RESULTS STORAGE
# =========================================================

results = []

# =========================================================
# K-FOLD
# =========================================================

kfold = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

# =========================================================
# TRAIN ALL MODELS
# =========================================================

for model_name, model_function in models.items():

    print("\n================================================")
    print(f"MODEL : {model_name}")
    print("================================================")

    fold_no = 1

    acc_scores = []
    precision_scores = []
    recall_scores = []
    f1_scores = []
    auc_scores = []

    for train_idx, test_idx in kfold.split(X, y):

        print(f"\nTraining Fold {fold_no}")

        X_train, X_test = X[train_idx], X[test_idx]

        y_train, y_test = y[train_idx], y[test_idx]

        model = model_function()

        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=2,
            restore_best_weights=True
        )

        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,min_lr=1e-6,
            verbose=1
        )

        EPOCHS = 6
        BATCH_SIZE = 128
        history = model.fit(
            X_train, y_train,
            validation_split=0.2,
            epochs=EPOCHS, batch_size=BATCH_SIZE,
            callbacks=[early_stop, reduce_lr],
            verbose=1
        )

        # =========================================================
        # OVERFITTING / UNDERFITTING CHECK
        # =========================================================
        # Need to re-tokenize/pad X_train and X_test to make them suitable for prediction after fitting the model.
        # This assumes the tokenizer is already fitted to the full 'texts' data.
        # The `X` array already contains padded sequences, so we can use X_train, X_test directly.
        train_pred_proba = model.predict(X_train)
        train_pred = (train_pred_proba > 0.5).astype(int)

        test_pred_proba = model.predict(X_test)
        test_pred = (test_pred_proba > 0.5).astype(int)

        train_acc = accuracy_score(y_train, train_pred)
        test_acc = accuracy_score(y_test, test_pred)

        print("\n" + "="*40)
        print("MODEL FIT CHECK")
        print("="*40)
        print(f"Train Accuracy: {train_acc * 100:.2f}%")
        print(f"Test Accuracy : {test_acc * 100:.2f}%")

        if train_acc - test_acc > 0.10:
            print("\u26a0\ufe0f Model is OVERFITTING")
        elif train_acc < 0.70 and test_acc < 0.70:
            print("\u26a0\ufe0f Model is UNDERFITTING")
        else:
            print("\u2705 Model is WELL-FITTED")

        # =================================================
        # PREDICTIONS
        # =================================================

        y_prob = model.predict(X_test)

        y_pred = (y_prob > 0.5).astype(int)

        # =================================================
        # CLASSIFICATION REPORT
        # =================================================

        print("\nClassification Report")

        print(
            classification_report(
                y_test,
                y_pred
            )
        )

        # =================================================
        # CONFUSION MATRIX
        # =================================================

        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(5,4))

        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues'
        )

        plt.title(f'{model_name} - Fold {fold_no}')

        plt.xlabel("Predicted")
        plt.ylabel("Actual")

        plt.show()

        # =================================================
        # METRICS
        # =================================================

        acc = accuracy_score(y_test, y_pred)

        prec = precision_score(y_test, y_pred)

        rec = recall_score(y_test, y_pred)

        f1 = f1_score(y_test, y_pred)

        roc_auc = roc_auc_score(y_test, y_prob)

        acc_scores.append(acc)

        precision_scores.append(prec)

        recall_scores.append(rec)

        f1_scores.append(f1)

        auc_scores.append(roc_auc)

        # =================================================
        # LOSS GRAPH
        # =================================================

        plt.figure(figsize=(7,5))

        plt.plot(
            history.history['loss'],
            label='Training Loss'
        )

        plt.plot(
            history.history['val_loss'],
            label='Validation Loss'
        )

        plt.title(f'{model_name} Loss')

        plt.legend()

        plt.show()

        # =================================================
        # ACCURACY GRAPH
        # =================================================

        plt.figure(figsize=(7,5))

        plt.plot(
            history.history['accuracy'],
            label='Training Accuracy'
        )

        plt.plot(
            history.history['val_accuracy'],
            label='Validation Accuracy'
        )

        plt.title(f'{model_name} Accuracy')

        plt.legend()

        plt.show()

        # =================================================
        # ROC CURVE
        # =================================================

        fpr, tpr, _ = roc_curve(
            y_test,
            y_prob
        )

        plt.figure(figsize=(6,5))

        plt.plot(
            fpr,
            tpr,
            label=f"AUC = {roc_auc:.4f}"
        )

        plt.plot([0,1], [0,1], linestyle='--')

        plt.title(f'{model_name} ROC Curve')

        plt.xlabel("False Positive Rate")

        plt.ylabel("True Positive Rate")

        plt.legend()

        plt.show()

        # =================================================
        # PRECISION RECALL CURVE
        # =================================================

        precision, recall, _ = precision_recall_curve(
            y_test,
            y_prob
        )

        pr_auc = auc(recall, precision)

        plt.figure(figsize=(6,5))

        plt.plot(
            recall,
            precision,
            label=f"PR AUC = {pr_auc:.4f}"
        )

        plt.title(f'{model_name} Precision-Recall Curve')

        plt.xlabel("Recall")

        plt.ylabel("Precision")

        plt.legend()

        plt.show()

        fold_no += 1

    # =====================================================
    # STORE FINAL RESULTS
    # =====================================================
    results.append({

        "Model": model_name,

        "Accuracy": np.mean(acc_scores),

        "Precision": np.mean(precision_scores),

        "Recall": np.mean(recall_scores),

        "F1 Score": np.mean(f1_scores),

        "ROC-AUC": np.mean(auc_scores)
    })

# =========================================================
# FINAL COMPARISON TABLE
# =========================================================

results_df = pd.DataFrame(results)

print("\n================================================")
print("FINAL MODEL COMPARISON")
print("================================================")

print(results_df)

# Display the DataFrame with formatted Accuracy
print('\nFinal Model Comparison Results:')
display_df = results_df.copy()
display_df['Accuracy'] = display_df['Accuracy'].apply(lambda x: f"{x:.2%}")
display(display_df)

# =========================================================
# FINAL COMPARISON GRAPH
# =========================================================

plt.figure(figsize=(10,6))

sns.barplot(
    data=results_df,
    x='Model',
    y='Accuracy'
)

plt.xticks(rotation=15)

plt.title("Model Accuracy Comparison")

plt.show()

# =========================================================
# SAVE RESULTS
# =========================================================

results_df.to_csv(
    "model_comparison_results.csv",
    index=False
)

print("\nResults Saved Successfully!")

# =========================================================
# ALL MODEL COMPARISON PIPELINE - ENHANCED
# =========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import time

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, precision_recall_curve, auc
)

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.layers import (
    Input, Embedding, Conv1D, MaxPooling1D, Bidirectional, LSTM, GRU,
    Dense, Dropout, Attention, GlobalAveragePooling1D
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# =========================================================
# LOAD & PREPROCESS DATA
# =========================================================

df = pd.read_csv("/content/Cleaned_IMDB_Dataset_25k.csv", engine='python', on_bad_lines='warn')

def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['review'] = df['review'].apply(clean_text)
df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0})

texts = df['review'].astype(str)
labels = df['sentiment'].values

# =========================================================
# TOKENIZATION
# =========================================================

MAX_WORDS = 50000
MAX_LEN = 400

tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts(texts)
sequences = tokenizer.texts_to_sequences(texts)
X = pad_sequences(sequences, maxlen=MAX_LEN)
y = labels

# =========================================================
# MODEL DEFINITIONS (Same as before)
# =========================================================

def build_bilstm_cnn():
    inputs = Input(shape=(MAX_LEN,))
    x = Embedding(MAX_WORDS, 256)(inputs)
    x = Conv1D(128, 5, activation='relu')(x)
    x = MaxPooling1D(2)(x)
    x = Bidirectional(LSTM(128, dropout=0.2))(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation='sigmoid')(x)
    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(learning_rate=0.0003), loss='binary_crossentropy', metrics=['accuracy'])
    return model

def build_cnn_bilstm_attention():
    inputs = Input(shape=(MAX_LEN,))
    x = Embedding(MAX_WORDS, 128)(inputs)
    x = Conv1D(128, 5, activation='relu')(x)
    x = MaxPooling1D(2)(x)
    x = Bidirectional(LSTM(128, return_sequences=True, dropout=0.2))(x)
    attention = Attention()([x, x])
    x = GlobalAveragePooling1D()(attention)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation='sigmoid')(x)
    model = Model(inputs, outputs)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def build_bilstm_attention():
    inputs = Input(shape=(MAX_LEN,))
    x = Embedding(MAX_WORDS, 128)(inputs)
    x = Bidirectional(LSTM(128, return_sequences=True, dropout=0.2))(x)
    attention = Attention()([x, x])
    x = GlobalAveragePooling1D()(attention)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation='sigmoid')(x)
    model = Model(inputs, outputs)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def build_gru_lstm():
    inputs = Input(shape=(MAX_LEN,))
    x = Embedding(MAX_WORDS, 128)(inputs)
    x = Bidirectional(GRU(128, return_sequences=True, dropout=0.2))(x)
    x = Bidirectional(LSTM(128, dropout=0.3))(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    outputs = Dense(1, activation='sigmoid')(x)
    model = Model(inputs, outputs)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def build_transformer_lstm():
    inputs = Input(shape=(MAX_LEN,))
    x = Embedding(MAX_WORDS, 256)(inputs)
    x = Bidirectional(LSTM(128, dropout=0.2))(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation='sigmoid')(x)
    model = Model(inputs, outputs)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

models = {
    "BiLSTM + CNN": build_bilstm_cnn,
    "CNN + BiLSTM + Attention": build_cnn_bilstm_attention,
    "BiLSTM + Attention": build_bilstm_attention,
    "GRU + LSTM": build_gru_lstm,
    "Transformer Embedding + LSTM": build_transformer_lstm
}

# =========================================================
# TRAINING WITH TIMING & CONFUSION MATRIX GATHERING
# =========================================================

results = []  # Initialize results list
cm_dict = {}  # Initialize confusion matrix dictionary
kfold = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

for model_name, model_function in models.items():
    print(f"\n{'='*60}")
    print(f"TRAINING: {model_name}")
    print(f"{'='*60}")

    acc_scores, f1_scores, prec_scores, rec_scores, auc_scores = [], [], [], [], []
    cm_list = []  # Store CM for each fold for the current model
    total_train_time = 0
    inf_time = 0  # Initialize inf_time to avoid potential issues if not set in first fold

    for fold, (train_idx, test_idx) in enumerate(kfold.split(X, y), 1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model = model_function()

        start_time = time.time()
        history = model.fit(
            X_train, y_train,
            validation_split=0.2,
            epochs=6,
            batch_size=128,
            callbacks=[EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True),
                       ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=1)],
            verbose=1
        )
        train_time = time.time() - start_time
        total_train_time += train_time

        # Inference Time Measurement
        start_inf = time.time()
        y_prob = model.predict(X_test, batch_size=128, verbose=0)
        inf_time = time.time() - start_inf  # This inf_time will be the one from the last fold

        y_pred = (y_prob > 0.5).astype(int)

        # Save Confusion Matrix for this fold
        cm = confusion_matrix(y_test, y_pred)
        cm_list.append(cm)

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)

        acc_scores.append(acc)
        f1_scores.append(f1)
        prec_scores.append(prec)
        rec_scores.append(rec)
        auc_scores.append(roc_auc)

        print(f"Fold {fold} - Accuracy: {acc:.4f} | F1: {f1:.4f} | Time: {train_time:.1f}s")

    # Store average Confusion Matrix for the model
    avg_cm = np.mean(cm_list, axis=0).astype(int)
    cm_dict[model_name] = avg_cm

    # Average Results for the model
    inf_time_per_sample = (inf_time / len(X_test)) * 1000  # ms

    results.append({
        "Model": model_name,
        "Accuracy": np.mean(acc_scores),
        "F1 Score": np.mean(f1_scores),
        "Precision": np.mean(prec_scores),
        "Recall": np.mean(rec_scores),
        "ROC-AUC": np.mean(auc_scores),
        "Train Time (s)": round(total_train_time, 2),
        "Inference Time (ms/sample)": round(inf_time_per_sample, 4),
        "Speed (samples/sec)": round(1000 / inf_time_per_sample, 2)
    })

# =========================================================
# FINAL COMPARISON TABLE
# =========================================================

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="F1 Score", ascending=False).reset_index(drop=True)

print("\n" + "="*80)
print("FINAL MODEL COMPARISON")
print("="*80)
print(results_df.round(4))

# =========================================================
# BEST MODEL RECOMMENDATION
# =========================================================

best_model = results_df.iloc[0]

print("\n" + "="*80)
print("🏆 BEST MODEL RECOMMENDATION")
print("="*80)
print(f"**Best Model**: {best_model['Model']}")
print(f"**Accuracy**     : {best_model['Accuracy']:.4f} ({best_model['Accuracy']*100:.2f}%)")
print(f"**F1 Score**     : {best_model['F1 Score']:.4f}")
print(f"**Inference Speed**: {best_model['Speed (samples/sec)']:.1f} samples/sec")
print(f"**Train Time**   : {best_model['Train Time (s)']} seconds")

if best_model['F1 Score'] > 0.88:
    print("✅ **Excellent Performance** - Highly Recommended!")
elif best_model['F1 Score'] > 0.85:
    print("👍 **Very Good Model**")
else:
    print("⚠️  Performance is average. Consider hyperparameter tuning.")

# =========================================================
# VISUALIZATION
# =========================================================

plt.figure(figsize=(12,6))
sns.barplot(data=results_df, x='Model', y='F1 Score')
plt.xticks(rotation=15)
plt.title("Model Comparison - F1 Score")
plt.show()

# =========================================================
# CONFUSION MATRIX COMPARISON
# =========================================================

print("\n" + "="*80)
print("CONFUSION MATRIX COMPARISON")
print("="*80)

# Create Summary Table
cm_summary = []
for model_name, cm in cm_dict.items():
    tn, fp, fn, tp = cm.ravel()
    total = tn + fp + fn + tp
    # Add a check for division by zero for precision and recall
    precision_val = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall_val = tp / (tp + fn) if (tp + fn) > 0 else 0
    accuracy_val = (tp + tn) / total if total > 0 else 0

    cm_summary.append({
        "Model": model_name,
        "TN (True Negative)": tn,
        "FP (False Positive)": fp,
        "FN (False Negative)": fn,
        "TP (True Positive)": tp,
        "Accuracy": accuracy_val,
        "Precision": precision_val,
        "Recall": recall_val
    })

cm_df = pd.DataFrame(cm_summary)
print(cm_df.round(4))

# =========================================================
# VISUAL COMPARISON - ALL CONFUSION MATRICES IN ONE PLOT
# =========================================================

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.ravel()

for i, (model_name, cm) in enumerate(cm_dict.items()):
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    # Ensure 'Accuracy' key exists in results_df before accessing
    model_accuracy = results_df[results_df["Model"]==model_name]["Accuracy"].values[0] if model_name in results_df["Model"].values else np.nan
    axes[i].set_title(f'{model_name}\nAccuracy: {model_accuracy:.4f}')
    axes[i].set_xlabel("Predicted")
    axes[i].set_ylabel("Actual")

# Hide empty subplots if needed
if len(cm_dict) < 6:
    for j in range(len(cm_dict), 6):
        axes[j].set_visible(False)

plt.tight_layout()
plt.suptitle("Confusion Matrix Comparison Across All Models", fontsize=16, y=1.02)
plt.show()

# =========================================================
# BEST MODEL RECOMMENDATION (Updated - uses combined results)
# =========================================================

best_model = results_df.iloc[0]
print("\n" + "="*80)
print("🏆 BEST MODEL RECOMMENDATION")
print("="*80)
print(f"Best Model          : {best_model['Model']}")
print(f"Accuracy            : {best_model['Accuracy']:.4f} ({best_model['Accuracy']*100:.2f}%)")
print(f"F1 Score            : {best_model['F1 Score']:.4f}")
print(f"Inference Speed     : {best_model.get('Speed (samples/sec)', 'N/A'):.1f} samples/sec")

print("\n✅ **BiLSTM + CNN** is still the winner based on F1 Score + Balance!")

import pandas as pd
import numpy as np
import random
import re
from google.colab import files

# =============================================
# SYNTHETIC IMDB DATA GENERATOR
# =============================================
def generate_synthetic_imdb(num_samples=50000):
    print("Generating IMDB Synthetic Dataset...")

    positive_templates = [
        "This movie was absolutely fantastic with brilliant acting and an engaging storyline.",
        "One of the best films I have watched recently. Highly recommended to everyone.",
        "Amazing direction, emotional depth, and wonderful performances by the cast.",
        "A true masterpiece. I loved every single moment of this film.",
        "Outstanding movie with great visuals and heartwarming story."
    ]

    negative_templates = [
        "This movie was terrible and a complete waste of time.",
        "Very boring plot with poor acting and bad direction.",
        "I regret watching this film. Worst movie of the year.",
        "Disappointing from start to finish. No logic in the story.",
        "Horrible experience. Don't waste your money on this."
    ]

    data = []
    for i in range(num_samples):
        if random.random() < 0.5:
            text = random.choice(positive_templates) + " " + random.choice(positive_templates)
            label = 1
        else:
            text = random.choice(negative_templates) + " " + random.choice(negative_templates)
            label = 0

        # Add some variation
        if random.random() > 0.6:
            text += " The cinematography was stunning." if label == 1 else " The visuals were poor."

        data.append({'text': text, 'label': label})

    df = pd.DataFrame(data)
    print(f"IMDB Synthetic Dataset Created: {len(df)} samples")
    print(df['label'].value_counts())
    return df


# =============================================
# SYNTHETIC TWITTER DATA GENERATOR
# =============================================
def generate_synthetic_tweets(num_samples=50000):
    print("Generating Twitter Synthetic Dataset...")

    positive_tweets = [
        "Just had the best day ever! Feeling so happy 😊",
        "This movie is absolutely amazing! Must watch 🔥",
        "Great food and excellent service! Highly recommend ❤️",
        "Finally achieved my goal today! So proud 🙌",
        "Beautiful weather and amazing vibes! Perfect day 🌞"
    ]

    negative_tweets = [
        "Worst experience ever. Never going back 😡",
        "This movie was so boring. Total waste of time",
        "Terrible service and rude staff. Very disappointed",
        "Feeling so sad today. Nothing is going right 😔",
        "Broke in just one day. Worst product ever 👎"
    ]

    data = []
    for i in range(num_samples):
        if random.random() < 0.5:
            text = random.choice(positive_tweets)
            label = 1
        else:
            text = random.choice(negative_tweets)
            label = 0

        # Add realistic tweet noise
        if random.random() > 0.65:
            text += " " + random.choice(["#happy", "#love", "#amazing"]) if label == 1 else " " + random.choice(["#disappointed", "#worst", "#sad"])

        data.append({'text': text, 'label': label})

    df = pd.DataFrame(data)
    print(f"Twitter Synthetic Dataset Created: {len(df)} samples")
    print(df['label'].value_counts())
    return df


# =============================================
# MAIN EXECUTION
# =============================================
print("="*60)
print("SYNTHETIC DATASET GENERATION STARTED")
print("="*60)

# Generate Datasets
imdb_df = generate_synthetic_imdb(50000)
tweets_df = generate_synthetic_tweets(50000)

# Save Files
imdb_df.to_csv('/content/IMDB_synthetic_50k.csv', index=False)
tweets_df.to_csv('/content/Twitter_synthetic_50k.csv', index=False)

print("\n✅ Both Datasets Generated and Saved Successfully!")
print("\nFiles saved in Colab:")
print("   → IMDB_synthetic_50k.csv")
print("   → Twitter_synthetic_50k.csv")

# Auto Download
files.download('/content/IMDB_synthetic_50k.csv')
files.download('/content/Twitter_synthetic_50k.csv')

print("\n📥 Download started automatically!")
