"""Leakage-safe 10-fold LSTM experiments with SMOTE and class weights."""

import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

RANDOM_STATE = 42
N_SPLITS = 10
EPOCHS = 10
BATCH_SIZE = 256
OUTPUT_DIR = os.path.join("outputs", "lstm_10fold")


def load_and_clean(path, sample=None, task="binary"):
    df = pd.read_csv(path)
    df = df.drop(columns=["Timestamp"], errors="ignore").drop_duplicates()

    if sample is not None:
        df = df.sample(n=min(sample, len(df)), random_state=RANDOM_STATE)

    y_col = "Label" if task == "binary" else "Cat"
    y = df[y_col].copy()
    if task == "binary":
        y = y.eq("Anomaly").astype(int)

    X = df.drop(columns=["Label", "Cat", "Sub_Cat"], errors="ignore").copy()
    identifier_columns = [
        "Flow_ID", "Src_IP", "Dst_IP", "Src_Port", "Dst_Port"
    ]
    X = X.drop(columns=[c for c in identifier_columns if c in X.columns])

    for column in X.select_dtypes(exclude=[np.number]).columns:
        X[column] = LabelEncoder().fit_transform(X[column].astype(str))

    X = X.replace([np.inf, -np.inf], 0).fillna(0)
    X.columns = X.columns.astype(str)
    if task == "category":
        y_encoder = LabelEncoder()
        y = y_encoder.fit_transform(y)
        class_names = y_encoder.classes_.tolist()
    else:
        class_names = ["Normal", "Anomaly"]
    return X, np.asarray(y, dtype=np.int64), class_names


def build_lstm(n_features, n_classes, class_weights=None):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(RANDOM_STATE)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(1, n_features)),
        tf.keras.layers.LSTM(32),
    ])
    if n_classes == 2:
        model.add(tf.keras.layers.Dense(1, activation="sigmoid"))
        loss = "binary_crossentropy"
    else:
        model.add(tf.keras.layers.Dense(n_classes, activation="softmax"))
        loss = "sparse_categorical_crossentropy"

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=loss,
        metrics=["accuracy"],
    )
    return model


def make_class_weights(y):
    classes, counts = np.unique(y, return_counts=True)
    weights = len(y) / (len(classes) * counts)
    return {int(class_id): float(weight) for class_id, weight in zip(classes, weights)}


def evaluate_fold(y_true, y_pred, class_names, fold, setting, task):
    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    result = {
        "Task": task,
        "Setting": setting,
        "Fold": fold,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "Macro_F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }
    for class_name in class_names:
        result[f"{class_name}_recall"] = report[class_name]["recall"]
        result[f"{class_name}_f1"] = report[class_name]["f1-score"]
    return result, confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))


def run_experiment(X, y, class_names, task, settings):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    per_fold = []
    all_confusions = {}

    for setting in settings:
        confusion_sum = np.zeros((len(class_names), len(class_names)), dtype=np.int64)
        print(f"\n[{task}] Setting: {setting}")

        for fold, (train_index, test_index) in enumerate(
            skf.split(X, y), start=1
        ):
            X_train = X.iloc[train_index]
            X_test = X.iloc[test_index]
            y_train = y[train_index]
            y_test = y[test_index]

            selector = VarianceThreshold(threshold=0.5)
            X_train = selector.fit_transform(X_train)
            X_test = selector.transform(X_test)

            scaler = MinMaxScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

            class_weights = None
            if setting == "SMOTE":
                smote = SMOTE(random_state=RANDOM_STATE)
                X_train, y_train = smote.fit_resample(X_train, y_train)
            elif setting == "class_weights":
                class_weights = make_class_weights(y_train)

            X_train_lstm = X_train.reshape((-1, 1, X_train.shape[1]))
            X_test_lstm = X_test.reshape((-1, 1, X_test.shape[1]))

            start = time.time()
            model = build_lstm(X_train.shape[1], len(class_names), class_weights)
            model.fit(
                X_train_lstm,
                y_train,
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                class_weight=class_weights,
                verbose=0,
            )
            train_seconds = time.time() - start

            probabilities = model.predict(X_test_lstm, verbose=0)
            if len(class_names) == 2:
                y_pred = (probabilities.reshape(-1) >= 0.5).astype(np.int64)
            else:
                y_pred = np.argmax(probabilities, axis=1)

            result, matrix = evaluate_fold(
                y_test, y_pred, class_names, fold, setting, task
            )
            result["Train_seconds"] = round(train_seconds, 3)
            per_fold.append(result)
            confusion_sum += matrix

            print(
                f"  Fold {fold:2d}: accuracy={result['Accuracy']:.4f} "
                f"macro-F1={result['Macro_F1']:.4f}"
            )

        all_confusions[f"{task}_{setting}"] = confusion_sum

    return pd.DataFrame(per_fold), all_confusions


def save_outputs(per_fold, confusions):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    per_fold.to_csv(os.path.join(OUTPUT_DIR, "per_fold_metrics.csv"), index=False)

    summary = (
        per_fold.drop(columns=["Fold"])
        .groupby(["Task", "Setting"], as_index=False)
        .agg(["mean", "std"])
    )
    summary.columns = ["_".join(filter(None, col)).strip("_") for col in summary.columns]
    summary.to_csv(os.path.join(OUTPUT_DIR, "summary_mean_std.csv"), index=False)

    rows = []
    for name, matrix in confusions.items():
        task, setting = name.split("_", 1)
        class_names = (
            ["Normal", "Anomaly"]
            if task == "binary"
            else ["DoS", "MITM ARP Spoofing", "Mirai", "Normal", "Scan"]
        )
        for i, actual in enumerate(class_names):
            for j, predicted in enumerate(class_names):
                rows.append({
                    "Task": task,
                    "Setting": setting,
                    "Actual": actual,
                    "Predicted": predicted,
                    "Count": int(matrix[i, j]),
                })
    pd.DataFrame(rows).to_csv(
        os.path.join(OUTPUT_DIR, "confusion_matrices.csv"), index=False
    )

    for name, matrix in confusions.items():
        class_names = (
            ["Normal", "Anomaly"]
            if name.startswith("binary")
            else ["DoS", "MITM ARP Spoofing", "Mirai", "Normal", "Scan"]
        )
        fig, axis = plt.subplots(figsize=(6, 5))
        axis.imshow(matrix, cmap="Blues")
        axis.set_xticks(range(len(class_names)))
        axis.set_yticks(range(len(class_names)))
        axis.set_xticklabels(class_names, rotation=45, ha="right")
        axis.set_yticklabels(class_names)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_title(name)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                axis.text(
                    j, i, str(matrix[i, j]),
                    ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black",
                )
        fig.tight_layout()
        fig.savefig(
            os.path.join(OUTPUT_DIR, f"{name}_confusion_matrix.png"),
            dpi=150,
        )
        plt.close(fig)

    metadata = {
        "n_splits": N_SPLITS,
        "random_state": RANDOM_STATE,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "identifier_columns_removed": [
            "Flow_ID", "Src_IP", "Dst_IP", "Src_Port", "Dst_Port"
        ],
        "leakage_control": "variance threshold, scaling, and SMOTE fitted inside each training fold",
    }
    with open(os.path.join(OUTPUT_DIR, "experiment_metadata.json"), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=os.path.join("data", "IoT_Network_Intrusion_Dataset.csv"))
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument(
        "--task",
        choices=["binary", "category", "both"],
        default="both",
    )
    args = parser.parse_args()

    if not os.path.exists(args.data):
        raise SystemExit(f"Dataset not found: {args.data}")

    settings = ["none", "SMOTE", "class_weights"]
    all_per_fold = []
    all_confusions = {}

    tasks = (
        ["binary", "category"] if args.task == "both"
        else [args.task]
    )
    for task in tasks:
        X, y, class_names = load_and_clean(args.data, args.sample, task)
        print(
            f"\nLoaded {task} task: {X.shape[0]} rows, "
            f"{X.shape[1]} features, classes={class_names}"
        )
        per_fold, confusions = run_experiment(X, y, class_names, task, settings)
        all_per_fold.append(per_fold)
        all_confusions.update(confusions)

    combined = pd.concat(all_per_fold, ignore_index=True)
    save_outputs(combined, all_confusions)

    print(f"\nAll 10-fold LSTM outputs saved in '{OUTPUT_DIR}'.")
    print(combined.groupby(["Task", "Setting"], as_index=False)[
        ["Accuracy", "Balanced_accuracy", "Macro_F1", "Macro_recall"]
    ].mean().to_string(index=False))


if __name__ == "__main__":
    main()
