"""Chronological, per-second sequence benchmark for IoT intrusion detection."""

import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import (accuracy_score, auc, cohen_kappa_score,
                             confusion_matrix, mean_absolute_error,
                             precision_recall_fscore_support, roc_curve)
from sklearn.preprocessing import MinMaxScaler

import main as baseline


SEQUENCE_LENGTH = 10
MAX_GAP_SECONDS = 60
TEST_SIZE = 0.20
OUTPUT_DIR = "outputs_lstm"


def load_time_buckets(path, sample=None):
    print("\n[1] Loading and ordering flows by timestamp ...")
    df = pd.read_csv(path)
    timestamps = pd.to_datetime(df["Timestamp"], dayfirst=True, errors="coerce")
    if timestamps.isna().any():
        raise ValueError(
            f"Could not parse {int(timestamps.isna().sum())} dataset timestamps."
        )

    df = df.assign(_Timestamp=timestamps)
    dedup_columns = [
        column for column in df.columns
        if column not in {"Timestamp", "_Timestamp"}
    ]
    df = df.drop_duplicates(subset=dedup_columns)
    df = df.sort_values("_Timestamp", kind="stable")
    if sample is not None:
        if sample < 1:
            raise ValueError("--sample must be a positive integer.")
        df = df.iloc[:sample].copy()
        print(f"    Using the first {len(df)} chronologically ordered flows")

    ignored_features = {
        "Timestamp", "_Timestamp", "Label", "Cat", "Sub_Cat",
        "Flow_ID", "Src_IP", "Dst_IP", "Src_Port", "Dst_Port", "Protocol",
    }
    numeric_columns = [
        column for column in df.columns
        if column not in ignored_features
        and pd.api.types.is_numeric_dtype(df[column])
    ]
    if not numeric_columns:
        raise ValueError("No numeric flow-statistic features were found.")

    numeric_features = (
        df[numeric_columns]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], 0)
        .fillna(0)
    )
    protocol_features = pd.get_dummies(
        df["Protocol"].astype(str), prefix="Protocol", dtype=float
    )
    grouped_by_time = df.groupby("_Timestamp", sort=True)
    numeric_by_second = numeric_features.groupby(df["_Timestamp"], sort=True).mean()
    protocol_by_second = protocol_features.groupby(df["_Timestamp"], sort=True).mean()
    X_seconds = pd.concat([numeric_by_second, protocol_by_second], axis=1)
    X_seconds.insert(0, "Flow_Count", grouped_by_time.size().astype(float))

    # A timestamp is anomalous if any flow recorded during that second is anomalous.
    y_seconds = (
        df["Label"].eq("Anomaly")
        .groupby(df["_Timestamp"], sort=True)
        .any()
        .astype(int)
    )
    X_seconds = X_seconds.replace([np.inf, -np.inf], 0).fillna(0)
    print(f"    Clean flows: {len(df)}   Timestamp-seconds: {len(X_seconds)}")
    print(f"    Features before selection: {X_seconds.shape[1]}")
    print(
        "    Seconds labelled Anomaly: "
        f"{int(y_seconds.sum())}/{len(y_seconds)}"
    )
    return X_seconds, y_seconds, X_seconds.index


def build_sequences(X_seconds, y_seconds, timestamps, sequence_length):
    row_count = len(X_seconds)
    split_index = int(row_count * (1 - TEST_SIZE))
    if row_count <= sequence_length or split_index <= sequence_length:
        raise ValueError(
            f"Need more than {sequence_length} timestamp-seconds to build "
            "chronological train and test sequences."
        )

    selector = VarianceThreshold(threshold=baseline.VARIANCE_THRESHOLD)
    selector.fit(X_seconds.iloc[:split_index])
    selected = selector.get_support()
    feature_names = X_seconds.columns[selected].to_numpy(dtype=str)
    if not len(feature_names):
        raise ValueError("Feature selection removed every time-bucket feature.")

    X_selected = X_seconds.loc[:, selected].to_numpy(dtype=np.float64)
    scaler = MinMaxScaler()
    scaler.fit(X_selected[:split_index])
    X_scaled = scaler.transform(X_selected).astype(np.float32)
    y_values = y_seconds.to_numpy(dtype=np.int8)

    gap_seconds = (
        pd.Series(pd.DatetimeIndex(timestamps))
        .diff()
        .dt.total_seconds()
        .to_numpy()[1:]
    )
    segment_starts = np.r_[0, np.flatnonzero(gap_seconds > MAX_GAP_SECONDS) + 1]
    segment_ends = np.r_[segment_starts[1:], row_count]

    all_windows = []
    all_target_indices = []
    for start, end in zip(segment_starts, segment_ends):
        if end - start < sequence_length:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(
            X_scaled[start:end], sequence_length, axis=0
        ).transpose(0, 2, 1)
        all_windows.append(windows)
        all_target_indices.append(
            np.arange(start + sequence_length - 1, end, dtype=np.int64)
        )

    if not all_windows:
        raise ValueError(
            "No sequences were created. Check timestamp coverage or reduce "
            "SEQUENCE_LENGTH."
        )

    X_sequences = np.concatenate(all_windows).astype(np.float32, copy=False)
    target_indices = np.concatenate(all_target_indices)
    train_mask = target_indices < split_index
    test_mask = ~train_mask
    if not train_mask.any() or not test_mask.any():
        raise ValueError("The chronological split produced an empty sequence set.")

    y_sequences = y_values[target_indices]
    all_timestamps = pd.DatetimeIndex(timestamps).to_numpy()
    target_timestamps = all_timestamps[target_indices]
    window_indices = (
        target_indices[:, np.newaxis]
        - sequence_length
        + 1
        + np.arange(sequence_length)
    )
    window_timestamps = all_timestamps[window_indices]
    print(
        f"    Sequence shape: {X_sequences.shape}   "
        f"Train sequences: {int(train_mask.sum())}   "
        f"Test sequences: {int(test_mask.sum())}"
    )
    if np.unique(y_sequences[test_mask]).size < 2:
        print(
            "    WARNING: chronological test data contains only one class; "
            "ROC AUC and normal-flow recall cannot be measured."
        )

    return (
        X_sequences,
        y_sequences,
        window_timestamps,
        target_timestamps,
        train_mask,
        feature_names,
        split_index,
    )


class SequenceLSTMClassifier:
    def __init__(self, sequence_length, n_features):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None

    def fit(self, X, y):
        import tensorflow as tf

        tf.keras.utils.set_random_seed(baseline.RANDOM_STATE)
        self.model = tf.keras.Sequential([
            tf.keras.layers.Input(
                shape=(self.sequence_length, self.n_features)
            ),
            tf.keras.layers.LSTM(32),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ])
        self.model.compile(optimizer="adam", loss="binary_crossentropy")
        self.model.fit(
            X,
            y,
            epochs=baseline.LSTM_EPOCHS,
            batch_size=baseline.LSTM_BATCH_SIZE,
            verbose=0,
        )
        return self

    def predict_proba(self, X):
        if self.model is None:
            raise RuntimeError("The sequence LSTM must be fitted before prediction.")
        probabilities = self.model.predict(X, verbose=0).reshape(-1)
        return np.column_stack((1 - probabilities, probabilities))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def train_and_evaluate(X_train_seq, X_test_seq, y_train, y_test):
    X_train_flat = X_train_seq.reshape(len(X_train_seq), -1)
    X_test_flat = X_test_seq.reshape(len(X_test_seq), -1)
    models = baseline.get_models(X_train_flat.shape[1])
    models["LSTM"] = SequenceLSTMClassifier(
        X_train_seq.shape[1], X_train_seq.shape[2]
    )

    summary, per_class, confusions, rocs = [], [], {}, {}
    for name, model in models.items():
        print(f"\n[3] Training {name} ...")
        Xt = X_train_seq if name == "LSTM" else X_train_flat
        Xv = X_test_seq if name == "LSTM" else X_test_flat
        yt = y_train

        if name == "SVM" and baseline.SVM_MAX_TRAIN and len(yt) > baseline.SVM_MAX_TRAIN:
            indices = np.random.RandomState(baseline.RANDOM_STATE).choice(
                len(yt), baseline.SVM_MAX_TRAIN, replace=False
            )
            Xt, yt = Xt[indices], yt[indices]
            print(
                f"    (SVM trained on a {baseline.SVM_MAX_TRAIN}-sequence "
                "sample for speed)"
            )

        start = time.time()
        model.fit(Xt, yt)
        train_time = time.time() - start

        start = time.time()
        y_pred = model.predict(Xv)
        predict_time = time.time() - start

        accuracy = accuracy_score(y_test, y_pred)
        kappa = cohen_kappa_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        roc_auc = np.nan
        if np.unique(y_test).size == 2:
            fpr, tpr, _ = roc_curve(y_test, baseline.get_scores(model, Xv))
            roc_auc = auc(fpr, tpr)
            rocs[name] = (fpr, tpr, roc_auc)

        precision, recall, f1, support = precision_recall_fscore_support(
            y_test, y_pred, labels=[1, 0], zero_division=0
        )
        for label, p, r, score, count in zip(
            ["Anomaly", "Normal"], precision, recall, f1, support
        ):
            per_class.append({
                "Model": name,
                "Class": label,
                "Precision": round(p, 3),
                "Recall": round(r, 3),
                "F1": round(score, 3),
                "Support": int(count),
            })

        confusions[name] = confusion_matrix(y_test, y_pred, labels=[1, 0])
        summary.append({
            "Model": name,
            "Accuracy (%)": round(accuracy * 100, 2),
            "Correctly classified": int((y_pred == y_test).sum()),
            "Incorrectly classified": int((y_pred != y_test).sum()),
            "Cohen's kappa": round(kappa, 4),
            "MAE": round(mae, 4),
            "ROC AUC": round(roc_auc, 4) if not np.isnan(roc_auc) else np.nan,
            "Train time (s)": round(train_time, 1),
            "Predict time (s)": round(predict_time, 1),
        })
        auc_text = f"{roc_auc:.4f}" if not np.isnan(roc_auc) else "unavailable"
        print(
            f"    Accuracy = {accuracy * 100:.2f}%   "
            f"wrong = {int((y_pred != y_test).sum())}   AUC = {auc_text}   "
            f"train {train_time:.1f}s"
        )

    return pd.DataFrame(summary), pd.DataFrame(per_class), confusions, rocs


def save_outputs(summary, per_class, confusions, rocs):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    summary.to_csv(os.path.join(OUTPUT_DIR, "table2_accuracy.csv"), index=False)
    per_class.to_csv(
        os.path.join(OUTPUT_DIR, "table3_precision_recall_f1.csv"), index=False
    )

    rows = []
    for name, matrix in confusions.items():
        rows.append({
            "Model": name, "Actual": "Anomaly",
            "Pred Anomaly": matrix[0, 0], "Pred Normal": matrix[0, 1],
        })
        rows.append({
            "Model": name, "Actual": "Normal",
            "Pred Anomaly": matrix[1, 0], "Pred Normal": matrix[1, 1],
        })
    pd.DataFrame(rows).to_csv(
        os.path.join(OUTPUT_DIR, "table4_confusion_matrices.csv"), index=False
    )

    plt.figure(figsize=(8, 4))
    bars = plt.bar(summary["Model"], summary["Accuracy (%)"], color="steelblue")
    plt.ylim(min(summary["Accuracy (%)"]) - 2, 100.5)
    plt.ylabel("Accuracy (%)")
    plt.title("Chronological sequence accuracy")
    for bar, value in zip(bars, summary["Accuracy (%)"]):
        plt.text(
            bar.get_x() + bar.get_width() / 2, value + 0.05,
            f"{value:.2f}", ha="center", fontsize=9
        )
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "accuracy_comparison.png"), dpi=150)
    plt.close()

    fig, axes = plt.subplots(
        1, len(confusions), figsize=(4 * len(confusions), 3.6), squeeze=False
    )
    for axis, (name, matrix) in zip(axes[0], confusions.items()):
        axis.imshow(matrix, cmap="Blues")
        axis.set_title(name)
        axis.set_xticks([0, 1])
        axis.set_yticks([0, 1])
        axis.set_xticklabels(["Anomaly", "Normal"])
        axis.set_yticklabels(["Anomaly", "Normal"])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        for row in range(2):
            for column in range(2):
                axis.text(
                    column, row, str(matrix[row, column]),
                    ha="center", va="center",
                    color="white" if matrix[row, column] > matrix.max() / 2 else "black",
                )
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrices.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(6, 5))
    if rocs:
        for name, (fpr, tpr, score) in rocs.items():
            plt.plot(fpr, tpr, label=f"{name} (AUC={score:.4f})")
        plt.plot([0, 1], [0, 1], "k--", label="Random")
        plt.legend(loc="lower right")
        title = "Chronological ROC curves"
    else:
        plt.text(
            0.5, 0.5,
            "ROC unavailable: chronological test set has one class",
            ha="center", va="center", wrap=True,
        )
        title = "ROC curves unavailable"
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "roc_curves.png"), dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Train classifiers on chronological per-second IoT sequences."
    )
    parser.add_argument("--data", default=baseline.DATA_PATH, help="path to IoTID20 CSV")
    parser.add_argument(
        "--sample", type=int, default=None,
        help="use the first N flows after chronological sorting (quick test)",
    )
    parser.add_argument(
        "--sequence-output", default=None,
        help="path for the generated .npz sequence dataset",
    )
    args = parser.parse_args()

    if not os.path.exists(args.data):
        raise SystemExit(f"Dataset not found: {args.data}")

    X_seconds, y_seconds, timestamps = load_time_buckets(args.data, args.sample)
    (
        X_sequences, y_sequences, window_timestamps, target_timestamps, train_mask,
        feature_names, split_index,
    ) = build_sequences(X_seconds, y_seconds, timestamps, SEQUENCE_LENGTH)

    if args.sequence_output:
        sequence_path = args.sequence_output
    else:
        sample_suffix = f"_sample_{args.sample}" if args.sample else ""
        sequence_path = os.path.join(
            os.path.dirname(os.path.abspath(args.data)),
            f"IoT_Network_Intrusion_LSTM_sequences{sample_suffix}.npz",
        )
    if not sequence_path.lower().endswith(".npz"):
        raise ValueError("--sequence-output must use the .npz extension.")
    os.makedirs(os.path.dirname(os.path.abspath(sequence_path)), exist_ok=True)
    np.savez_compressed(
        sequence_path,
        X_sequences=X_sequences,
        y=y_sequences,
        window_timestamps=window_timestamps,
        target_timestamps=target_timestamps,
        train_mask=train_mask,
        feature_names=feature_names,
        sequence_length=np.asarray(SEQUENCE_LENGTH),
        max_gap_seconds=np.asarray(MAX_GAP_SECONDS),
        label_definition=np.asarray(
            "anomaly if any flow in the timestamp-second is anomalous"
        ),
        split_timestamp=np.asarray(str(timestamps[split_index])),
    )
    print(f"\nSequence dataset saved to: {sequence_path}")

    X_train = X_sequences[train_mask]
    X_test = X_sequences[~train_mask]
    y_train = y_sequences[train_mask]
    y_test = y_sequences[~train_mask]
    summary, per_class, confusions, rocs = train_and_evaluate(
        X_train, X_test, y_train, y_test
    )
    save_outputs(summary, per_class, confusions, rocs)

    print("\n================ CHRONOLOGICAL SEQUENCE RESULTS ================")
    print(summary.to_string(index=False))
    print("\n================ PER-CLASS METRICS ================")
    print(per_class.to_string(index=False))
    print(f"\nResults saved in '{OUTPUT_DIR}'.")
    print(
        "Note: the test split is chronological. If it contains only one class, "
        "ROC AUC is undefined and is left blank."
    )


if __name__ == "__main__":
    main()
