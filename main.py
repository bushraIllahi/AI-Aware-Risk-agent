"""
Machine Learning Algorithms for Intrusion Detection in IoT
Implementation of: Elmahfoud et al., Procedia Computer Science 236 (2024) 460-467

What this script does (same pipeline as Fig. 1 of the paper):
    1. Load the IoTID20 dataset
    2. Pre-process  (remove duplicates, drop Timestamp, fix infinite values, label-encode text columns)
    3. Feature selection (low-variance filter)
    4. Split data 80% train / 20% test
    5. Normalise with Min-Max (0..1)
    6. Train 5 classifiers: Decision Tree, Random Forest, k-NN, AdaBoost, SVM
    7. Evaluate: accuracy, precision, recall, F1, confusion matrix, ROC curve, Cohen's kappa, MAE
    8. Save tables + charts into the  outputs/  folder

Run:
    python main.py                      (full dataset)
    python main.py --sample 100000      (quick test with 100k rows)
"""

import argparse
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")                     # save figures to files (no pop-up windows)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import (accuracy_score, auc, cohen_kappa_score,
                             confusion_matrix, mean_absolute_error,
                             precision_recall_fscore_support, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# SETTINGS  (you can change these)
# ----------------------------------------------------------------------------
DATA_PATH = os.path.join("data", "IoT_Network_Intrusion_Dataset.csv")
OUTPUT_DIR = "outputs"
RANDOM_STATE = 42          # makes results reproducible
TEST_SIZE = 0.20           # 80% train / 20% test  (paper, Section 3.2.5)
VARIANCE_THRESHOLD = 0.5   # low-variance filter threshold (paper, Section 3.2.3: "0.0 to 0.5")
SVM_MAX_TRAIN = 20000      # SVM is very slow on 250k rows, so it is trained on a sample.
                           # Set to None to train on everything (can take hours!)


# ----------------------------------------------------------------------------
# STEP 1-2: LOAD + PRE-PROCESS  (paper, Section 3.2.1 and 3.2.2)
# ----------------------------------------------------------------------------
def load_and_clean(path, sample=None):
    print("\n[1] Loading dataset ...")
    df = pd.read_csv(path)
    print(f"    Raw shape: {df.shape}")

    # Dataset cleaning -------------------------------------------------------
    df = df.drop(columns=["Timestamp"])          # insignificant column (paper)
    df = df.drop_duplicates()                    # remove duplicate rows (paper)
    print(f"    After removing duplicates + Timestamp: {df.shape}")

    if sample:                                   # optional: quick test mode
        df = df.sample(n=min(sample, len(df)), random_state=RANDOM_STATE)
        print(f"    Using a random sample of {len(df)} rows")

    # Target: binary label  (Anomaly = 1, Normal = 0)
    y = (df["Label"] == "Anomaly").astype(int)

    # Features: everything except the 3 label columns (Label, Cat, Sub_Cat)
    X = df.drop(columns=["Label", "Cat", "Sub_Cat"]).copy()

    # Label encoding: convert text columns into numbers (paper, Section 3.2.2)
    text_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    for col in text_cols:                        # Flow_ID, Src_IP, Dst_IP
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))
    print(f"    Label-encoded text columns: {text_cols}")

    # Replace infinite values with zero (paper), and any missing values too
    X = X.replace([np.inf, -np.inf], 0).fillna(0)
    return X, y


# ----------------------------------------------------------------------------
# STEP 3: FEATURE SELECTION  (paper, Section 3.2.3)
# ----------------------------------------------------------------------------
def select_features(X):
    print("\n[2] Feature selection (low-variance filter) ...")
    selector = VarianceThreshold(threshold=VARIANCE_THRESHOLD)
    selector.fit(X)
    kept = X.columns[selector.get_support()]
    print(f"    Features before: {X.shape[1]}  ->  after: {len(kept)}")
    return X[kept]


# ----------------------------------------------------------------------------
# STEP 4-5: SPLIT + NORMALISE  (paper, Section 3.2.4 and 3.2.5)
# ----------------------------------------------------------------------------
def split_and_scale(X, y):
    print("\n[3] Splitting 80/20 and Min-Max scaling ...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

    scaler = MinMaxScaler()                      # scales every feature to 0..1
    X_train = scaler.fit_transform(X_train)      # learn min/max from TRAIN only
    X_test = scaler.transform(X_test)            # apply the same min/max to TEST
    print(f"    Train: {X_train.shape}   Test: {X_test.shape}")
    return X_train, X_test, y_train.values, y_test.values


# ----------------------------------------------------------------------------
# STEP 6: THE FIVE CLASSIFIERS  (paper, Section 3 / Fig. 1)
# ----------------------------------------------------------------------------
def get_models():
    return {
        "DT":       DecisionTreeClassifier(random_state=RANDOM_STATE),
        "RF":       RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
        "K-NN":     KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "Ada Boost": AdaBoostClassifier(n_estimators=50, random_state=RANDOM_STATE),
        "SVM":      SVC(kernel="rbf", random_state=RANDOM_STATE),
    }


def get_scores(model, X_test):
    """Continuous scores needed to draw the ROC curve."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_test)[:, 1]
    return model.decision_function(X_test)       # SVM has no probabilities by default


# ----------------------------------------------------------------------------
# STEP 7: TRAIN + EVALUATE  (paper, Section 4)
# ----------------------------------------------------------------------------
def train_and_evaluate(X_train, X_test, y_train, y_test):
    summary, per_class, confusions, rocs = [], [], {}, {}

    for name, model in get_models().items():
        print(f"\n[4] Training {name} ...")

        # SVM: train on a subset to keep the run time reasonable
        Xt, yt = X_train, y_train
        if name == "SVM" and SVM_MAX_TRAIN and len(X_train) > SVM_MAX_TRAIN:
            idx = np.random.RandomState(RANDOM_STATE).choice(len(X_train), SVM_MAX_TRAIN, replace=False)
            Xt, yt = X_train[idx], y_train[idx]
            print(f"    (SVM trained on a {SVM_MAX_TRAIN}-row sample for speed)")

        t0 = time.time()
        model.fit(Xt, yt)
        train_time = time.time() - t0

        t0 = time.time()
        y_pred = model.predict(X_test)
        pred_time = time.time() - t0

        # ---- Metrics ----
        acc = accuracy_score(y_test, y_pred)
        correct = int((y_pred == y_test).sum())
        wrong = int((y_pred != y_test).sum())
        kappa = cohen_kappa_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, get_scores(model, X_test))
        roc_auc = auc(fpr, tpr)
        rocs[name] = (fpr, tpr, roc_auc)

        # Per-class precision / recall / F1   (0 = Normal, 1 = Anomaly)
        p, r, f, _ = precision_recall_fscore_support(y_test, y_pred, labels=[1, 0], zero_division=0)
        for cls, pi, ri, fi in zip(["Anomaly", "Normal"], p, r, f):
            per_class.append({"Model": name, "Class": cls, "Precision": round(pi, 3),
                              "Recall": round(ri, 3), "F1": round(fi, 3)})

        # Confusion matrix, rows = actual, columns = predicted, order [Anomaly, Normal]
        confusions[name] = confusion_matrix(y_test, y_pred, labels=[1, 0])

        summary.append({"Model": name, "Accuracy (%)": round(acc * 100, 2),
                        "Correctly classified": correct, "Incorrectly classified": wrong,
                        "Cohen's kappa": round(kappa, 4), "MAE": round(mae, 4),
                        "ROC AUC": round(roc_auc, 4),
                        "Train time (s)": round(train_time, 1), "Predict time (s)": round(pred_time, 1)})
        print(f"    Accuracy = {acc*100:.2f}%   wrong = {wrong}   AUC = {roc_auc:.4f}   "
              f"train {train_time:.1f}s")

    return pd.DataFrame(summary), pd.DataFrame(per_class), confusions, rocs


# ----------------------------------------------------------------------------
# STEP 8: SAVE TABLES AND CHARTS
# ----------------------------------------------------------------------------
def save_outputs(summary, per_class, confusions, rocs):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    summary.to_csv(os.path.join(OUTPUT_DIR, "table2_accuracy.csv"), index=False)
    per_class.to_csv(os.path.join(OUTPUT_DIR, "table3_precision_recall_f1.csv"), index=False)

    # Confusion matrices as a table (like Table 4 in the paper)
    rows = []
    for name, cm in confusions.items():
        rows.append({"Model": name, "Actual": "Anomaly", "Pred Anomaly": cm[0, 0], "Pred Normal": cm[0, 1]})
        rows.append({"Model": name, "Actual": "Normal", "Pred Anomaly": cm[1, 0], "Pred Normal": cm[1, 1]})
    pd.DataFrame(rows).to_csv(os.path.join(OUTPUT_DIR, "table4_confusion_matrices.csv"), index=False)

    # Chart 1: accuracy comparison
    plt.figure(figsize=(7, 4))
    bars = plt.bar(summary["Model"], summary["Accuracy (%)"], color="steelblue")
    plt.ylim(min(summary["Accuracy (%)"]) - 2, 100.5)
    plt.ylabel("Accuracy (%)"); plt.title("Accuracy of the five classifiers")
    for b, v in zip(bars, summary["Accuracy (%)"]):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUTPUT_DIR, "accuracy_comparison.png"), dpi=150); plt.close()

    # Chart 2: confusion matrices
    fig, axes = plt.subplots(1, len(confusions), figsize=(4 * len(confusions), 3.6))
    for ax, (name, cm) in zip(axes, confusions.items()):
        ax.imshow(cm, cmap="Blues")
        ax.set_title(name); ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Anomaly", "Normal"]); ax.set_yticklabels(["Anomaly", "Normal"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout(); plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrices.png"), dpi=150); plt.close()

    # Chart 3: ROC curves (like Fig. 3 - 7)
    plt.figure(figsize=(6, 5))
    for name, (fpr, tpr, a) in rocs.items():
        plt.plot(fpr, tpr, label=f"{name} (AUC={a:.4f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC curves"); plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(os.path.join(OUTPUT_DIR, "roc_curves.png"), dpi=150); plt.close()


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA_PATH, help="path to IoTID20 csv")
    parser.add_argument("--sample", type=int, default=None, help="use only N random rows (quick test)")
    args = parser.parse_args()

    if not os.path.exists(args.data):
        raise SystemExit(f"Dataset not found: {args.data}\n"
                         f"Put IoT_Network_Intrusion_Dataset.csv inside the 'data' folder.")

    X, y = load_and_clean(args.data, args.sample)
    X = select_features(X)
    X_train, X_test, y_train, y_test = split_and_scale(X, y)
    summary, per_class, confusions, rocs = train_and_evaluate(X_train, X_test, y_train, y_test)
    save_outputs(summary, per_class, confusions, rocs)

    print("\n================ RESULTS (compare with Table 2 of the paper) ================")
    print(summary.to_string(index=False))
    print("\n================ Per-class metrics (Table 3) ================")
    print(per_class.to_string(index=False))
    print(f"\nAll tables and charts saved in the '{OUTPUT_DIR}' folder.")


if __name__ == "__main__":
    main()
