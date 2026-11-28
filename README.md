# IoT Intrusion Detection with Machine Learning (IoTID20)

Implementation of the paper **"Machine Learning Algorithms for Intrusion Detection in IoT – Prediction and Performance Analysis"**
(Elmahfoud et al., Procedia Computer Science 236, 2024, pp. 460–467).

**Language:** Python 3.9+  
**Libraries:** pandas, numpy (data), scikit-learn (machine learning), matplotlib (charts)  
The paper used the KNIME point-and-click tool. This project reproduces the same workflow in Python code so every step is visible.

---

## 1. Folder structure

```
iot_ids_project/
├── main.py                 <- the whole implementation (heavily commented)
├── requirements.txt        <- libraries to install
├── README.md               <- this file
├── data/                   <- PUT the IoTID20 csv here
├── outputs/                <- created when you run (tables + charts); sample results from my run included
└── .vscode/launch.json     <- lets you press F5 in VS Code
```

## 2. Setup in Visual Studio Code

1. Install **Python** (https://www.python.org, 3.9 or newer) and **VS Code**, then in VS Code install the **Python** extension (Microsoft).
2. `File > Open Folder...` and choose the `iot_ids_project` folder.
3. Copy `IoT_Network_Intrusion_Dataset.csv` into the `data/` folder
   (final path: `data/IoT_Network_Intrusion_Dataset.csv`).
4. Open a terminal (`Terminal > New Terminal`) and create a virtual environment:

   **Windows**
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
   **Mac / Linux**
   ```
   python3 -m venv venv
   source venv/bin/activate
   ```
5. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
6. (Optional) Press `Ctrl+Shift+P` > **Python: Select Interpreter** > choose the `venv` one.

## 3. Run it

```
python main.py                    # full dataset (about 5-15 min, mostly k-NN)
python main.py --sample 100000    # quick test using 100,000 rows (about 1 min)
python main.py --data "C:\path\to\file.csv"   # if the csv is elsewhere
```

Or open `main.py` and press **F5** (choose "Run IoT IDS (full dataset)" or the quick-test option).

Results are printed in the terminal and saved in `outputs/`:

| File | Corresponds to |
|---|---|
| `table2_accuracy.csv` | Table 2 (accuracy, correct / incorrect counts, kappa, MAE, AUC, timings) |
| `table3_precision_recall_f1.csv` | Table 3 (precision, recall, F1 per class) |
| `table4_confusion_matrices.csv` | Table 4 (confusion matrices) |
| `accuracy_comparison.png` | accuracy bar chart |
| `confusion_matrices.png` | confusion matrices |
| `roc_curves.png` | Fig. 3–7 (ROC curves) |

## 4. What the code does (step by step)

| Step | Paper section | In `main.py` |
|---|---|---|
| Load IoTID20 (625,783 rows, 86 columns) | 3.1 | `load_and_clean()` |
| Remove duplicates, drop `Timestamp`, replace infinite values with 0 | 3.2.1 | `load_and_clean()` |
| Label-encode text columns (`Flow_ID`, `Src_IP`, `Dst_IP`) | 3.2.2 | `load_and_clean()` |
| Low-variance feature filter (threshold 0.5) | 3.2.3 | `select_features()` |
| 80 % train / 20 % test split | 3.2.5 | `split_and_scale()` |
| Min-Max normalisation to 0..1 | 3.2.4 | `split_and_scale()` |
| Train Decision Tree, Random Forest, k-NN, AdaBoost, SVM | 3, 4 | `get_models()` |
| Accuracy, precision, recall, F1, confusion matrix, ROC, kappa, MAE | 4.1–4.3 | `train_and_evaluate()` |

The task is **binary classification**: each network flow is either `Normal` or `Anomaly` (any attack).

## 5. Results from my run (full dataset, 62,288 test flows)

| Model | Accuracy | Wrong | Anomaly F1 | Normal F1 | AUC | Paper accuracy |
|---|---|---|---|---|---|---|
| Decision Tree | 99.86 % | 90 | 0.999 | 0.992 | 0.995 | 99.80 % |
| Random Forest | 99.86 % | 89 | 0.999 | 0.992 | 0.999 | 99.79 % |
| k-NN | 99.62 % | 237 | 0.998 | 0.978 | 0.995 | 99.60 % |
| AdaBoost | 99.21 % | 493 | 0.996 | 0.953 | 0.997 | 97.26 % |
| SVM* | 96.03 % | 2472 | 0.978 | 0.770 | 0.971 | 95.48 % |

\*SVM is trained on a 20,000-row sample (`SVM_MAX_TRAIN` in `main.py`) because a standard SVM on 250,000 rows can take hours.
Set it to `None` to use all rows.

**What this shows:** the ranking from the paper is reproduced: tree-based models (DT, RF) are best, k-NN is close behind,
AdaBoost is lower mainly because it misses many Normal flows (recall 0.92), and SVM is clearly the weakest, mostly because it confuses Normal and Anomaly flows.

Small differences from the paper's numbers are expected: different tool (KNIME vs scikit-learn), different default settings,
different random split, and slightly different duplicate removal (my test set has 62,288 rows; the paper's has 56,015).

## 6. Important honest notes

* **Identifier columns help a lot.** In the paper's setup `Flow_ID`, `Src_IP`, `Dst_IP` and ports are used as features.
  In my check, the Decision Tree's two most important features were `Dst_Port` and `Flow_ID`.
  Removing the three ID columns barely changes accuracy (99.83 %), but also removing the ports drops it to about 98.9 % (DT) / 99.1 % (RF).
  So the ~99.8 % is partly helped by network identifiers specific to this one test-bed. It may not carry over to a different network.
* Because duplicates are removed *before* splitting, the test set has no exact copies of training rows, which is good practice.
* Min-Max scaling is fitted on the training data only (no information leaks from the test set).
* `cybersecurity_attacks.csv` is a different, synthetic dataset. The paper does not use it, so this project does not either.
