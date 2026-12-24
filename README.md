# IoT Intrusion Detection with Machine Learning (IoTID20)

Implementation of the paper **"Machine Learning Algorithms for Intrusion Detection in IoT – Prediction and Performance Analysis"**
(Elmahfoud et al., Procedia Computer Science 236, 2024, pp. 460–467).

**Language:** Python 3.9+ (use a TensorFlow-supported Python version to run LSTM)
**Libraries:** pandas, numpy (data), scikit-learn and TensorFlow (machine learning), matplotlib (charts)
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

1. Install **Python** (3.9 or newer and supported by the installed TensorFlow release) and **VS Code**, then in VS Code install the **Python** extension (Microsoft).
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

### Chronological sequence experiment

The separate `main_lstm.py` experiment aggregates flows that share a timestamp-second,
uses their mean numeric flow statistics and protocol proportions as one timestep, and
labels that second as anomalous if any flow in it is anomalous. It builds 10-timestep
windows, breaks sequences across timestamp gaps greater than 60 seconds, and uses an
80/20 chronological split. Baseline classifiers receive flattened versions of the same
windows; LSTM receives the 3D sequence input.

```
python main_lstm.py --sample 100000
python main_lstm.py
```

The processed sequence dataset is saved separately as
`data/IoT_Network_Intrusion_LSTM_sequences_sample_100000.npz` for the sample run, or
`data/IoT_Network_Intrusion_LSTM_sequences.npz` for the full run. Results go to
`outputs_lstm/`, leaving the original CSV and `outputs/` untouched. The dataset contains
the scaled sequence array, target labels/timestamps, train mask, and selected feature names.

The CSV has only 4,219 distinct timestamp-seconds after duplicate removal, and all
normal-only seconds occur at the beginning of the capture. Thus the later chronological
test period contains only anomalous seconds: ROC AUC and normal-class recall are undefined
for this split and are reported as unavailable. This is a genuine limitation of the source
data, not an LSTM-specific result.

### Risk-aware AI response gate

`risk_aware_agent.py` adds a model-independent safety layer for classifier predictions.
The standard `main.py` pipeline passes each test prediction from its six classifiers to
the safety layer and writes the decisions to `outputs/risk_assessments.csv`. It assigns
low, medium, high, or uncertain risk and proposes monitoring, verification, alerting, or
human review. It only produces recommendations: it does not block traffic, change
devices, or execute commands.
Uncertain predictions and model disagreement abstain to human review. A separate
authorization check requires a trusted `security_analyst` role, an allowlisted action,
and explicit human approval; it only reports authorization and still performs no action.

Example after obtaining a probability from any classifier:

```python
from risk_aware_agent import RiskAwareAgent, authorize_recommendation

agent = RiskAwareAgent()
decision = agent.assess(predicted_label="Anomaly", confidence=0.94)
print(decision)

# Only call this with roles/permissions obtained from your trusted access-control
# system and after an authorized human has approved the proposal.
authorized = authorize_recommendation(
    decision,
    principal_roles=["security_analyst"],
    approved_actions=[decision.recommendation],
    human_approved=True,
)
```

The example thresholds (0.60 and 0.90) are initial policy values, not validated
operational thresholds. Calibrate them on held-out data before deployment. Model
probabilities may be uncalibrated; predictions without a probability should pass
`confidence=None` and are sent to human review. The SVM in `main.py` does not provide
probabilities by default, so its recommendations require human review. The CSV has one
row per test sample and model; `Test_sample` is its position in the test split, and
`Models_disagree` indicates whether the six classifiers predicted different labels for it.
For a smaller end-to-end run that keeps the existing `outputs/` files untouched, use:

```powershell
.\.venv312\Scripts\python.exe main.py --sample 1000 --output-dir outputs\risk-agent-demo
```

The risk decisions will then be in `outputs/risk-agent-demo/risk_assessments.csv`.
Test the policy with `python -m unittest discover -s tests`.

### 10-fold LSTM with SMOTE and class weights

Run the leakage-safe LSTM cross-validation experiment:

```powershell
python main_lstm_10fold.py --task both
python main_lstm_10fold.py --task binary --sample 100000
```

This script performs stratified 10-fold cross-validation for binary and 5-class tasks.
Variance selection, Min-Max scaling and SMOTE are fitted inside each training fold only.
It compares no balancing, SMOTE and class weights, and saves per-fold metrics, mean/SD
summaries and summed confusion matrices in `outputs/lstm_10fold/`.

## 4. What the code does (step by step)

| Step | Paper section | In `main.py` |
|---|---|---|
| Load IoTID20 (625,783 rows, 86 columns) | 3.1 | `load_and_clean()` |
| Remove duplicates, drop `Timestamp`, replace infinite values with 0 | 3.2.1 | `load_and_clean()` |
| Label-encode text columns (`Flow_ID`, `Src_IP`, `Dst_IP`) | 3.2.2 | `load_and_clean()` |
| Low-variance feature filter (threshold 0.5) | 3.2.3 | `select_features()` |
| 80 % train / 20 % test split | 3.2.5 | `split_and_scale()` |
| Min-Max normalisation to 0..1 | 3.2.4 | `split_and_scale()` |
| Train Decision Tree, Random Forest, k-NN, AdaBoost, SVM, LSTM | 3, 4 | `get_models()` |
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
LSTM is also trained on a reproducible 20,000-row sample (`LSTM_MAX_TRAIN`); its epoch count and batch size are configurable
in `main.py`. To keep the classifier compatible with the existing per-flow train/test pipeline, each flow is represented as
one timestep. This uses an LSTM layer for binary classification, but does not model dependencies between successive flows.

The checked-in output files and result table above are from a run before LSTM was added. Run `main.py` again to regenerate
the tables and charts with the LSTM results.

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
