# Industrial Machine Failure Classifier (UCI AI4I 2020)

An end-to-end, leak-free predictive maintenance pipeline built in Python (`scikit-learn`, `lightgbm`, `pandas`, `matplotlib`, `joblib`) to detect rare industrial machine failures (`3.39%` positive class) before breakdown occurs.

## Key Engineering Highlights
- **Strict Leakage Prevention:** Explicitly drops `UDI`, `Product ID`, and post-failure diagnostic flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`), and performs a stratified `70/15/15` Train/Validation/Test split (`7,000 / 1,500 / 1,500`) prior to fitting any transformation.
- **Custom Physics Feature Engineering (`PhysicsFeatureEngineer`):** Stateless Scikit-Learn `BaseEstimator` / `TransformerMixin` computing thermal gradient ($\Delta T = T_{\text{process}} - T_{\text{air}}$), mechanical power ($P = \tau \omega$), and tool overstrain ($\text{Tool wear} \times \text{Torque}$) inside the `Pipeline` to eliminate training-serving skew.
- **Imbalance-Aware Model Comparison:** Evaluates `DummyBaseline`, `LogisticRegression`, `RandomForest`, and `LightGBM` (`scale_pos_weight = 28.54`) using **PR-AUC** rather than accuracy.
- **Business-Constrained Threshold Tuning:** Shifts the decision threshold on the Validation set (`0.5000` $\rightarrow$ `0.0211`) to maximize Recall subject to a $\le 2.0\%$ False Alarm Rate, then evaluates **once** on the held-out Test set.

## Validation Model Comparison (Default `0.50` Threshold)

| Model | Accuracy | Precision | Recall | F1 | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** | **0.9893** | **0.8431** | **0.8431** | **0.8431** | **0.8929** |
| RandomForest | 0.9827 | 0.7049 | 0.8431 | 0.7679 | 0.8500 |
| LogisticRegression | 0.8620 | 0.1695 | 0.7843 | 0.2787 | 0.3561 |
| DummyBaseline | 0.9660 | 0.0000 | 0.0000 | 0.0000 | 0.0340 |

## Final Locked Test Results (`threshold = 0.0211`)
- **Test PR-AUC:** `0.8972`
- **Test Recall:** `86.27%` (`44 / 51` real failures caught before breakdown)
- **Test Precision:** `61.11%`
- **Test False Alarm Rate:** `1.93%` (`28 / 1,449` healthy machines)
- **Confusion Matrix:** `TN=1421, FP=28, FN=7, TP=44`

![Validation Precision-Recall Curve](reports/figures/pr_curve.png)
![Locked Test Confusion Matrix](reports/figures/test_confusion_matrix.png)

## Project Structure
```text
predictive-maintenance-ai4i/
├── data/raw/ai4i2020.csv
├── models/                       # Serialized production_model.joblib (gitignored)
├── reports/figures/              # PR curve and locked Test confusion matrix PNGs
├── src/
│   ├── audit.py                  # Class imbalance & leakage audit
│   ├── preprocess.py             # Stratified 70/15/15 split + PhysicsFeatureEngineer + ColumnTransformer
│   ├── train.py                  # Imbalance-aware model training & Validation PR-AUC ranking
│   ├── evaluate.py               # Validation threshold tuning & single locked Test evaluation
│   └── predict.py                # CLI inference scorer loading full serialized Pipeline
├── .gitignore
├── README.md
└── requirements.txt