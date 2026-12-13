from pathlib import Path  # Cross-platform file path handling
import joblib  # Serialize trained pipelines and validation artifacts
import pandas as pd  # Format model comparison table cleanly
from lightgbm import LGBMClassifier  # Gradient boosted decision trees
from sklearn.dummy import DummyClassifier  # Majority-class baseline to expose the accuracy trap
from sklearn.ensemble import RandomForestClassifier  # Bagged decision tree ensemble
from sklearn.linear_model import LogisticRegression  # Linear baseline classifier
from sklearn.metrics import (  # Classification metrics suited for imbalanced data
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline  # Bundle preprocessing + classifier into one deployable object

from src.preprocess import (  # Reuse Stage 2 & 3 leak-free data loader, splitter, and preprocessor
    RANDOM_STATE,
    build_preprocessor,
    load_clean_data,
    split_data,
)


def get_candidate_models(scale_pos_weight: float) -> dict[str, object]:
    """Instantiate baseline and imbalance-aware candidate estimators."""
    return {
        "DummyBaseline": DummyClassifier(strategy="most_frequent"),  # Always predicts 0 (no failure)
        "LogisticRegression": LogisticRegression(
            class_weight="balanced",  # Up-weight rare failures inversely to class frequency
            max_iter=1000,  # Ensure convergence on scaled + engineered features
            random_state=RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,  # Stable ensemble of 300 trees
            max_depth=10,  # Cap depth to reduce overfitting on 237 positive training rows
            class_weight="balanced",  # Penalize missed failures during split selection
            random_state=RANDOM_STATE,
            n_jobs=-1,  # Use all available CPU cores
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300,  # 300 boosting iterations
            learning_rate=0.05,  # Conservative step size for smooth probability ranking
            num_leaves=31,  # Standard tree complexity
            scale_pos_weight=scale_pos_weight,  # Ratio of negative-to-positive training rows (~28.54)
            random_state=RANDOM_STATE,
            verbose=-1,  # Suppress repetitive C++ training logs
        ),
    }


def main() -> None:
    """Train all candidate pipelines on Train, compare on Validation, and save best model."""
    project_root = Path(__file__).resolve().parent.parent  # Resolve repo root
    data_path = project_root / "data" / "raw" / "ai4i2020.csv"  # Raw dataset path
    models_dir = project_root / "models"  # Directory for serialized artifacts
    models_dir.mkdir(parents=True, exist_ok=True)  # Create models/ folder if missing

    X, y = load_clean_data(data_path)  # Load clean features (leakage dropped) and target
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)  # Stratified 70/15/15 split

    # Compute imbalance ratio strictly from y_train (never touch y_val or y_test)
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count  # ~6763 / 237 = 28.5359

    candidates = get_candidate_models(scale_pos_weight=scale_pos_weight)
    fitted_pipelines: dict[str, Pipeline] = {}
    results: list[dict[str, float | str]] = []

    for model_name, estimator in candidates.items():
        # Wrap fresh unfitted preprocessor + model into a single leak-free Pipeline
        clf_pipeline = Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),  # Physics features + scaling + one-hot encoding
                ("model", estimator),  # Classifier
            ]
        )
        clf_pipeline.fit(X_train, y_train)  # Fit ONLY on training split
        fitted_pipelines[model_name] = clf_pipeline

        # Evaluate on Validation split (Test split remains untouched!)
        y_val_pred = clf_pipeline.predict(X_val)  # Default 0.50 threshold class predictions
        y_val_prob = clf_pipeline.predict_proba(X_val)[:, 1]  # Predicted probability of failure (class 1)

        results.append(
            {
                "Model": model_name,
                "Accuracy": accuracy_score(y_val, y_val_pred),
                "Precision": precision_score(y_val, y_val_pred, zero_division=0),
                "Recall": recall_score(y_val, y_val_pred, zero_division=0),
                "F1": f1_score(y_val, y_val_pred, zero_division=0),
                "PR-AUC": average_precision_score(y_val, y_val_prob),
            }
        )

    results_df = pd.DataFrame(results).sort_values(by="PR-AUC", ascending=False)  # Rank by PR-AUC

    print(f"Training imbalance ratio (neg/pos): {scale_pos_weight:.2f}")
    print("\n=== VALIDATION SET MODEL COMPARISON (DEFAULT 0.50 THRESHOLD) ===")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    best_model_name = str(results_df.iloc[0]["Model"])  # Top model ranked by Validation PR-AUC
    best_pipeline = fitted_pipelines[best_model_name]

    artifact_path = models_dir / "best_pipeline_stage4.joblib"  # Save winning unfrozen-threshold pipeline
    joblib.dump(
        {
            "model_name": best_model_name,
            "pipeline": best_pipeline,
            "validation_table": results_df,
        },
        artifact_path,
    )
    print(f"\nSaved best candidate model ({best_model_name}) to: {artifact_path}")


if __name__ == "__main__":
    main()