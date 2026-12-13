from pathlib import Path  # Cross-platform path handling
from typing import Tuple  # Type annotations for clean function signatures
import numpy as np  # Array and mathematical constants (pi)
import pandas as pd  # DataFrame loading and column operations
from sklearn.base import BaseEstimator, TransformerMixin  # Base classes for custom Scikit-Learn transformers
from sklearn.compose import ColumnTransformer  # Apply different transforms to numeric vs categorical columns
from sklearn.model_selection import train_test_split  # Stratified dataset splitting
from sklearn.pipeline import Pipeline  # Chain feature engineering and preprocessing cleanly
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # Categorical encoding and feature scaling

RANDOM_STATE = 42  # Fixed seed for reproducible splits across runs
TARGET_COL = "Machine failure"  # Binary target column
LEAKAGE_COLS = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]  # Columns forbidden from features

RAW_NUMERIC_FEATURES = [  # Original 5 physical sensor columns from raw CSV
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
ENGINEERED_NUMERIC_FEATURES = [  # 3 domain physics features created inside the pipeline
    "temp_diff_k",
    "power_w",
    "wear_torque_product",
]
NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES  # All 8 numeric columns to scale
CATEGORICAL_FEATURES = ["Type"]  # Product quality tier: L (Low), M (Medium), H (High)


class PhysicsFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create domain-specific mechanical and thermal features inside a Scikit-Learn Pipeline."""
    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        """Return output column names so Pipeline.get_feature_names_out() works cleanly."""
        if input_features is None:
            base_cols = ["Type"] + RAW_NUMERIC_FEATURES
        else:
            base_cols = list(input_features)
        return np.asarray(base_cols + ENGINEERED_NUMERIC_FEATURES, dtype=object)

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "PhysicsFeatureEngineer":
        """Stateless transformer: nothing to learn from training data, return self."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute thermal gradient, mechanical power (Watts), and tool overstrain proxy."""
        df_out = X.copy()  # Copy DataFrame so we never mutate the caller's input data in place

        # 1. Thermal gap (Kelvin): low gap means poor heat dissipation from machine to ambient air
        df_out["temp_diff_k"] = df_out["Process temperature [K]"] - df_out["Air temperature [K]"]

        # 2. Mechanical power (Watts): Power = Torque (Nm) * Angular velocity (rad/s)
        angular_velocity_rad_s = df_out["Rotational speed [rpm]"] * (2.0 * np.pi / 60.0)
        df_out["power_w"] = df_out["Torque [Nm]"] * angular_velocity_rad_s

        # 3. Overstrain proxy (Nm * min): high torque combined with high tool wear causes breakage
        df_out["wear_torque_product"] = df_out["Tool wear [min]"] * df_out["Torque [Nm]"]

        return df_out


def load_clean_data(csv_path: Path) -> Tuple[pd.DataFrame, pd.Series]:
    """Load raw AI4I dataset, drop leakage columns, and return (X, y)."""
    df = pd.read_csv(csv_path)  # Read raw CSV file
    cols_to_drop = [c for c in LEAKAGE_COLS if c in df.columns]  # Identify leakage columns present
    df_clean = df.drop(columns=cols_to_drop)  # Remove all IDs and post-failure flags

    y = df_clean[TARGET_COL].astype(int)  # Extract binary target vector (0 or 1)
    X = df_clean.drop(columns=[TARGET_COL])  # Extract clean raw feature matrix
    return X, y


def split_data(
    X: pd.DataFrame, y: pd.Series, random_state: int = RANDOM_STATE
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Perform a stratified 70/15/15 Train/Validation/Test split before any fitting."""
    # Step 1: Split 70% Train and 30% Temporary (Validation + Test), preserving failure rate
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )
    # Step 2: Split the 30% Temporary set 50/50 into 15% Validation and 15% Test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor(
    numeric_cols: list[str] = NUMERIC_FEATURES,
    categorical_cols: list[str] = CATEGORICAL_FEATURES,
) -> Pipeline:
    """Build an unfitted Pipeline combining physics feature engineering and column transforms."""
    numeric_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),  # Zero mean, unit variance (fit on train only)
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),  # Safe dense encoding
            ),
        ]
    )
    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),  # Scale all 8 numeric features
            ("cat", categorical_pipeline, categorical_cols),  # One-hot encode Type column
        ],
        remainder="drop",  # Explicitly drop any unexpected extra columns
    )
    full_preprocessor = Pipeline(
        steps=[
            ("physics", PhysicsFeatureEngineer()),  # Step 1: engineer 3 domain physics columns
            ("columns", column_transformer),  # Step 2: scale numeric + one-hot encode categorical
        ]
    )
    return full_preprocessor


def main() -> None:
    """Verify Stage 3 physics feature engineering and upgraded matrix shapes."""
    project_root = Path(__file__).resolve().parent.parent  # Resolve repo root
    data_path = project_root / "data" / "raw" / "ai4i2020.csv"  # Raw dataset path

    X, y = load_clean_data(data_path)  # Load clean X and y
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)  # Stratified 70/15/15 split

    preprocessor = build_preprocessor()  # Instantiate full preprocessing + physics pipeline
    X_train_proc: np.ndarray = preprocessor.fit_transform(X_train)  # Fit ONLY on X_train
    X_val_proc: np.ndarray = preprocessor.transform(X_val)  # Transform Val using Train stats
    X_test_proc: np.ndarray = preprocessor.transform(X_test)  # Transform Test using Train stats

    print("=== STAGE 3: PHYSICS FEATURE ENGINEERING VERIFICATION ===")
    print(f"X_train_proc: {X_train_proc.shape}")  # Expected: (7000, 11) -> 8 numeric + 3 one-hot
    print(f"X_val_proc  : {X_val_proc.shape}")  # Expected: (1500, 11)
    print(f"X_test_proc : {X_test_proc.shape}")  # Expected: (1500, 11)
    print(f"Output feature names ({len(preprocessor.get_feature_names_out())}):")
    for name in preprocessor.get_feature_names_out():
        print(f"  - {name}")


if __name__ == "__main__":
    main()