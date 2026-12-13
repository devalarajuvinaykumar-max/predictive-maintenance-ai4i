import argparse  # Parse command-line sensor arguments cleanly
from pathlib import Path  # Cross-platform path handling
import joblib  # Load serialized production pipeline and threshold bundle
import numpy as np  # Compute physics preview values for display
import pandas as pd  # Construct 1-row DataFrame matching training schema


def parse_args() -> argparse.Namespace:
    """Define and validate CLI flags for live machine sensor scoring."""
    parser = argparse.ArgumentParser(
        description="Score a factory machine sensor snapshot for failure risk."
    )
    parser.add_argument(
        "--type",
        type=str,
        required=True,
        choices=["L", "M", "H", "l", "m", "h"],
        help="Product quality tier: L (Low), M (Medium), or H (High).",
    )
    parser.add_argument(
        "--air-temp",
        type=float,
        required=True,
        help="Ambient air temperature in Kelvin (e.g., 298.5).",
    )
    parser.add_argument(
        "--process-temp",
        type=float,
        required=True,
        help="Process temperature in Kelvin (e.g., 308.9).",
    )
    parser.add_argument(
        "--rpm",
        type=float,
        required=True,
        help="Rotational speed in RPM (e.g., 1420).",
    )
    parser.add_argument(
        "--torque",
        type=float,
        required=True,
        help="Torque in Nm (e.g., 52.4).",
    )
    parser.add_argument(
        "--wear",
        type=float,
        required=True,
        help="Cumulative tool wear in minutes (e.g., 190).",
    )
    args = parser.parse_args()

    # Basic physical sanity checks to reject impossible sensor readings
    if args.air_temp <= 0 or args.process_temp <= 0:
        parser.error("Temperatures in Kelvin must be positive.")
    if args.rpm <= 0:
        parser.error("--rpm must be greater than 0.")
    if args.torque < 0 or args.wear < 0:
        parser.error("--torque and --wear cannot be negative.")

    args.type = args.type.upper()  # Normalize lowercase l/m/h to uppercase L/M/H
    return args


def classify_risk(prob: float, threshold: float) -> tuple[str, str]:
    """Map predicted failure probability and tuned threshold to (decision, risk_level)."""
    if prob < threshold:
        return "NORMAL", "LOW"
    if prob < 0.25:
        return "ALERT", "MEDIUM"
    return "ALERT", "HIGH"


def main() -> None:
    """Load saved production pipeline, score CLI sensor input, and print maintenance decision."""
    args = parse_args()

    project_root = Path(__file__).resolve().parent.parent  # Resolve repo root
    bundle_path = project_root / "models" / "production_model.joblib"  # Saved Stage 5 artifact

    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Production bundle not found at {bundle_path}. Run 'python -m src.evaluate' first."
        )

    bundle = joblib.load(bundle_path)  # Unpack pipeline, tuned threshold, and model metadata
    model_name: str = bundle["model_name"]
    pipeline = bundle["pipeline"]
    threshold: float = float(bundle["threshold"])

    # Build a 1-row DataFrame using the exact raw column names expected by PhysicsFeatureEngineer
    input_df = pd.DataFrame(
        [
            {
                "Type": args.type,
                "Air temperature [K]": args.air_temp,
                "Process temperature [K]": args.process_temp,
                "Rotational speed [rpm]": args.rpm,
                "Torque [Nm]": args.torque,
                "Tool wear [min]": args.wear,
            }
        ]
    )

    # Run full pipeline (PhysicsFeatureEngineer -> ColumnTransformer -> LightGBM)
    failure_prob = float(pipeline.predict_proba(input_df)[0, 1])
    decision, risk_level = classify_risk(failure_prob, threshold)

    # Derived physics summary for operator interpretability
    temp_diff_k = args.process_temp - args.air_temp
    power_w = args.torque * (args.rpm * 2.0 * np.pi / 60.0)
    wear_torque = args.wear * args.torque

    print("=== INDUSTRIAL MACHINE FAILURE PREDICTION ===")
    print(f"Model Used          : {model_name}")
    print(f"Input Tier / RPM    : Type={args.type} | RPM={args.rpm:.0f} | Torque={args.torque:.1f} Nm | Wear={args.wear:.0f} min")
    print(f"Derived Physics     : dT={temp_diff_k:.2f} K | Power={power_w:.1f} W | Wear*Torque={wear_torque:.1f}")
    print("-" * 48)
    print(f"Failure Probability : {failure_prob:.4f} ({failure_prob * 100.0:.2f}%)")
    print(f"Decision Threshold  : {threshold:.4f}")
    print(f"Decision            : {decision}")
    print(f"Risk Level          : {risk_level}")


if __name__ == "__main__":
    main()