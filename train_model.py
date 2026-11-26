"""Train, evaluate, track, and register the Wine classifier."""

import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "model.joblib"
EXPERIMENT_NAME = "Wine Classification"
REGISTERED_MODEL_NAME = "WineClassifier"


def main() -> None:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    wine = load_wine()
    X_train, X_test, y_train, y_test = train_test_split(
        wine.data,
        wine.target,
        test_size=0.2,
        random_state=42,
        stratify=wine.target,
    )

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "f1_macro": f1_score(y_test, predictions, average="macro"),
        "precision_macro": precision_score(y_test, predictions, average="macro"),
        "recall_macro": recall_score(y_test, predictions, average="macro"),
    }

    artifact = {
        "model": model,
        "target_names": wine.target_names.tolist(),
        "feature_names": wine.feature_names,
    }
    joblib.dump(artifact, MODEL_PATH)

    with mlflow.start_run(run_name="logistic-regression") as run:
        mlflow.log_params(
            {
                "model": "LogisticRegression",
                "max_iter": 1000,
                "random_state": 42,
                "test_size": 0.2,
                "split_random_state": 42,
                "scaler": "StandardScaler",
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(MODEL_PATH), artifact_path="joblib")
        signature = infer_signature(X_train, model.predict(X_train))
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="wine-classifier",
            signature=signature,
            input_example=X_train[:3],
            registered_model_name=REGISTERED_MODEL_NAME,
        )

    print(f"Saved model artifact: {MODEL_PATH}")
    print("Metrics:", ", ".join(f"{key}={value:.3f}" for key, value in metrics.items()))
    print(f"MLflow run: {run.info.run_id}")
    print(
        f"Registered model: {REGISTERED_MODEL_NAME}, "
        f"version {model_info.registered_model_version}"
    )
    print(f"Model URI: {model_info.model_uri}")


if __name__ == "__main__":
    main()
