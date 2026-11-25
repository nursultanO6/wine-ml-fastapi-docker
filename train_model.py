"""Train and save a Wine classifier for the FastAPI deployment task."""

from pathlib import Path

import joblib
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "model.joblib"


def main() -> None:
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

    accuracy = accuracy_score(y_test, model.predict(X_test))
    artifact = {
        "model": model,
        "target_names": wine.target_names.tolist(),
        "feature_names": wine.feature_names,
    }
    joblib.dump(artifact, MODEL_PATH)

    print(f"Saved trained Wine classifier to {MODEL_PATH}")
    print(f"Held-out accuracy: {accuracy:.3f}")
    print("Target classes:", ", ".join(wine.target_names))


if __name__ == "__main__":
    main()
