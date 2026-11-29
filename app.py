"""FastAPI service for the trained Wine classifier."""

from pathlib import Path
from typing import Annotated

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field
from prediction_store import add_input_row


MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"
model_artifact = joblib.load(MODEL_PATH)
model = model_artifact["model"]
target_names = model_artifact["target_names"]
feature_names = model_artifact["feature_names"]

app = FastAPI(
    title="Wine Classification API",
    description=(
        "Predict a wine class. Provide 13 numeric features in this order: "
        + ", ".join(feature_names)
        + "."
    ),
)


class PredictionRequest(BaseModel):
    features: Annotated[
        list[float],
        Field(
            min_length=len(feature_names),
            max_length=len(feature_names),
            description="13 numeric Wine dataset features in the documented order.",
        ),
    ]


@app.get("/")
def root() -> dict[str, str]:
    """Report that the prediction API is running."""
    return {"message": "ML API is running"}


@app.post("/predict")
def predict(request: PredictionRequest) -> dict[str, int | str]:
    """Predict now and queue the submitted feature row for batch storage."""
    predicted_class = int(model.predict([request.features])[0])
    input_data_id = add_input_row(request.features)
    return {
        "predicted_class": predicted_class,
        "class_name": target_names[predicted_class],
        "input_data_id": input_data_id,
    }
