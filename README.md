# Wine Classification: API, Streamlit, and MLflow

This project trains a classifier on scikit-learn's Wine dataset, serves predictions through FastAPI, provides a Streamlit interface, and records training runs and registered model versions in MLflow. The classifier predicts one of three dataset classes (`class_0`, `class_1`, or `class_2`), not a wine quality rating.

## Run the full system with Docker Compose

Install Docker Desktop, then from this project directory run:

```bash
docker compose up --build -d
```

The services are available at:

- Streamlit interface: http://localhost:8501
- FastAPI and Swagger docs: http://localhost:8000/docs
- MLflow tracking and model registry: http://localhost:5000

Train and register a model from the project directory:

```bash
python -m pip install -r requirements.txt
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"  # PowerShell
python train_model.py
```

For Command Prompt, set the tracking address with `set MLFLOW_TRACKING_URI=http://127.0.0.1:5000` before running the training script. The default tracking address is `http://127.0.0.1:5000`. Each run logs the Logistic Regression settings, accuracy, macro F1, macro precision, macro recall, `model.joblib`, and an MLflow model artifact. The MLflow model is registered as `WineClassifier`; its version appears in the MLflow UI under **Models**. The local `model.joblib` continues to power the API.

Stop the services with:

```bash
docker compose down
```

## Scheduled batch prediction pipeline

`batch_predict.py` reads unprocessed wine feature rows from SQLite, loads the
trained `model.joblib`, and writes one prediction per input row. Predictions
include a UTC timestamp. The database has an `input_data` table with one column
per Wine feature, and a `predictions` table linked to its input row. A unique
constraint prevents duplicate predictions when the scheduled job runs again.
Requests made in the Streamlit app are also saved to `input_data`; the next batch
run stores their prediction in `predictions`.

Run one batch locally (install the project dependencies first):

```bash
python batch_predict.py --once
```

The first run creates `data/wine_predictions.sqlite` and seeds `input_data`
with the scikit-learn Wine dataset, so the pipeline has sample rows to process.
Later runs only predict rows that do not already have a result. To keep it
running every five minutes:

```bash
python batch_predict.py --schedule --interval-seconds 300
```

To run the scheduled job in the background with the rest of the stack, use
`docker compose up --build -d`. The `batch_predictor` service runs immediately
and repeats every five minutes; its SQLite database is stored at
`data/wine_predictions.sqlite`, so DataGrip can open the same file. View its
logs with `docker compose logs -f batch_predictor`.

New rows can be added to `input_data` using the 13 feature columns described in
the API section. For example, with SQLite installed, this PowerShell command
adds a sample row to the local database:

```powershell
sqlite3 data/wine_predictions.sqlite "INSERT INTO input_data (alcohol, malic_acid, ash, alcalinity_of_ash, magnesium, total_phenols, flavanoids, nonflavanoid_phenols, proanthocyanins, color_intensity, hue, od280_od315_of_diluted_wines, proline) VALUES (13.2, 1.78, 2.14, 11.2, 100, 2.65, 2.76, 0.26, 1.28, 4.38, 1.05, 3.4, 1050);"
```

The next batch run picks up that row and stores the predicted label (`class_0`,
`class_1`, or `class_2`) and prediction time. The assignment submission asks
for a GitHub repository link; this workspace is connected to the existing
repository `https://github.com/nursultanO6/wine-ml-fastapi-docker`.

MLflow's database and artifacts are stored in the `mlflow_data` Docker volume, so they remain available after stopping the services. To remove that saved tracking data as well, use `docker compose down -v`.

## Run without Docker

Use Python 3.12 or newer. Install dependencies and start the MLflow tracking server in one terminal:

```bash
python -m pip install -r requirements.txt
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000
```

In another terminal, train and register the model:

```bash
python train_model.py
```

Then start the API and Streamlit in separate terminals:

```bash
python -m uvicorn app:app --reload
```

```bash
streamlit run streamlit_app.py
```

Open http://localhost:8501 for the interface, http://localhost:8000/docs for the API, and http://localhost:5000 for MLflow.

## API

`POST /predict` takes a JSON object with 13 numeric features in this order: Alcohol, Malic acid, Ash, Alcalinity of ash, Magnesium, Total phenols, Flavanoids, Nonflavanoid phenols, Proanthocyanins, Color intensity, Hue, OD280/OD315 of diluted wines, and Proline.

```json
{"features": [13.2, 1.78, 2.14, 11.2, 100, 2.65, 2.76, 0.26, 1.28, 4.38, 1.05, 3.4, 1050]}
```

The response includes the predicted class number and name. The frontend sends the entered measurements to this API.
