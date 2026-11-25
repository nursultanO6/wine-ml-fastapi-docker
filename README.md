# Wine Classification API

A small machine learning project that trains a classifier on scikit-learn's Wine dataset and serves predictions through a FastAPI application. The model predicts one of the dataset's three wine classes (`class_0`, `class_1`, or `class_2`); these are class labels, not quality ratings.

## Project files

```text
.
├── app.py             # FastAPI application
├── train_model.py     # Trains and saves the classifier
├── model.joblib       # Trained model artifact
├── requirements.txt   # Python dependencies
└── Dockerfile         # Container build instructions
```

## Run locally

Use Python 3.12 or newer. From the project directory, install the dependencies and train the model:

```bash
python -m pip install -r requirements.txt
python train_model.py
```

The training script saves `model.joblib` in the project directory and prints the held-out accuracy. Start the API:

```bash
python -m uvicorn app:app --reload
```

The local API is available at `http://127.0.0.1:8000`. Interactive Swagger documentation is at `http://127.0.0.1:8000/docs`.

## API endpoints

### `GET /`

Returns a message confirming that the API is running:

```json
{"message": "ML API is running"}
```

### `POST /predict`

Send a JSON object containing 13 numeric features in the exact order below:

1. Alcohol
2. Malic acid
3. Ash
4. Alcalinity of ash
5. Magnesium
6. Total phenols
7. Flavanoids
8. Nonflavanoid phenols
9. Proanthocyanins
10. Color intensity
11. Hue
12. OD280/OD315 of diluted wines
13. Proline

Example request:

```json
{
  "features": [13.2, 1.78, 2.14, 11.2, 100, 2.65, 2.76, 0.26, 1.28, 4.38, 1.05, 3.4, 1050]
}
```

Example response:

```json
{
  "predicted_class": 0,
  "class_name": "class_0"
}
```

The feature values must be in the listed order. A prediction is a model output; checking whether it is correct requires knowing the sample's actual class.

## Build and run with Docker

Build the image from the project directory:

```bash
docker build -t wine-ml-api .
```

Run the container and publish its port:

```bash
docker run --rm -p 8000:8000 wine-ml-api
```

Then visit `http://127.0.0.1:8000/docs` to try the API. If host port 8000 is already in use, use `-p 8001:8000` and open `http://127.0.0.1:8001/docs` instead.
