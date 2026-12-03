# Customer Churn Prediction — ML pipeline with MLflow, FastAPI and Flask

An end-to-end machine-learning project that predicts customer churn for a telecom operator: data preparation, SVM training with a small grid search tracked in [MLflow](https://mlflow.org/), evaluation plots, a [FastAPI](https://fastapi.tiangolo.com/) prediction and retraining service, and a [Flask](https://flask.palletsprojects.com/) web form on top of it. A GitHub Actions workflow runs the pipeline on every push and pull request.

## What's inside

- **Data**: a telecom churn dataset of 3,333 customers (account length, plans, day/evening/night/international usage, customer-service calls, `Churn`), pre-split into `churn_80.csv` (2,666 rows, training) and `churn_20.csv` (667 rows, test)
- **Pipeline** (`pipeline.py`, driven by `main.py`): drops the redundant `Total … charge` columns, encodes and scales the features, trains a scikit-learn `SVC` (RBF kernel)
- **Experiment tracking**: every training run is logged to the MLflow experiment `Churn_Pred`; models are registered as `ChurnPredictionSVM` and promoted to the `Production` stage
- **Grid search**: `C` in {0.1, 1, 10} × `gamma` in {`scale`, `auto`}; the run with the best test accuracy is saved as `churn_model.joblib`
- **Evaluation**: confusion matrix (`confusion_matrix.png`) and ROC curve (`roc_curve.png`), also logged to MLflow
- **API** (`app.py`): `/predict`, `/retrain`, `/features`
- **Web form** (`flask_app.py`): a simple page that calls the API
- **Exploration**: `Customer_Churn_Prediction-1(1).py` is the exported analysis notebook (business understanding, data exploration, preparation, model evaluation and selection)

## Quick start

Tested on Python 3.11 (Linux) with the latest package versions.

```bash
git clone https://github.com/feriel-b/finalMlprojFev.git
cd finalMlprojFev

python3 -m venv .venv               # not "venv": this repo already tracks a venv/ folder
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install elasticsearch flask requests
```

`elasticsearch`, `flask` and `requests` are imported by the code but are not listed in `requirements.txt`. `pipeline.py` fails at import without `elasticsearch`. The code passes a `compatibility_mode` argument that only the 7.x client accepts (`pip install "elasticsearch<8"`). With newer clients the pipeline skips its Elasticsearch log handler and logs to the console, which is fine for local use.

**1. Start the MLflow server.** The pipeline expects it at `http://localhost:5000` (set in `pipeline.py`) and blocks at import if it isn't running, so start it first, in its own terminal:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root ./mlruns --host 127.0.0.1 --port 5000
```

**2. Prepare, train, evaluate:**

```bash
python main.py --prepare     # fits the encoder/scaler and writes the .joblib artifacts
python main.py --train       # grid search, ~1 minute; writes churn_model.joblib
python main.py --evaluate    # writes confusion_matrix.png and roc_curve.png
```

Browse the runs at <http://localhost:5000>.

**3. Serve the API:**

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

Interactive docs: <http://localhost:8000/docs>

**4. Open the web form** (in another terminal, with the API running):

```bash
python flask_app.py
```

Then go to <http://localhost:5001>.

## API

| Method | Endpoint | Description |
|---|---|---|
| POST | `/predict` | Predict churn for one customer |
| POST | `/retrain` | Retrain the SVM with new hyperparameters (`C`, `kernel`, `gamma`) and reload it |
| GET | `/features` | List the features the model expects |

`/predict` expects the original column names (with spaces), without `Churn` and without the `Total … charge` columns:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "State": "KS", "Account length": 128, "Area code": 415,
  "International plan": "No", "Voice mail plan": "Yes", "Number vmail messages": 25,
  "Total day minutes": 265.1, "Total day calls": 110,
  "Total eve minutes": 197.4, "Total eve calls": 99,
  "Total night minutes": 244.7, "Total night calls": 91,
  "Total intl minutes": 10.0, "Total intl calls": 3,
  "Customer service calls": 1
}'
# {"prediction":0,"probability":0.118...,"status":"success"}
```

`prediction` is `1` for churn and `0` otherwise; `probability` is the predicted churn probability.

```bash
curl -X POST http://localhost:8000/retrain -H "Content-Type: application/json" \
  -d '{"C": 1.0, "kernel": "rbf", "gamma": "scale"}'
```

## Repository layout

| Path | Purpose |
|---|---|
| `main.py` | Command-line entry point: `--prepare`, `--train`, `--evaluate`, `--retrain` |
| `pipeline.py` | Preprocessing, training, evaluation, plots, MLflow registration |
| `app.py` | FastAPI service |
| `flask_app.py`, `templates/index.html` | Web form |
| `churn_80.csv`, `churn_20.csv` | Training and test data |
| `*.joblib` | Saved model and preprocessing artifacts (the grid-search models are named `churnmodel_C…_kernel…_gamma….joblib`) |
| `Makefile` | Shortcuts for the same steps (`prepare`, `train`, `evaluate`, `serve`); it uses a `venv/` folder |
| `.github/workflows/pipeline.yml` | CI: installs dependencies, starts MLflow, runs `--prepare`, `--train`, `--evaluate` (Python 3.9) |
| `Dockerfile.fastapi` | Image for the API and an MLflow server (ports 8000 and 5000) |
| `Dockerfile.mlflow` | Image for an MLflow server; copies `mlflow.db` and `mlruns/` |
| `docker-compose.yml` | Elasticsearch and Kibana 7.10.0, for shipping pipeline logs |
| `testApp/` | Tests for the API |
| `notebooks/lift_pipeline.ipynb` | Separate experiment: LLM inference on tabular data (LIFT) using the UCI Adult dataset; unrelated to churn |

<!-- TODO: add a LICENSE file and fill in authors/credits (team members, course or supervisor). -->
