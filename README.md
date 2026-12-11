# Concrete Compressive Strength Prediction

An end-to-end academic machine learning project and Flask web application that estimates concrete compressive strength (MPa) from mix composition and curing age.

**Course:** Foundations of AI, ML & Data Science + Machine Learning and Model Building  
**Program:** B.Tech Computer Science Engineering, Semester VII  
**Case study:** 33

Machine learning estimates are **not** laboratory-tested strength values and are **not** sufficient for structural approval.

## Problem statement

Construction teams often wait 28 days for cylinder tests before compressive strength is confirmed. This system analyses the official UCI Concrete Compressive Strength dataset, compares linear and non-linear regressors, and provides a planning estimate from eight mix inputs. Laboratory testing remains necessary for acceptance and safety-critical decisions.

## Dataset

- Source: [UCI Concrete Compressive Strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) (Yeh, 1998)
- Local files: `Concrete_Data.xls`, `Concrete_Readme.txt` (copied to `data/raw/`)
- 1,030 observations, 8 inputs, 1 target (MPa)
- Inputs: cement, blast furnace slag, fly ash, water, superplasticizer, coarse aggregate, fine aggregate (kg/m³), age (days)

## Technology stack

Python 3, NumPy, Pandas, scikit-learn, XGBoost, TensorFlow/Keras, Matplotlib, Seaborn, Joblib, Flask, Bootstrap 5, Chart.js, Jupyter.

## Architecture

```
Concrete_Data.xls → src/data_loader.py → data/processed/concrete.csv
        → train.py → models/*.pkl + neural_network.keras + model_metadata.json
        → Flask (app/) → templates + Chart.js
```

Training and inference share the same feature order and fitted scalers/pipelines. Models are not retrained on each prediction.

## Folder structure

See the repository root: `app/`, `templates/`, `static/`, `data/`, `notebooks/`, `src/`, `models/`, `reports/`, `outputs/`, `tests/`, `main.py`, `train.py`.

## Installation

The project folder name contains a colon (`:`), which Python's `venv` module rejects as a path separator. Create the environment **next to** this folder:

```bash
python3 -m venv "/Users/manasmore/Desktop/FINAL PROJECT/.concrete-venv"
source "/Users/manasmore/Desktop/FINAL PROJECT/.concrete-venv/bin/activate"
cd "/Users/manasmore/Desktop/FINAL PROJECT/Foundation AI:ML"
pip install -r requirements.txt
export PYTHONPATH="$PWD"
```

For local model training and notebook work, install the full development stack instead:

```bash
pip install -r requirements-training.txt
```

If TensorFlow has no wheel for your Python version, create the virtual environment with Python 3.11 or 3.12.

## Running the notebooks

```bash
source .venv/bin/activate
jupyter notebook notebooks/
```

Order: `01_data_exploration.ipynb`, `02_gradient_descent.ipynb`, `03_feature_engineering.ipynb`, then after training `04_model_comparison.ipynb` and `05_learning_curves.ipynb`.

## Training the models

```bash
source .venv/bin/activate
python train.py
```

This writes models, evaluation CSVs, learning-curve analysis, visualizations, and `reports/site_engineer_brief.md`.

## Starting the web application

```bash
source .venv/bin/activate
python main.py
```

Open http://127.0.0.1:5000

## Making predictions

Use **Predict Strength**, optionally load the sample mix, choose a trained model, and submit. The browser posts JSON to `/api/predict` and displays the model’s numeric output plus held-out test RMSE/MAE/R².

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/health` | App and model-load status |
| GET | `/api/dashboard` | Dataset and evaluation statistics |
| GET | `/api/models` | Available models and test metrics |
| POST | `/api/predict` | One-model prediction |
| POST | `/api/compare` | Predictions from every loaded model |

Example body (for testing only; the numeric result is not known in advance):

```json
{
  "cement": 350,
  "slag": 0,
  "fly_ash": 0,
  "water": 190,
  "superplasticizer": 0,
  "coarse_aggregate": 1000,
  "fine_aggregate": 800,
  "age": 28,
  "model": "random_forest"
}
```

## Model evaluation

Reported metrics are **held-out test set** RMSE, MAE and R² (`test_size=0.20`, `random_state=42`) after documenting and dropping exact duplicate rows. The best model is the lowest test RMSE. Learning curves use 5-fold CV (neural network uses a validation split across growing training subsets).

## Safety limitations

- Overpredicting strength can be dangerous if the estimate is treated as a test result.
- Low RMSE is an average historical error, not a structural safety proof.
- Predictions are for preliminary planning within the training distribution.
- See `reports/site_engineer_brief.md`.

## Tests

```bash
source .venv/bin/activate
python -m pytest -q
```

## Academic deliverables

1. `notebooks/02_gradient_descent.ipynb`
2. `notebooks/03_feature_engineering.ipynb`
3. `notebooks/04_model_comparison.ipynb`
4. `notebooks/05_learning_curves.ipynb` and `reports/learning_curve_analysis.csv`
5. `reports/site_engineer_brief.md`
