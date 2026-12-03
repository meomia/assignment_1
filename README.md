# Forecasting Wind Power Production in Orkney

## How to run

### Files

| File | Purpose |
|---|---|
| `exploration.ipynb` | Exploration: data alignment and cleaning, encoding x model comparison and tuning (experiment *Encoding and Model Comparison*), model selection by time-series cross-validation (CV), registration, `future.csv` forecast |
| `script.py` | The selected pipeline as a script: load + clean data, chronological split, imputer + wind-direction encoder + XGBoost, MLflow logging, `future.csv` forecast |
| `MLproject` | MLflow Project: entry point and parameters for `mlflow run` |
| `python_env.yaml` | Environment for `mlflow run`: Python 3.12 + `requirements.txt` |
| `requirements.txt` | Pinned dependencies |
| `data/` | Input data: `power.csv`, `weather.csv`, `future.csv` |

Requirements: Python 3.12. For `mlflow run` without `--env-manager local`, also `pyenv` and `virtualenv` (MLflow uses them to build the environment).

### 1. Install and start the tracking server

From the repository root:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
mlflow server --host 127.0.0.1 --port 5000
```

Keep this terminal open. The UI is at http://127.0.0.1:5000.

> macOS: port 5000 is also used by AirPlay Receiver. Use `127.0.0.1` (not `localhost`) or turn AirPlay Receiver off.

### 2. Train with the MLflow Project

In a second terminal (venv activated, repository root):

```bash
mlflow run .                          # builds a fresh environment from python_env.yaml
mlflow run . --env-manager local      # or: use the current environment (faster)
```

No other flags are needed: the script connects to `http://127.0.0.1:5000` and logs to the experiment **`orkney-mlflow-project`** itself. The defaults reproduce the registered model (Radians encoding + XGBoost, 50 trees, depth 3, learning rate 0.1; CV MAE 4.31, test MAE 3.86, RMSE 5.19, R² 0.774).

Parameters (all optional):

| Parameter | Default | Meaning |
|---|---|---|
| `encoding` | `radians` | wind-direction encoding: `radians`, `vector` (u, v components) or `onehot` |
| `n_estimators`, `max_depth`, `learning_rate` | `50`, `3`, `0.1` | XGBoost hyperparameters |
| `test_start` | `2022-02-21` | first timestamp of the test period (chronological split) |
| `train_days` | `0` | train only on the last N days before `test_start` (`0` = all history); the test period stays the same |
| `register` | `false` | `true` registers the model as a new version of `OrkneyWindPower` |
| `tracking_uri` | `http://127.0.0.1:5000` | MLflow tracking server |

Example: `mlflow run . -P encoding=vector -P max_depth=4`

Each run logs its parameters, CV and test metrics (cv_MAE, MAE, RMSE, R²), the model with its input signature, a test-period plot and the `future.csv` forecast (`future_predictions.csv` / `.png`, also written to `outputs/`).

`mlflow run` first creates a run in the *Default* experiment; the script continues in `orkney-mlflow-project` and tags that run with `see_run` pointing to the real one.

### 3. Register the model

`mlflow run . -P register=true` adds the trained model as a new version of `OrkneyWindPower`. Then, in the UI (*Model registry → OrkneyWindPower*), set the alias `champion` on the version to deploy. Moving the alias is a deliberate step, so a reproduction run never changes the served model.

The currently served model is `OrkneyWindPower` version 1 (`@champion`), registered from the notebook run `Tuning_XGBoost_cfg0`.

### 4. Serve the model

In a third terminal (venv activated, tracking server running):

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
mlflow models serve -m "models:/OrkneyWindPower@champion" -p 5001 --env-manager local
```

### 5. Request predictions

```bash
curl -X POST http://127.0.0.1:5001/invocations \
  -H "Content-Type: application/json" \
  -d '{"dataframe_split": {"columns": ["wind_speed", "wind_dir"], "data": [[15.2, "SE"], [5.0, "N"]]}}'
# {"predictions": [31.01..., 15.01...]}
```

Input: wind speed in m/s and compass direction (`N`, `NNE`, …, `NNW`). Output: predicted power in MW.

### Notebook

`exploration.ipynb` needs the tracking server from step 1. Running it top to bottom repeats the comparison experiments; its last cells load `models:/OrkneyWindPower@champion` and forecast `data/future.csv`.

---

## Assignment brief

The Orkney archipelago in the UK generates more than its net electricity needs from renewable energy, primarily wind power. However, wind power production is inherently variable and difficult to predict. Accurate forecasting is critical for grid stability, planning, and efficient energy distribution.

In this assignment, you will design, implement, and serve a **reproducible machine learning pipeline** that predicts wind power generation in Orkney using real-world historical power data and weather forecasts. The emphasis is not on achieving the best possible accuracy, but on demonstrating good practices in **data engineering, modeling, reproducibility, and deployment** across the full machine learning lifecycle.

## How to get started
1. First press the green button on the right called **Use this template** > **Create a new repository** > Set it as **private** when creating it.
2. Once you have a copy repository, add us as collaborators through **Settings > Collaborators > Add people > Insert the following emails**: **msia@itu.dk, jaga@itu.dk, admchai@itu.dk** *(IMPORTANT: this is so we can check your project later on)*.
3. Then, click on **<>Code**, select **Codespaces**, and finally **Create codespace on main**.

In the assignment repository you will find a Jupyter Notebook `exploration.ipynb` with detailed instructions and helper code to get you started. Go through the steps in this notebook to get familiar with the datasets, pipelines, and working with MLflow. Your final project should solve the tasks mentioned below in the *Task description*.

---


## Task description

You will build a **training and deployment pipeline** that transforms raw data into a forecasting service.
  
  - [ ] Data alignment

  * Load power generation and weather forecast data
  * Align the two data sources temporally (e.g. resampling, joins, or interpolation)
  * Clearly justify your alignment strategy and discuss its implications

  - [ ] Data preprocessing with pipelines

   * Apply a suitable data-splitting strategy for train and test
   * Handle missing values
   * Transform wind direction into a numeric representation (e.g. encoding, radians, vector form)
   * Scale numerical features where appropriate


  - [ ] Model training and evaluation

  * Train at least 2 regression models of your choice
  * Use evaluation metrics appropriate for regression
  * Use the `future.csv` file to generate future predictions (to check that your model works on new data)

  - [ ] Experiment tracking with MLflow
  
  * Log parameters, metrics, and artifacts using MLflow Tracking
  * Organize experiments and runs clearly
  * Use MLflow to compare model variants and select a best model
  * You need to include in a report the results of your experiments from the MLflow interface
  
  - [ ] Model serving
  
  * Register the selected model using the MLflow Model format
  * Serve the model
  * Expose a prediction endpoint that accepts weather inputs and returns power forecasts
  * You need to include in a report a screen capture showing successful serving of the model
    
  - [ ] Reproducibility with MLflow Projects
  
  * Package your training code as an MLProject
  * Specify dependencies using an environment file
  * Ensure the project can be executed from scratch on another machine
  
  - [ ] Reflection
  
  * Discussion of training data window size (e.g. 90 days)
  * Mention limitations of your approach and potential improvements
---

## Deliverables

### Report (PDF)

There are 2 deliverables for this project:

- a report
- the repository containing the MLFlow project and the .py script

In the report you briefly describe how you solved the tasks above. For each task above explain why you chose a particular approach. Include the link to the repository in the report.

**Maximum length:** 5 pages (excluding figures)

**File name:** `<itu_username>-A1-report.pdf`

**Submission:** on LearnIt

**Include the link to the Git repository in the report.**

### Code repository

* A Git repository containing all code needed to run the pipeline
* Code must run without errors
* Code must be packaged as MLProject; it should be possible to run it with `mlflow run`
* Include instructions for running training and deployment

---

## Assessment criteria

Your submission will be evaluated based on:

* Pipeline design and correctness
* Quality of preprocessing, feature engineering, modeling, and evaluation decisions
* Appropriate use of MLflow for tracking and reproducibility
* Clarity and depth of reflection in the report

Model accuracy alone is *not* a grading criterion.
