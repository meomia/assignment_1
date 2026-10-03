# Forecasting Wind Power Production in Orkney

## How to run

**Files:** `script.py` (training pipeline), `features.py` (custom wind-direction transformers, shipped with the model), `MLproject` + `python_env.yaml` (MLflow Project), `exploration.ipynb` (exploration and notes).

### 1. Start the tracking server

```bash
pip install -r requirements.txt
mlflow server --host 127.0.0.1 --port 5000
```

> macOS: port 5000 is also used by AirPlay Receiver. Use `127.0.0.1` (not `localhost`) or turn AirPlay Receiver off.

### 2. Train (MLflow Project)

In a second terminal, from the repository root:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
mlflow run . --experiment-name orkney-wind-power                 # builds an isolated env from python_env.yaml (needs pyenv + virtualenv, or uv)
mlflow run . --experiment-name orkney-wind-power --env-manager local   # or: reuse the current environment
```

Optional parameters, e.g. `-P alignment=forward -P train_days=60 -P test_start=2022-02-21 -P cv_splits=5 -P register=true`.

One run logs a parent run `pipeline` with nested child runs, tagged by `study`:

| study | what it compares |
|---|---|
| `encoding_x_model` | OneHot / radians / (u,v) vector encoding x Ridge / RandomForest / XGBoost |
| `xgb_tuning` | XGBoost hyperparameters, using the best encoding for XGBoost |
| `alignment` | centered vs forward 3h power window, for the selected pipeline |
| `train_window` | training on the last 14 / 30 / 45 / 60 days vs all history |

The best pipeline is selected by time-series cross-validation MAE on the training period (the test set is only used for reporting), logged as an MLflow model, and used to forecast `data/future.csv` (logged as `future_predictions.csv` / `.png`). With `-P register=true` it is also registered as `OrkneyWindPower` and the alias `champion` is moved to it; by default nothing is registered, so a reproduction run does not replace the served model.

The served model (`OrkneyWindPower@champion`, version 1) was registered from the notebook's selected run, `Tuning_XGBoost_cfg0` in the experiment *Encoding and Model Comparison*.

### 3. Serve the model

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
mlflow models serve -m "models:/OrkneyWindPower@champion" -p 5001 --env-manager local
```

Query the prediction endpoint with weather inputs (wind speed in m/s, compass direction):

```bash
curl -X POST http://127.0.0.1:5001/invocations \
  -H 'Content-Type: application/json' \
  -d '{"dataframe_split": {"columns": ["wind_speed", "wind_dir"], "data": [[15.2, "SE"], [8.0, "SW"]]}}'
# {"predictions": [31.08..., 18.93...]}
```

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
