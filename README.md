# Forecasting Wind Power Production in Orkney

## How to run

**Files:** `exploration.ipynb` (data alignment, preprocessing, experiments, model registration and the `future.csv` forecast), `data/` (input data).

1. Install the dependencies and start the tracking server:
   ```bash
   pip install -r requirements.txt
   mlflow server --host 127.0.0.1 --port 5000
   ```
   > macOS: port 5000 is also used by AirPlay Receiver. Use `127.0.0.1` (not `localhost`) or turn AirPlay Receiver off.
2. Open `exploration.ipynb` and run the cells from top to bottom. The experiments are logged to the MLflow experiment **Encoding and Model Comparison** (Stage 1: encoding x model grid, Stage 2: tuning), and the best pipeline is chosen by time-series cross-validation MAE.
3. In the MLflow UI, register the final model of the selected run as `OrkneyWindPower` with the alias `champion`. The forecast cell then loads `models:/OrkneyWindPower@champion` and predicts `data/future.csv`.

Serving the model and packaging the project as an MLflow Project are not part of this submission.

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
