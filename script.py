"""Orkney wind power forecasting: the final pipeline from exploration.ipynb as an MLflow Project.

The notebook is where the encoding, model and hyperparameters were chosen (Stage 1 grid and
Stage 2 tuning). This script rebuilds that chosen pipeline from the raw data in one run.
"""
import argparse
import os
import urllib.request

import matplotlib
matplotlib.use("Agg")  # draw plots to files; no window needed
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

MAX_CAPACITY_MW = 36  # upper bound for valid power values (notebook cell 46)
FEATURES = ["wind_speed", "wind_dir"]
TARGET = "power"
EXPERIMENT_NAME = "orkney-mlflow-project"
MODEL_NAME = "OrkneyWindPower"
DATA_DIR = "data"
OUTPUT_DIR = "outputs"


# ---------------------------------------------------------------------------------------
# 1. Load, align and clean the data (notebook cells 5-46)

def load_and_clean(data_dir):
    # Load (cells 5, 9, 11): keep total power and the forecast wind speed/direction
    power = pd.read_csv(f"{data_dir}/power.csv", parse_dates=["time"], index_col="time")
    weather = pd.read_csv(f"{data_dir}/weather.csv", parse_dates=["time"], index_col="time")
    power = power.drop(columns=["ANM", "Non-ANM"])
    weather = weather.drop(columns=["Lead_hours", "Source_time"])

    # Align (cells 18, 24, 25): mean power per 3h window, joined to the 3-hourly forecasts
    power_3h = power.resample("3h").agg({"Total": "mean"})
    df = power_3h.join(weather)
    df = df.rename(columns={"Total": "power", "Direction": "wind_dir", "Speed": "wind_speed"})

    # Missing values (cells 39, 41): drop rows without a forecast, interpolate short
    # power gaps, drop what is left (the long Dec 25-26 outage)
    df = df.dropna(subset=["wind_speed"])
    df["power"] = df["power"].interpolate(limit=2)
    df = df.dropna(subset=["power"])

    # Outliers (cell 46): physical bounds and the low-wind/high-power sensor errors
    df = df[
        (df["wind_speed"] >= 0)
        & (df["power"] >= 0)
        & (df["power"] <= MAX_CAPACITY_MW)
        & ~((df["wind_speed"] < 3.5) & (df["power"] > 5))
    ].copy()
    return df


# ---------------------------------------------------------------------------------------
# 2. Chronological split and pipeline (notebook cells 55, 57, 62, 66)

def split(df, test_start, train_days=0):
    """Train on everything before test_start, test on test_start and later (cell 55).

    train_days > 0 keeps only the last `train_days` days before test_start for training
    (to study the effect of the training window size); the test set stays the same.
    """
    cutoff = pd.Timestamp(test_start, tz="UTC")
    train, test = df[df.index < cutoff], df[df.index >= cutoff]
    if train_days > 0:
        train = train[train.index >= cutoff - pd.Timedelta(days=train_days)]
    return train[FEATURES], train[TARGET], test[FEATURES], test[TARGET]


# Compass direction -> degrees the wind blows from
DIR_MAP = {
    'N': 0.0,   'NNE': 22.5,  'NE': 45.0,   'ENE': 67.5,
    'E': 90.0,  'ESE': 112.5, 'SE': 135.0,  'SSE': 157.5,
    'S': 180.0, 'SSW': 202.5, 'SW': 225.0,  'WSW': 247.5,
    'W': 270.0, 'WNW': 292.5, 'NW': 315.0,  'NNW': 337.5
}


class RadiansWindEncoder(BaseEstimator, TransformerMixin):
    """Replace wind_dir with one angle in radians."""
    def fit(self, X, y=None): return self
    def __sklearn_is_fitted__(self): return True  # stateless, nothing to learn
    def transform(self, X):
        X_out = X.copy()
        if 'wind_dir' in X_out.columns:
            deg = X_out['wind_dir'].map(DIR_MAP)
            X_out['wind_radians'] = np.radians(deg)
            X_out = X_out.drop(columns=['wind_dir'])
        return X_out


class VectorWindEncoder(BaseEstimator, TransformerMixin):
    """Replace wind_dir with the (u, v) wind vector components."""
    def fit(self, X, y=None): return self
    def __sklearn_is_fitted__(self): return True  # stateless, nothing to learn
    def transform(self, X):
        X_out = X.copy()
        if 'wind_dir' in X_out.columns and 'wind_speed' in X_out.columns:
            rad = np.radians(X_out['wind_dir'].map(DIR_MAP))
            v = X_out['wind_speed']
            X_out['wind_u'] = -v * np.sin(rad)
            X_out['wind_v'] = -v * np.cos(rad)
            X_out = X_out.drop(columns=['wind_dir'])
        return X_out


def make_imputer():
    """Fill missing values in new data: median speed, most frequent direction."""
    return ColumnTransformer(
        [('speed', SimpleImputer(strategy='median'), ['wind_speed']),
         ('dir', SimpleImputer(strategy='most_frequent'), ['wind_dir'])],
        verbose_feature_names_out=False
    ).set_output(transform='pandas')


def make_encoder(name):
    """Imputation + wind direction encoding; `name` is the MLproject parameter `encoding`."""
    if name == "radians":
        return Pipeline([('impute', make_imputer()), ('enc', RadiansWindEncoder())])
    if name == "vector":
        return Pipeline([('impute', make_imputer()), ('enc', VectorWindEncoder())])
    if name == "onehot":
        return ColumnTransformer([
            ('speed', SimpleImputer(strategy='median'), ['wind_speed']),
            ('dir', Pipeline([
                ('impute', SimpleImputer(strategy='most_frequent')),
                ('ohe', OneHotEncoder(sparse_output=False, handle_unknown='ignore'))
            ]), ['wind_dir'])
        ])
    raise ValueError(f"Unknown encoding '{name}': use radians, vector or onehot")


def build_pipeline(encoding, n_estimators, max_depth, learning_rate):
    # No scaler: tree splits depend on the order of values, not their scale
    return Pipeline([
        ("encoder", make_encoder(encoding)),
        ("model", XGBRegressor(n_estimators=n_estimators, max_depth=max_depth,
                               learning_rate=learning_rate, random_state=42)),
    ])


# ---------------------------------------------------------------------------------------
# 3. MLflow tracking, model logging and the future.csv forecast (notebook cells 62-71)

def setup_tracking(tracking_uri):
    """Point MLflow at the tracking server and our experiment, also under `mlflow run`.

    `mlflow run` creates a run in the "Default" experiment before this script starts and
    passes it on in MLFLOW_RUN_ID. Calling set_experiment() with that run active fails
    ("active experiment ID does not match environment run ID"), so we detach from it and
    start our own run in EXPERIMENT_NAME. Returns the launcher's run (id, tracking URI) or None.
    """
    launcher_run_id = os.environ.pop("MLFLOW_RUN_ID", None)
    os.environ.pop("MLFLOW_EXPERIMENT_ID", None)
    launcher_uri = os.environ.get("MLFLOW_TRACKING_URI")

    if tracking_uri.startswith("http"):
        try:
            urllib.request.urlopen(f"{tracking_uri}/health", timeout=5)
        except OSError:
            raise SystemExit(f"No MLflow tracking server at {tracking_uri}. Start it first:\n"
                             f"  mlflow server --host 127.0.0.1 --port 5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    return (launcher_run_id, launcher_uri) if launcher_run_id else None


def evaluate(pipeline, X_train, y_train, X_test, y_test):
    """CV MAE on the training period (used for model selection), then test-set metrics."""
    cv_mae = -cross_val_score(clone(pipeline), X_train, y_train, cv=TimeSeriesSplit(n_splits=5),
                              scoring="neg_mean_absolute_error").mean()
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    metrics = {
        "cv_MAE": cv_mae,
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": root_mean_squared_error(y_test, pred),
        "R2": r2_score(y_test, pred),
    }
    return metrics, pred


def plot_test(y_test, pred, metrics):
    fig, ax = plt.subplots(figsize=(15, 4))
    ax.plot(y_test.index, y_test.values, label="Measured power")
    ax.plot(y_test.index, pred, label="Predicted power")
    ax.set_title(f"Test period (MAE {metrics['MAE']:.2f} MW)")
    ax.set_ylabel("Power [MW]")
    ax.legend()
    fig.tight_layout()
    return fig


def forecast_future(model_uri):
    """Predict data/future.csv with the model as saved in MLflow (cell 71)."""
    future = pd.read_csv(f"{DATA_DIR}/future.csv", parse_dates=["time"], index_col="time")
    X_future = future.rename(columns={"Speed": "wind_speed", "Direction": "wind_dir"})[FEATURES]
    model = mlflow.pyfunc.load_model(model_uri)
    forecast = X_future.copy()
    forecast["lead_hours"] = future["Lead_hours"]
    forecast["predicted_power"] = model.predict(X_future)

    fig, ax = plt.subplots(figsize=(15, 4))
    ax.plot(forecast.index, forecast["predicted_power"], "o-", color="tab:red", label="Predicted power [MW]")
    ax.plot(forecast.index, forecast["wind_speed"], "s--", color="tab:blue", label="Forecast wind speed [m/s]")
    ax.set_title("Power forecast for future.csv")
    ax.legend()
    fig.tight_layout()
    return forecast, fig


def main():
    parser = argparse.ArgumentParser(description="Train and log the Orkney wind power pipeline.")
    parser.add_argument("--encoding", default="radians", choices=["radians", "vector", "onehot"])
    parser.add_argument("--n-estimators", type=int, default=50)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--test-start", default="2022-02-21")
    parser.add_argument("--train-days", type=int, default=0,
                        help="train only on the last N days before test-start (0 = all history)")
    parser.add_argument("--register", default="false", choices=["true", "false"],
                        help="register the model as a new version of OrkneyWindPower")
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    args = parser.parse_args()

    launcher = setup_tracking(args.tracking_uri)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = load_and_clean(DATA_DIR)
    X_train, y_train, X_test, y_test = split(df, args.test_start, args.train_days)
    pipeline = build_pipeline(args.encoding, args.n_estimators, args.max_depth, args.learning_rate)

    run_name = f"{args.encoding}_xgb_{args.n_estimators}_{args.max_depth}"
    if args.train_days > 0:
        run_name += f"_last{args.train_days}d"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({
            "encoding": args.encoding, "model_type": "XGBoost",
            "n_estimators": args.n_estimators, "max_depth": args.max_depth,
            "learning_rate": args.learning_rate, "test_start": args.test_start,
            "train_days": args.train_days, "train_start": str(X_train.index.min()),
            "n_train": len(X_train), "n_test": len(X_test),
        })

        metrics, pred = evaluate(pipeline, X_train, y_train, X_test, y_test)
        mlflow.log_metrics(metrics)
        fig = plot_test(y_test, pred, metrics)
        mlflow.log_figure(fig, "test_predictions.png")
        plt.close(fig)
        print(" | ".join(f"{k} {v:.4f}" for k, v in metrics.items()))

        # cloudpickle instead of the default skops: skops only loads allow-listed types,
        # which excludes XGBoost and our own encoders. Only load pickled models you trust.
        register = args.register == "true"
        model_info = mlflow.sklearn.log_model(
            pipeline, name="model",
            signature=infer_signature(X_train, pipeline.predict(X_train)),
            input_example=X_train.head(3),
            serialization_format="cloudpickle",
            registered_model_name=MODEL_NAME if register else None,
        )
        if register:
            print(f"Registered {MODEL_NAME} version {model_info.registered_model_version}; "
                  f"move the 'champion' alias in the UI to deploy it.")

        forecast, fig = forecast_future(model_info.model_uri)
        forecast_path = f"{OUTPUT_DIR}/future_predictions.csv"
        forecast.to_csv(forecast_path)
        mlflow.log_artifact(forecast_path)
        mlflow.log_figure(fig, "future_predictions.png")
        plt.close(fig)
        print(forecast.head(10).round(2).to_string())

    # Leave a pointer on the empty run that `mlflow run` created in "Default"
    if launcher:
        launcher_id, launcher_uri = launcher
        mlflow.MlflowClient(tracking_uri=launcher_uri).set_tag(
            launcher_id, "see_run", f"{EXPERIMENT_NAME} / {run.info.run_id}")


if __name__ == "__main__":
    main()
