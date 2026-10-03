"""Training pipeline for Orkney wind power forecasting.

Runs as an MLflow Project entry point (see MLproject). One invocation:
  1. loads and aligns power + weather data, cleans it, splits it chronologically
  2. compares wind-direction encodings x models, plus an XGBoost hyperparameter sweep
     (one nested MLflow run per candidate)
  3. selects the best candidate by time-series cross-validation MAE on the training set
  4. studies the effect of the alignment window and the training window size
  5. logs the selected model (registers it as <model-name>@champion with --register true)
     and predicts power for data/future.csv
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from features import RadiansWindEncoder, VectorWindEncoder

FEATURES = ["wind_speed", "wind_dir"]
TARGET = "power"
MAX_CAPACITY_MW = 36  # Orkney installed capacity, used as upper bound for outliers
OUTPUT_DIR = "outputs"


########################################################################################################################
# Data loading, alignment and cleaning

def read_csv_with_time_index(path):
    df = pd.read_csv(path, parse_dates=["time"], index_col="time")
    df.index = pd.to_datetime(df.index, utc=True)
    return df.sort_index()


def load_data(data_dir, alignment):
    """Aggregate 1-minute power to the 3-hourly forecast timestamps and join.

    alignment="centered": power at forecast time t is the mean over [t-1.5h, t+1.5h),
        i.e. the window the point forecast at t is most representative of.
    alignment="forward":  power at t is the mean over [t, t+3h) (plain resample('3h')).
    """
    power = read_csv_with_time_index(os.path.join(data_dir, "power.csv"))["Total"]
    weather = read_csv_with_time_index(os.path.join(data_dir, "weather.csv"))
    weather = weather.drop(columns=["Lead_hours", "Source_time"])

    if alignment == "centered":
        power_3h = power.resample("3h", offset="90min").mean()
        power_3h.index = power_3h.index + pd.Timedelta("90min")
    elif alignment == "forward":
        power_3h = power.resample("3h").mean()
    else:
        raise ValueError(f"Unknown alignment: {alignment}")

    # Short gaps in the power meter (mostly early morning) are interpolated from their
    # neighbours; longer outages (e.g. Dec 25-26) stay NaN and are dropped below.
    power_3h = power_3h.interpolate(limit=2, limit_area="inside")

    df = power_3h.to_frame("power").join(
        weather.rename(columns={"Direction": "wind_dir", "Speed": "wind_speed"}), how="inner"
    )
    return df.dropna(subset=["power", "wind_speed"])


def remove_outliers(df):
    return df[
        (df["wind_speed"] >= 0)
        & (df["power"] >= 0)
        & (df["power"] <= MAX_CAPACITY_MW)
        & ~((df["wind_speed"] < 3.5) & (df["power"] > 5))  # high power at near-zero wind: sensor error
    ].copy()


def split(df, test_start, train_days):
    """Chronological split. train_days > 0 keeps only the last N days before test_start."""
    cutoff = pd.Timestamp(test_start, tz="UTC")
    train = df[df.index < cutoff]
    test = df[df.index >= cutoff]
    if train_days > 0:
        train = train[train.index >= cutoff - pd.Timedelta(days=train_days)]
    return train[FEATURES], train[TARGET], test[FEATURES], test[TARGET]


########################################################################################################################
# Pipelines

def make_imputer():
    return ColumnTransformer(
        [("speed", SimpleImputer(strategy="median"), ["wind_speed"]),
         ("dir", SimpleImputer(strategy="most_frequent"), ["wind_dir"])],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


ENCODERS = {
    "OneHotEncoding": lambda: ColumnTransformer([
        ("speed", SimpleImputer(strategy="median"), ["wind_speed"]),
        ("dir", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
        ]), ["wind_dir"]),
    ]),
    "RadiansEncoding": lambda: Pipeline([("impute", make_imputer()), ("enc", RadiansWindEncoder())]),
    "VectorEncoding_UV": lambda: Pipeline([("impute", make_imputer()), ("enc", VectorWindEncoder())]),
}

MODELS = {
    "Ridge": lambda **p: Ridge(**{"alpha": 1.0, **p}),
    "RandomForest": lambda **p: RandomForestRegressor(**{"n_estimators": 100, "max_depth": 5, "random_state": 42, **p}),
    "XGBoost": lambda **p: XGBRegressor(**{"n_estimators": 200, "max_depth": 4, "learning_rate": 0.05,
                                           "random_state": 42, **p}),
}

XGB_SWEEP = [
    {"n_estimators": 50, "max_depth": 3, "learning_rate": 0.1},
    {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1},
    {"n_estimators": 100, "max_depth": 2, "learning_rate": 0.1},
    {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.03},
]


def build_pipeline(encoder_name, model_name, model_params=None):
    steps = [("encoder", ENCODERS[encoder_name]())]
    # Only the linear model is sensitive to feature scale; trees split on thresholds.
    if model_name == "Ridge":
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", MODELS[model_name](**(model_params or {}))))
    return Pipeline(steps)


########################################################################################################################
# Evaluation and logging

def evaluate(pipeline, X_train, y_train, X_test, y_test, cv_splits):
    cv_mae = -cross_val_score(clone(pipeline), X_train, y_train,
                              cv=TimeSeriesSplit(n_splits=cv_splits),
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


def plot_predictions(y_test, pred, title):
    fig, ax = plt.subplots(figsize=(15, 4))
    ax.plot(y_test.index, y_test.values, label="Truth")
    ax.plot(y_test.index, pred, label="Predictions")
    ax.set_title(title)
    ax.set_ylabel("Power [MW]")
    ax.legend()
    fig.tight_layout()
    return fig


def create_eda_plots(df):
    fig, ax = plt.subplots(1, 2, figsize=(16, 4))
    ax[0].scatter(df["wind_speed"], df["power"], s=8)
    curve = df.groupby("wind_speed")["power"].median()
    ax[0].plot(curve.index, curve.values, "k:", label="Median power curve")
    ax[0].set_xlabel("Wind speed [m/s]")
    ax[0].set_ylabel("Power [MW]")
    ax[0].set_title("Wind speed vs power")
    ax[0].legend()
    by_dir = df.groupby("wind_dir")[["power", "wind_speed"]].mean()
    by_dir.plot.bar(ax=ax[1], color=["tab:red", "tab:blue"])
    ax[1].set_title("Mean power and speed per direction")
    fig.tight_layout()
    return fig


def run_candidate(run_name, study, pipeline, data, cv_splits, params):
    X_train, y_train, X_test, y_test = data
    with mlflow.start_run(run_name=run_name, nested=True) as run:
        mlflow.set_tag("study", study)
        mlflow.log_params({**params, "n_train": len(X_train), "n_test": len(X_test),
                           "train_start": str(X_train.index.min()), "train_end": str(X_train.index.max())})
        metrics, pred = evaluate(pipeline, X_train, y_train, X_test, y_test, cv_splits)
        mlflow.log_metrics(metrics)
        fig = plot_predictions(y_test, pred, f"{run_name}  (test MAE {metrics['MAE']:.2f})")
        mlflow.log_figure(fig, "predictions.png")
        plt.close(fig)
        print(f"[{study}] {run_name:<40} cv_MAE {metrics['cv_MAE']:.3f} | "
              f"MAE {metrics['MAE']:.3f} | RMSE {metrics['RMSE']:.3f} | R2 {metrics['R2']:.3f}")
        return {"run_id": run.info.run_id, "run_name": run_name, "pipeline": pipeline, **metrics}


########################################################################################################################

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--test-start", default="2022-02-21")
    parser.add_argument("--train-days", type=int, default=0, help="0 = use all history before test-start")
    parser.add_argument("--alignment", default="centered", choices=["centered", "forward"])
    parser.add_argument("--cv-splits", type=int, default=5)
    parser.add_argument("--experiment-name", default="orkney-wind-power")
    parser.add_argument("--model-name", default="OrkneyWindPower")
    parser.add_argument("--register", default="false", choices=["true", "false"],
                        help="register the selected model and point the 'champion' alias at it")
    args = parser.parse_args()

    # Tracking URI comes from MLFLOW_TRACKING_URI (e.g. http://127.0.0.1:5000); without it,
    # MLflow falls back to its local default store. Under `mlflow run` the run (and its
    # experiment, set with `mlflow run --experiment-name`) already exists.
    if "MLFLOW_RUN_ID" not in os.environ:
        mlflow.set_experiment(args.experiment_name)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with mlflow.start_run(run_name="pipeline"):
        mlflow.log_params(vars(args))

        df = remove_outliers(load_data(args.data_dir, args.alignment))
        data = split(df, args.test_start, args.train_days)
        X_train, y_train, X_test, y_test = data
        print(f"Train: {X_train.index.min()} -> {X_train.index.max()} ({len(X_train)} rows)")
        print(f"Test:  {X_test.index.min()} -> {X_test.index.max()} ({len(X_test)} rows)")
        mlflow.log_input(mlflow.data.from_pandas(df.reset_index(), name="power_weather_aligned",
                                                 targets=TARGET), context="training")
        fig = create_eda_plots(df)
        mlflow.log_figure(fig, "eda.png")
        plt.close(fig)

        # --- Study 1: encoding x model ---
        candidates = []
        for enc in ENCODERS:
            for model in MODELS:
                candidates.append(run_candidate(
                    f"{enc}_{model}", "encoding_x_model", build_pipeline(enc, model), data, args.cv_splits,
                    {"encoding": enc, "model_type": model}))

        # --- Study 2: XGBoost hyperparameters (with the best encoding for XGBoost) ---
        best_xgb_enc = min((c for c in candidates if c["run_name"].endswith("_XGBoost")),
                           key=lambda c: c["cv_MAE"])["run_name"].rsplit("_", 1)[0]
        for i, p in enumerate(XGB_SWEEP):
            candidates.append(run_candidate(
                f"{best_xgb_enc}_XGBoost_cfg{i}", "xgb_tuning", build_pipeline(best_xgb_enc, "XGBoost", p),
                data, args.cv_splits, {"encoding": best_xgb_enc, "model_type": "XGBoost", **p}))

        # --- Selection: by CV MAE on the training period, so the test set stays untouched ---
        best = min(candidates, key=lambda c: c["cv_MAE"])
        print(f"\nSelected: {best['run_name']} (cv_MAE {best['cv_MAE']:.3f}, test MAE {best['MAE']:.3f})")
        mlflow.set_tags({"best_run_name": best["run_name"], "best_run_id": best["run_id"]})
        mlflow.log_metrics({"best_cv_MAE": best["cv_MAE"], "best_MAE": best["MAE"],
                            "best_RMSE": best["RMSE"], "best_R2": best["R2"]})

        # --- Study 3 & 4: alignment window and training window size, for the selected pipeline ---
        for alignment in ["centered", "forward"]:
            d = split(remove_outliers(load_data(args.data_dir, alignment)), args.test_start, args.train_days)
            run_candidate(f"alignment_{alignment}", "alignment", clone(best["pipeline"]), d, args.cv_splits,
                          {"alignment": alignment, "selected": best["run_name"]})
        for days in [14, 30, 45, 60, 0]:
            d = split(df, args.test_start, days)
            run_candidate(f"train_window_{days or 'all'}d", "train_window", clone(best["pipeline"]), d,
                          min(args.cv_splits, 3), {"train_days": days, "selected": best["run_name"]})

        # --- Log the selected model (and register it only when asked) ---
        pipeline = best["pipeline"]
        signature = infer_signature(X_train, pipeline.predict(X_train))
        register = args.register == "true"
        # cloudpickle rather than the skops default: skops only loads allow-listed types, which
        # excludes XGBoost and our own encoders. We trust this model because we trained it.
        model_info = mlflow.sklearn.log_model(
            pipeline, name="model", signature=signature, input_example=X_train.head(3),
            code_paths=["features.py"], registered_model_name=args.model_name if register else None,
            serialization_format="cloudpickle",
        )
        if register:
            client = mlflow.MlflowClient()
            client.set_registered_model_alias(args.model_name, "champion", model_info.registered_model_version)
            print(f"Registered {args.model_name} v{model_info.registered_model_version} (alias: champion)")
        else:
            print(f"Logged model {model_info.model_uri} (not registered; use -P register=true)")

        # --- Forecast data/future.csv with the model as saved by MLflow (not the in-memory object) ---
        future = read_csv_with_time_index(os.path.join(args.data_dir, "future.csv"))
        X_future = future.rename(columns={"Direction": "wind_dir", "Speed": "wind_speed"})[FEATURES]
        loaded = mlflow.pyfunc.load_model(f"models:/{args.model_name}@champion" if register else model_info.model_uri)
        forecast = X_future.assign(predicted_power=np.clip(loaded.predict(X_future), 0, MAX_CAPACITY_MW))
        forecast_path = os.path.join(OUTPUT_DIR, "future_predictions.csv")
        forecast.to_csv(forecast_path)
        mlflow.log_artifact(forecast_path)
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(forecast.index, forecast["predicted_power"], "o-", color="tab:red", label="Predicted power [MW]")
        ax.plot(forecast.index, forecast["wind_speed"], "s--", color="tab:blue", label="Forecast wind speed [m/s]")
        ax.set_title("Forecast for future.csv")
        ax.legend()
        fig.tight_layout()
        mlflow.log_figure(fig, "future_predictions.png")
        plt.close(fig)
        print("\nFuture predictions:")
        print(forecast.to_string())


if __name__ == "__main__":
    main()
