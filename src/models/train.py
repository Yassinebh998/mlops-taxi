import json
import os
import subprocess
import warnings

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "taxi-duration"
MODEL_NAME = "taxi-duration-model"
TARGET = "duration_min"


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (subprocess.CalledProcessError, OSError):
        return "unknown"


def main():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    tp = params["train"]

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    df = pd.read_parquet(os.getenv("TRAIN_FILE", "data/processed/reference.parquet"))
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=tp["test_size"], random_state=tp["seed"]
    )

    candidates = {
        "random_forest": (
            RandomForestRegressor(random_state=tp["seed"], n_jobs=-1, **tp["rf"]),
            tp["rf"], mlflow.sklearn,
        ),
        "xgboost": (
            XGBRegressor(random_state=tp["seed"], n_jobs=-1, **tp["xgb"]),
            tp["xgb"], mlflow.xgboost,
        ),
    }

    results = {}
    for name, (model, hp, flavor) in candidates.items():
        with mlflow.start_run(run_name=name) as run:
            mlflow.set_tags({"git_commit": git_commit(),
                             "data_source": "data/processed/reference.parquet"})
            mlflow.log_params(hp)
            mlflow.log_param("model_type", name)
            mlflow.log_param("n_train", len(X_tr))

            model.fit(X_tr, y_tr)
            pred = model.predict(X_te)
            metrics = {
                "rmse": float(np.sqrt(mean_squared_error(y_te, pred))),
                "mae": float(mean_absolute_error(y_te, pred)),
                "r2": float(r2_score(y_te, pred)),
            }
            mlflow.log_metrics(metrics)
            extra = {"skops_trusted_types": ["sklearn.tree._tree.Tree"]} if name == "random_forest" else {}
            flavor.log_model(model, "model", **extra)
            results[name] = {"run_id": run.info.run_id, **metrics}
            print(name, metrics)

    # pick the best run by RMSE, register it, alias it "staging"
    best = min(results, key=lambda k: results[k]["rmse"])
    mv = mlflow.register_model(f"runs:/{results[best]['run_id']}/model", MODEL_NAME)
    MlflowClient().set_registered_model_alias(MODEL_NAME, "staging", mv.version)
    print(f"Best: {best} -> registered {MODEL_NAME} v{mv.version} (alias: staging)")

    with open("metrics.json", "w") as f:
        json.dump({"best_model": best, "version": int(mv.version), **results[best]}, f, indent=2)


if __name__ == "__main__":
    main()