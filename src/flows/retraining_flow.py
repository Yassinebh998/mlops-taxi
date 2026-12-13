import os
import subprocess
import sys

import pandas as pd
from prefect import flow, get_run_logger, task
from scipy.stats import ks_2samp

FEATURES = ["trip_distance", "PULocationID", "DOLocationID", "hour", "dayofweek"]
REF = "data/processed/reference.parquet"
NEW = "data/processed/new_batch.parquet"
COMBINED = "data/processed/combined.parquet"


def notify_failure(flow, flow_run, state):
    # hook called by Prefect when the whole flow ends in a failed state
    print(f"ALERT: flow '{flow.name}' run '{flow_run.name}' failed: {state.message}")


@task(retries=3, retry_delay_seconds=10, timeout_seconds=600)
def run_script(path: str, env: dict | None = None):
    log = get_run_logger()
    log.info(f"running {path}")
    subprocess.run([sys.executable, path], check=True, env={**os.environ, **(env or {})})


@task(retries=2, retry_delay_seconds=5)
def detect_drift(threshold: float = 0.4) -> tuple[bool, float]:
    log = get_run_logger()
    ref, new = pd.read_parquet(REF), pd.read_parquet(NEW)
    drifted = []
    for col in FEATURES:
        p = ks_2samp(ref[col], new[col]).pvalue
        log.info(f"{col}: KS p-value = {p:.4g}")
        if p < 0.01:
            drifted.append(col)
    share = len(drifted) / len(FEATURES)
    log.info(f"drifted features: {drifted} ({share:.0%})")
    return share >= threshold, share


@task
def build_training_set():
    pd.concat([pd.read_parquet(REF), pd.read_parquet(NEW)]).to_parquet(COMBINED, index=False)


@flow(name="taxi-retraining", on_failure=[notify_failure])
def retraining_flow(force: bool = False):
    log = get_run_logger()
    run_script("src/data/preprocess.py")
    drift, share = detect_drift()
    if not (drift or force):
        log.info(f"Only {share:.0%} of features drifted, keeping current model.")
        return "skipped"
    log.info(f"Retraining ({share:.0%} of features drifted, forced={force}).")
    build_training_set()
    run_script("src/models/train.py", env={"TRAIN_FILE": COMBINED})
    run_script("src/models/promote.py")
    return "retrained"


if __name__ == "__main__":
    retraining_flow(force=True)