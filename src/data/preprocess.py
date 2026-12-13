from pathlib import Path

import pandas as pd
import yaml

FEATURES = ["VendorID", "passenger_count", "trip_distance",
            "PULocationID", "DOLocationID", "hour", "dayofweek"]
TARGET = "duration_min"


def clean_and_featurize(path, sample_size, seed):
    df = pd.read_parquet(path)
    df["duration_min"] = (
        df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60

    # keep only the file's own month (TLC files contain stray dates)
    main_month = df["tpep_pickup_datetime"].dt.to_period("M").mode()[0]
    df = df[df["tpep_pickup_datetime"].dt.to_period("M") == main_month]

    # basic outlier filters
    df = df[(df["duration_min"].between(1, 120))
            & (df["trip_distance"].between(0.1, 100))
            & (df["passenger_count"].between(1, 6))]

    df = df.sample(n=min(sample_size, len(df)), random_state=seed)
    df["hour"] = df["tpep_pickup_datetime"].dt.hour
    df["dayofweek"] = df["tpep_pickup_datetime"].dt.day_of_week
    return df[FEATURES + [TARGET]].reset_index(drop=True)


if __name__ == "__main__":
    with open("params.yaml") as f:
        params = yaml.safe_load(f)["data"]
    out = Path("data/processed")
    out.mkdir(parents=True, exist_ok=True)

    ref = clean_and_featurize(params["ref_file"], params["sample_size"], params["seed"])
    new = clean_and_featurize(params["new_file"], params["sample_size"], params["seed"])
    ref.to_parquet(out / "reference.parquet", index=False)
    new.to_parquet(out / "new_batch.parquet", index=False)
    print("reference:", ref.shape, "| new batch:", new.shape)