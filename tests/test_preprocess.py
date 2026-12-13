import pandas as pd

from src.data.preprocess import FEATURES, TARGET, clean_and_featurize


def make_raw(path):
    t0 = pd.Timestamp("2024-01-10 08:00:00")
    df = pd.DataFrame({
        "VendorID": [1, 2, 2, 2],
        "passenger_count": [1, 2, 1, 1],
        "trip_distance": [2.0, 5.0, 3.0, 0.0],
        "PULocationID": [100, 120, 130, 140],
        "DOLocationID": [200, 220, 230, 240],
        "tpep_pickup_datetime": [t0] * 4,
        "tpep_dropoff_datetime": [
            t0 + pd.Timedelta(minutes=m) for m in (10, 25, 500, 12)
        ],
    })
    df.to_parquet(path)


def test_columns_and_filters(tmp_path):
    f = tmp_path / "raw.parquet"
    make_raw(f)
    out = clean_and_featurize(f, sample_size=100, seed=42)
    assert list(out.columns) == FEATURES + [TARGET]
    # the 500-minute trip and the 0-mile trip must be removed
    assert len(out) == 2
    assert out[TARGET].between(1, 120).all()
    assert out["hour"].eq(8).all()