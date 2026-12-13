import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = os.getenv("MODEL_PATH", "models/production")
LOG_FILE = Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))
FEATURES = ["VendorID", "passenger_count", "trip_distance",
            "PULocationID", "DOLocationID", "hour", "dayofweek"]

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = mlflow.pyfunc.load_model(MODEL_PATH)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(title="NYC Taxi Duration API", version="1.0", lifespan=lifespan)


class Trip(BaseModel):
    VendorID: int = Field(2, ge=1, le=7)
    passenger_count: int = Field(1, ge=1, le=6)
    trip_distance: float = Field(..., gt=0, le=100)
    PULocationID: int = Field(..., ge=1, le=265)
    DOLocationID: int = Field(..., ge=1, le=265)
    hour: int = Field(..., ge=0, le=23)
    dayofweek: int = Field(..., ge=0, le=6)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict")
def predict(trip: Trip):
    start = time.perf_counter()
    row = pd.DataFrame([trip.model_dump()])[FEATURES]
    pred = float(state["model"].predict(row)[0])
    latency_ms = (time.perf_counter() - start) * 1000
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps({"ts": time.time(), "input": trip.model_dump(),
                            "prediction": pred, "latency_ms": latency_ms}) + "\n")
    return {"duration_min": round(pred, 2)}