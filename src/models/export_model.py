import shutil
from pathlib import Path

import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
dst = Path("models/production")
if dst.exists():
    shutil.rmtree(dst)
dst.mkdir(parents=True)

mlflow.artifacts.download_artifacts(
    artifact_uri="models:/taxi-duration-model@production", dst_path=str(dst)
)
print("exported to", dst.resolve())