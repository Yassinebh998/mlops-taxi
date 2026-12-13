import sys

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

MODEL_NAME = "taxi-duration-model"
mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()


def alias_version(alias):
    try:
        return client.get_model_version_by_alias(MODEL_NAME, alias).version
    except MlflowException:
        return None

def promote():
    staging = alias_version("staging")
    if staging is None:
        sys.exit("No staging version to promote.")
    current = alias_version("production")
    if current is not None:
        client.set_registered_model_alias(MODEL_NAME, "previous", current)
    client.set_registered_model_alias(MODEL_NAME, "production", staging)
    print(f"production -> v{staging} (previous: v{current})")


def rollback():
    previous = alias_version("previous")
    if previous is None:
        sys.exit("No previous version to roll back to.")
    client.set_registered_model_alias(MODEL_NAME, "production", previous)
    print(f"production rolled back -> v{previous}")


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "promote"
    {"promote": promote, "rollback": rollback}[action]()