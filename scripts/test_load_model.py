import os

from dotenv import load_dotenv
import pytest

mlflow = pytest.importorskip("mlflow")
from mlflow.tracking import MlflowClient


def _configure_mlflow():
    load_dotenv()
    dagshub_token = os.getenv("DAGSHUB_PAT")
    if not dagshub_token:
        pytest.skip("DAGSHUB_PAT environment variable is not set")

    repo_owner = os.getenv("DAGSHUB_USERNAME") or os.getenv("MLFLOW_TRACKING_USERNAME", "Saif7033")
    repo_name = os.getenv("DAGSHUB_REPO_NAME", "yt-comment-sentiment-analysis")
    os.environ["MLFLOW_TRACKING_USERNAME"] = repo_owner
    os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token
    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", f"https://dagshub.com/{repo_owner}/{repo_name}.mlflow")
    )


@pytest.mark.parametrize("model_name, stage", [("yt_chrome_plugin_model", "staging")])
def test_load_latest_staging_model(model_name, stage):
    _configure_mlflow()
    client = MlflowClient()

    latest_version_info = client.get_latest_versions(model_name, stages=[stage])
    latest_version = latest_version_info[0].version if latest_version_info else None
    assert latest_version is not None, f"No model found in the '{stage}' stage for '{model_name}'"

    model_uri = f"models:/{model_name}/{latest_version}"
    model = mlflow.pyfunc.load_model(model_uri)
    assert model is not None, "Model failed to load"
