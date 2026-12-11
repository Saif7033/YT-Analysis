import os

from dotenv import load_dotenv
import mlflow


def promote_model():
    load_dotenv()

    dagshub_token = os.getenv("DAGSHUB_PAT")
    if not dagshub_token:
        raise EnvironmentError("DAGSHUB_PAT environment variable is not set")

    repo_owner = os.getenv("DAGSHUB_USERNAME") or os.getenv("MLFLOW_TRACKING_USERNAME", "Saif7033")
    repo_name = os.getenv("DAGSHUB_REPO_NAME", "yt-comment-sentiment-analysis")

    os.environ["MLFLOW_TRACKING_USERNAME"] = repo_owner
    os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token

    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", f"https://dagshub.com/{repo_owner}/{repo_name}.mlflow")
    )

    client = mlflow.MlflowClient()
    model_name = os.getenv("MLFLOW_MODEL_NAME", "yt_chrome_plugin_model")

    latest_version_staging = client.get_latest_versions(model_name, stages=["Staging"])[0].version

    prod_versions = client.get_latest_versions(model_name, stages=["Production"])
    for version in prod_versions:
        client.transition_model_version_stage(
            name=model_name,
            version=version.version,
            stage="Archived",
        )

    client.transition_model_version_stage(
        name=model_name,
        version=latest_version_staging,
        stage="Production",
    )
    print(f"Model version {latest_version_staging} promoted to Production")


if __name__ == "__main__":
    promote_model()
