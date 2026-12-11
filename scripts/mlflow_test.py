import os
import random

from dotenv import load_dotenv
import mlflow


def main():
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

    with mlflow.start_run():
        mlflow.log_param("param1", random.randint(1, 100))
        mlflow.log_param("param2", random.random())
        mlflow.log_metric("metric1", random.random())
        mlflow.log_metric("metric2", random.uniform(0.5, 1.5))
        print("Logged random parameters and metrics.")


if __name__ == "__main__":
    main()
