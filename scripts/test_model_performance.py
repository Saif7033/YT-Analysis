import os
import pickle

from dotenv import load_dotenv
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

mlflow = pytest.importorskip("mlflow")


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


@pytest.mark.parametrize(
    "model_name, stage, holdout_data_path, vectorizer_path",
    [("yt_chrome_plugin_model", "staging", "data/interim/test_processed.csv", "tfidf_vectorizer.pkl")],
)
def test_model_performance(model_name, stage, holdout_data_path, vectorizer_path):
    _configure_mlflow()

    client = mlflow.tracking.MlflowClient()
    latest_version_info = client.get_latest_versions(model_name, stages=[stage])
    latest_version = latest_version_info[0].version if latest_version_info else None
    assert latest_version is not None, f"No model found in the '{stage}' stage for '{model_name}'"

    model_uri = f"models:/{model_name}/{latest_version}"
    model = mlflow.pyfunc.load_model(model_uri)

    with open(vectorizer_path, "rb") as file:
        vectorizer = pickle.load(file)

    holdout_data = pd.read_csv(holdout_data_path)
    X_holdout_raw = holdout_data["clean_comment"].fillna("")
    y_holdout = holdout_data["category"]

    X_holdout_tfidf = vectorizer.transform(X_holdout_raw)
    X_holdout_tfidf_df = pd.DataFrame(
        X_holdout_tfidf.toarray(), columns=vectorizer.get_feature_names_out()
    )

    y_pred_new = model.predict(X_holdout_tfidf_df)

    accuracy_new = accuracy_score(y_holdout, y_pred_new)
    precision_new = precision_score(y_holdout, y_pred_new, average="weighted", zero_division=1)
    recall_new = recall_score(y_holdout, y_pred_new, average="weighted", zero_division=1)
    f1_new = f1_score(y_holdout, y_pred_new, average="weighted", zero_division=1)

    expected_threshold = 0.60
    assert accuracy_new >= expected_threshold, f"Accuracy {accuracy_new:.3f} < {expected_threshold}"
    assert precision_new >= expected_threshold, f"Precision {precision_new:.3f} < {expected_threshold}"
    assert recall_new >= expected_threshold, f"Recall {recall_new:.3f} < {expected_threshold}"
    assert f1_new >= expected_threshold, f"F1 {f1_new:.3f} < {expected_threshold}"
