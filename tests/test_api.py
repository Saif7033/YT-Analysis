import os

os.environ.setdefault("SKIP_MODEL_LOAD", "1")

from fastapi.testclient import TestClient
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from fast_api.app import app, preprocess_comment

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@pytest.fixture
def client():
    samples = [
        ("this video is amazing love it", 1),
        ("awesome tutorial super helpful", 1),
        ("this is okay average video", 0),
        ("just a normal explanation", 0),
        ("terrible confusing waste of time", -1),
        ("hate this bad audio quality", -1),
    ]
    texts = [preprocess_comment(text) for text, _ in samples]
    labels = [label for _, label in samples]

    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    features = vectorizer.fit_transform(texts)
    model = LogisticRegression(random_state=42)
    model.fit(features, labels)

    app.state.model = model
    app.state.vectorizer = vectorizer

    with TestClient(app) as test_client:
        yield test_client

    app.state.model = None
    app.state.vectorizer = None


def test_home_and_health(client):
    home_res = client.get("/")
    assert home_res.status_code == 200
    assert "YouTube Sentiment Analysis API" in home_res.json()["message"]

    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json() == {
        "status": "ok",
        "model_loaded": True,
        "vectorizer_loaded": True,
    }


def test_predict_endpoint(client):
    res = client.post(
        "/predict",
        json={"comments": ["This video is amazing!", "Terrible waste of time."]},
    )
    assert res.status_code == 200
    body = res.json()
    assert len(body) == 2
    assert all(item["sentiment"] in {"-1", "0", "1"} for item in body)


def test_predict_empty_returns_400(client):
    res = client.post("/predict", json={"comments": []})
    assert res.status_code == 400


def test_predict_with_timestamps_endpoint(client):
    res = client.post(
        "/predict_with_timestamps",
        json={
            "comments": [
                {"text": "Awesome tutorial!", "timestamp": "2026-10-01 10:00:00"},
                {"text": "Terrible audio.", "timestamp": "2026-10-02 11:00:00"},
            ]
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert len(body) == 2
    assert body[0]["timestamp"] == "2026-10-01 10:00:00"
    assert all(item["sentiment"] in {"-1", "0", "1"} for item in body)


def test_generate_chart_valid_and_invalid(client):
    res = client.post("/generate_chart", json={"sentiment_counts": {"1": 5, "0": 3, "-1": 2}})
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/png"
    assert res.content.startswith(PNG_SIGNATURE)

    assert client.post("/generate_chart", json={"sentiment_counts": {}}).status_code == 400
    assert client.post("/generate_chart", json={"sentiment_counts": {"1": 0, "0": 0}}).status_code == 400
    assert client.post("/generate_chart", json={"sentiment_counts": {"1": -1, "0": 2}}).status_code == 400


def test_generate_wordcloud_valid_and_invalid(client):
    res = client.post(
        "/generate_wordcloud",
        json={"comments": ["Amazing explanation!", "Great machine learning walkthrough!"]},
    )
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/png"
    assert res.content.startswith(PNG_SIGNATURE)

    assert client.post("/generate_wordcloud", json={"comments": []}).status_code == 400
    assert client.post("/generate_wordcloud", json={"comments": ["!!!"]}).status_code == 400


def test_generate_trend_graph_valid_and_invalid(client):
    res = client.post(
        "/generate_trend_graph",
        json={
            "sentiment_data": [
                {"timestamp": "2026-09-01", "sentiment": 1},
                {"timestamp": "2026-10-02", "sentiment": 0},
                {"timestamp": "2026-10-15", "sentiment": -1},
            ]
        },
    )
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/png"
    assert res.content.startswith(PNG_SIGNATURE)

    assert client.post("/generate_trend_graph", json={"sentiment_data": []}).status_code == 400
    assert (
        client.post(
            "/generate_trend_graph",
            json={"sentiment_data": [{"timestamp": "not-a-date", "sentiment": 1}]},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/generate_trend_graph",
            json={"sentiment_data": [{"wrong_key": "2026-10-01"}]},
        ).status_code
        == 422
    )
