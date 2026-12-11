# app.py

from contextlib import asynccontextmanager
from functools import lru_cache
import io
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import joblib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import pandas as pd
from pydantic import BaseModel, Field
import sklearn
from wordcloud import WordCloud

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


CONTRACTIONS = {
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "wasn't": "was not",
    "weren't": "were not",
    "can't": "can not",
    "couldn't": "could not",
    "won't": "will not",
    "wouldn't": "would not",
    "shouldn't": "should not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "mustn't": "must not",
    "mightn't": "might not",
    "needn't": "need not",
}

NEGATION_WORDS = {"not", "but", "however", "no", "yet"}


# ==========================================
# Request Models
# ==========================================


class CommentRequest(BaseModel):
    comments: list[str]


class CommentWithTimestamp(BaseModel):
    text: str
    timestamp: str


class CommentsWithTimestampRequest(BaseModel):
    comments: list[CommentWithTimestamp]


class SentimentCountsRequest(BaseModel):
    sentiment_counts: dict[str, int]


class SentimentItem(BaseModel):
    timestamp: str
    sentiment: int = Field(..., ge=-1, le=1)


class SentimentDataRequest(BaseModel):
    sentiment_data: list[SentimentItem]


# ==========================================
# Preprocessing Helpers
# ==========================================


@lru_cache(maxsize=1)
def _get_stop_words() -> set[str]:
    try:
        return set(stopwords.words("english")) - NEGATION_WORDS
    except LookupError:
        return set()


@lru_cache(maxsize=1)
def _get_lemmatizer() -> WordNetLemmatizer:
    return WordNetLemmatizer()


def preprocess_comment(comment: str) -> str:
    """Normalize, clean, and lemmatize a YouTube comment consistently with training."""
    if not isinstance(comment, str):
        return ""

    text = comment.lower().strip()
    text = re.sub(r"\n+", " ", text)

    for contraction, replacement in CONTRACTIONS.items():
        text = text.replace(contraction, replacement)

    text = re.sub(r"[^A-Za-z0-9\s!?.,]", "", text)

    stop_words = _get_stop_words()
    if stop_words:
        text = " ".join(word for word in text.split() if word not in stop_words)
    else:
        text = " ".join(text.split())

    lemmatizer = _get_lemmatizer()
    try:
        text = " ".join(lemmatizer.lemmatize(word) for word in text.split())
    except LookupError:
        pass

    return text


# ==========================================
# Model & Vectorizer Loading
# ==========================================


def _resolve_vectorizer_path(vectorizer_path: str) -> str:
    if os.path.exists(vectorizer_path):
        return vectorizer_path
    local_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(local_dir, "tfidf_vectorizer.pkl"),
        os.path.abspath(os.path.join(local_dir, "..", "tfidf_vectorizer.pkl")),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f"Vectorizer file not found: {vectorizer_path}")


def load_model_and_vectorizer(
    model_name: str,
    model_version: str,
    vectorizer_path: str,
):
    """Load the TF-IDF vectorizer and model from local artifact or MLflow registry."""
    resolved_vectorizer = _resolve_vectorizer_path(vectorizer_path)
    vectorizer = joblib.load(resolved_vectorizer)

    local_model_path = os.getenv("LOCAL_MODEL_PATH", "")
    if local_model_path and os.path.exists(local_model_path):
        model = joblib.load(local_model_path)
    else:
        import mlflow

        tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
        dagshub_user = os.getenv("DAGSHUB_USERNAME") or os.getenv("MLFLOW_TRACKING_USERNAME")
        dagshub_pat = os.getenv("DAGSHUB_PAT")
        repo_name = os.getenv("DAGSHUB_REPO_NAME", "yt-comment-sentiment-analysis")

        if dagshub_user and dagshub_pat:
            os.environ.setdefault("MLFLOW_TRACKING_USERNAME", dagshub_user)
            os.environ.setdefault("MLFLOW_TRACKING_PASSWORD", dagshub_pat)

        if not tracking_uri and dagshub_user:
            tracking_uri = f"https://dagshub.com/{dagshub_user}/{repo_name}.mlflow"

        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)

        model_uri = f"models:/{model_name}/{model_version}"
        model = mlflow.pyfunc.load_model(model_uri)

    print("========== MODEL DEBUG ==========")
    print("Python:", sys.version)
    print("Scikit-learn:", sklearn.__version__)
    print("Vectorizer vocabulary:", len(vectorizer.vocabulary_))
    print("=================================")

    return model, vectorizer


def _get_loaded_artifacts():
    model = getattr(app.state, "model", None)
    vectorizer = getattr(app.state, "vectorizer", None)
    if model is not None and vectorizer is not None:
        return model, vectorizer

    model_name = os.getenv("MLFLOW_MODEL_NAME", "yt_chrome_plugin_model")
    model_version = os.getenv("MLFLOW_MODEL_VERSION", "2")
    vectorizer_path = os.getenv("VECTORIZER_PATH", "./tfidf_vectorizer.pkl")
    model, vectorizer = load_model_and_vectorizer(model_name, model_version, vectorizer_path)
    app.state.model = model
    app.state.vectorizer = vectorizer
    return model, vectorizer


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    """Optionally warm model artifacts at startup when configured."""
    if os.getenv("SKIP_MODEL_LOAD", "").lower() not in {"1", "true", "yes"}:
        try:
            _get_loaded_artifacts()
        except Exception as exc:
            print(f"Deferred model loading (startup warning): {exc}")
    yield


# ==========================================
# FastAPI App & CORS
# ==========================================

app = FastAPI(title="YouTube Sentiment Analysis API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# Shared Prediction Helper
# ==========================================


def _predict_comments(comments: list[str]) -> list[str]:
    model, vectorizer = _get_loaded_artifacts()
    preprocessed_comments = [preprocess_comment(comment) for comment in comments]
    transformed_comments = vectorizer.transform(preprocessed_comments)
    predictions = model.predict(transformed_comments)
    if hasattr(predictions, "tolist"):
        predictions = predictions.tolist()
    return [str(pred) for pred in predictions]


# ==========================================
# Routes
# ==========================================


@app.get("/")
def home():
    return {"message": "Welcome to YouTube Sentiment Analysis API"}


@app.get("/health")
def health():
    model_loaded = getattr(app.state, "model", None) is not None
    vectorizer_loaded = getattr(app.state, "vectorizer", None) is not None
    return {
        "status": "ok",
        "model_loaded": model_loaded,
        "vectorizer_loaded": vectorizer_loaded,
    }


@app.post("/predict")
def predict(request: CommentRequest):
    comments = request.comments
    if not comments:
        raise HTTPException(status_code=400, detail="No comments provided")

    try:
        predictions = _predict_comments(comments)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Model artifacts unavailable: {exc}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    return [
        {"comment": comment, "sentiment": sentiment}
        for comment, sentiment in zip(comments, predictions)
    ]


@app.post("/predict_with_timestamps")
def predict_with_timestamps(request: CommentsWithTimestampRequest):
    comments_data = request.comments
    if not comments_data:
        raise HTTPException(status_code=400, detail="No comments provided")

    try:
        comments = [item.text for item in comments_data]
        timestamps = [item.timestamp for item in comments_data]
        predictions = _predict_comments(comments)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Model artifacts unavailable: {exc}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    return [
        {"comment": comment, "sentiment": sentiment, "timestamp": timestamp}
        for comment, sentiment, timestamp in zip(comments, predictions, timestamps)
    ]


@app.post("/generate_chart")
def generate_chart(request: SentimentCountsRequest):
    fig = None
    try:
        sentiment_counts = request.sentiment_counts
        if not sentiment_counts:
            raise HTTPException(status_code=400, detail="No sentiment counts provided")

        labels = ["Positive", "Neutral", "Negative"]
        sizes = [
            int(sentiment_counts.get("1", 0)),
            int(sentiment_counts.get("0", 0)),
            int(sentiment_counts.get("-1", 0)),
        ]

        if any(size < 0 for size in sizes):
            raise HTTPException(status_code=400, detail="Sentiment counts cannot be negative")

        if sum(sizes) == 0:
            raise HTTPException(status_code=400, detail="Sentiment counts sum to zero")

        colors = ["#36A2EB", "#C9CBCF", "#FF6384"]
        fig = plt.figure(figsize=(6, 6))
        plt.pie(
            sizes,
            labels=labels,
            colors=colors,
            autopct="%1.1f%%",
            startangle=140,
            textprops={"color": "white"},
        )
        plt.axis("equal")

        img_io = io.BytesIO()
        plt.savefig(img_io, format="PNG", transparent=True)
        img_io.seek(0)
        return StreamingResponse(img_io, media_type="image/png")

    except HTTPException:
        raise
    except Exception as exc:
        print(f"Error in /generate_chart: {exc}")
        raise HTTPException(status_code=500, detail=f"Chart generation failed: {exc}")
    finally:
        if fig is not None:
            plt.close(fig)


@app.post("/generate_wordcloud")
def generate_wordcloud(request: CommentRequest):
    try:
        comments = request.comments
        if not comments:
            raise HTTPException(status_code=400, detail="No comments provided")

        preprocessed_comments = [preprocess_comment(comment) for comment in comments]
        text = " ".join(preprocessed_comments)

        if not text.strip() or not re.search(r"[A-Za-z0-9]", text):
            raise HTTPException(
                status_code=400, detail="No valid text available after preprocessing"
            )

        try:
            wordcloud = WordCloud(
                width=800,
                height=400,
                background_color="black",
                colormap="Blues",
                stopwords=_get_stop_words(),
                collocations=False,
            ).generate(text)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"No valid words for word cloud: {exc}")

        img_io = io.BytesIO()
        wordcloud.to_image().save(img_io, format="PNG")
        img_io.seek(0)
        return StreamingResponse(img_io, media_type="image/png")

    except HTTPException:
        raise
    except Exception as exc:
        print(f"Error in /generate_wordcloud: {exc}")
        raise HTTPException(status_code=500, detail=f"Word cloud generation failed: {exc}")


@app.post("/generate_trend_graph")
def generate_trend_graph(request: SentimentDataRequest):
    fig = None
    try:
        sentiment_data = request.sentiment_data
        if not sentiment_data:
            raise HTTPException(status_code=400, detail="No sentiment data provided")

        df = pd.DataFrame([item.model_dump() for item in sentiment_data])
        try:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid timestamp format: {exc}")

        df.set_index("timestamp", inplace=True)
        df["sentiment"] = df["sentiment"].astype(int)

        sentiment_labels = {-1: "Negative", 0: "Neutral", 1: "Positive"}
        monthly_counts = df.resample("ME")["sentiment"].value_counts().unstack(fill_value=0)
        monthly_totals = monthly_counts.sum(axis=1)
        monthly_percentages = monthly_counts.T.div(monthly_totals).T * 100

        for sentiment_value in [-1, 0, 1]:
            if sentiment_value not in monthly_percentages.columns:
                monthly_percentages[sentiment_value] = 0

        monthly_percentages = monthly_percentages[[-1, 0, 1]]

        fig = plt.figure(figsize=(12, 6))
        colors = {-1: "red", 0: "gray", 1: "green"}
        for sentiment_value in [-1, 0, 1]:
            plt.plot(
                monthly_percentages.index,
                monthly_percentages[sentiment_value],
                marker="o",
                linestyle="-",
                label=sentiment_labels[sentiment_value],
                color=colors[sentiment_value],
            )

        plt.title("Monthly Sentiment Percentage Over Time")
        plt.xlabel("Month")
        plt.ylabel("Percentage of Comments (%)")
        plt.grid(True)
        plt.xticks(rotation=45)
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        plt.gca().xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=12))
        plt.legend()
        plt.tight_layout()

        img_io = io.BytesIO()
        plt.savefig(img_io, format="PNG")
        img_io.seek(0)
        return StreamingResponse(img_io, media_type="image/png")

    except HTTPException:
        raise
    except Exception as exc:
        print(f"Error in /generate_trend_graph: {exc}")
        raise HTTPException(status_code=500, detail=f"Trend graph generation failed: {exc}")
    finally:
        if fig is not None:
            plt.close(fig)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=5000)
