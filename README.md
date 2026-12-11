# YouTube Comment Sentiment Analysis — Backend & MLOps Pipeline

An end-to-end Machine Learning and MLOps service for analyzing YouTube comments and classifying sentiment as **Positive (`1`)**, **Neutral (`0`)**, or **Negative (`-1`)**.

The repository includes the full pipeline: data ingestion, text preprocessing, TF-IDF + LightGBM training, DVC pipeline orchestration, MLflow/DagsHub experiment tracking & model registry, FastAPI inference & visualization endpoints, automated pytest suite, Docker containerization, and GitHub Actions CI/CD.

## Live Deployment (Render)

- **Live API:** [https://yt-analysis-zo39.onrender.com](https://yt-analysis-zo39.onrender.com)
- **Swagger UI Docs:** [https://yt-analysis-zo39.onrender.com/docs](https://yt-analysis-zo39.onrender.com/docs)
- **Health Check:** [https://yt-analysis-zo39.onrender.com/health](https://yt-analysis-zo39.onrender.com/health)

---

## Core Capabilities

- **Sentiment Classification (`POST /predict`)**: Cleans comments (contraction expansion, negation-preserving stopword filtering, lemmatization), vectorizes via TF-IDF (`1–3` n-grams), and predicts sentiment labels (`-1`, `0`, `1`).
- **Timestamped Predictions (`POST /predict_with_timestamps`)**: Returns sentiment predictions paired with original comment timestamps.
- **Sentiment Pie Chart (`POST /generate_chart`)**: Generates a transparent PNG distribution chart from sentiment counts.
- **Monthly Trend Graph (`POST /generate_trend_graph`)**: Resamples timestamped predictions into monthly sentiment percentage trends (PNG).
- **Word Cloud (`POST /generate_wordcloud`)**: Renders a PNG word cloud from preprocessed comment text.
- **Health Check (`GET /`, `GET /health`)**: Service metadata and artifact readiness status.

---

## Project Structure

```text
├── .github/workflows/cicd.yaml   # CI tests + gated DVC/MLflow/Docker CD workflow
├── fast_api/
│   ├── app.py                    # FastAPI application & preprocessing/inference API
│   └── requirements.txt          # Minimal serving dependencies
├── notebooks/                    # Experimentation & hyperparameter tuning notebooks
├── scripts/                      # MLflow registry validation, promotion & live API checks
├── src/
│   ├── data/                     # Data ingestion & preprocessing stages
│   └── models/                   # LightGBM training, evaluation & MLflow registration
├── tests/                        # Offline unit & FastAPI integration tests
├── Dockerfile                    # Container build for FastAPI service
├── dvc.yaml / dvc.lock           # Reproducible DVC pipeline stages
├── params.yaml                   # Pipeline & model hyperparameters
└── .env.example                  # Environment variable template
```

---

## Quickstart (Local Setup & Testing)

### 1. Create a virtual environment & install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r fast_api/requirements.txt pytest httpx
python -m nltk.downloader stopwords wordnet
```

### 2. Configure environment variables

```bash
cp .env.example .env
# Fill in DAGSHUB_PAT and DAGSHUB_USERNAME if connecting to remote MLflow/DagsHub.
# Or set LOCAL_MODEL_PATH and VECTORIZER_PATH to serve local .pkl artifacts offline.
```

### 3. Run the automated test suite

```bash
pytest -v
```

### 4. Run the FastAPI server locally

```bash
uvicorn fast_api.app:app --host 0.0.0.0 --port 5000 --reload
```

Interactive Swagger docs are available at `http://localhost:5000/docs`.

### Example Request (`POST /predict`)

```json
{
  "comments": [
    "This video is amazing!",
    "The explanation was confusing.",
    "This is okay."
  ]
}
```

### Example Response

```json
[
  { "comment": "This video is amazing!", "sentiment": "1" },
  { "comment": "The explanation was confusing.", "sentiment": "-1" },
  { "comment": "This is okay.", "sentiment": "0" }
]
```

---

## MLOps Pipeline (DVC + MLflow + CI/CD)

Reproduce the training and evaluation pipeline:

```bash
dvc repro
dvc push
```

- **CI (`unit-and-api-tests`)**: Runs `pytest -v` on every push and pull request with zero external secrets required.
- **CD (`model-deployment`)**: When repository secrets (`DAGSHUB_PAT`, `DAGSHUB_ACCESS_KEY`, `DAGSHUB_SECRET_KEY`, `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`) are configured, runs `dvc repro`, validates the staging model, promotes it to Production in MLflow, and builds/pushes the Docker image.

---

## Docker

Build the image locally using the custom [Dockerfile](Dockerfile):

```bash
docker build -t yt-analysis .
```

Run the container locally:

```bash
docker run --rm -p 5001:5000 -e SKIP_MODEL_LOAD=1 yt-analysis
```

To push to your own Docker Hub repository via GitHub Actions, set `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` in your repository secrets (`<DOCKERHUB_USERNAME>/yt-analysis:latest`).

---

## Tech Stack

- **ML / NLP:** Python, Scikit-learn, LightGBM, TF-IDF, NLTK, Pandas, NumPy
- **MLOps:** DVC, MLflow, DagsHub, GitHub Actions
- **Serving & Visualization:** FastAPI, Uvicorn, Pydantic, Matplotlib, WordCloud
- **Testing & Packaging:** Pytest, Docker

---

## Developer

- **[Saif Alam](https://github.com/Saif7033)** — [LinkedIn](https://www.linkedin.com/in/saifalam7033) | [GitHub](https://github.com/Saif7033)
