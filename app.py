"""
app.py
FastAPI REST endpoint for the news NLP pipeline.

Usage:
    uvicorn app:app --reload

Endpoints:
    POST /analyze   – classify and summarize a news article
    GET  /health    – health check
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib

from utils.preprocess import clean_text, LABEL_MAP
from utils.summarizer  import extractive_summary

app = FastAPI(
    title="News NLP Pipeline",
    description="Classify and summarize news articles.",
    version="1.0.0",
)

# Load model once at startup
MODEL_PATH = "models/tfidf_logreg.joblib"
try:
    pipe = joblib.load(MODEL_PATH)
except FileNotFoundError:
    pipe = None
    print(f"Warning: model not found at {MODEL_PATH}. Run train.py first.")


# ── Schemas ───────────────────────────────────────────────────────────────────

class ArticleRequest(BaseModel):
    text: str
    n_summary_sentences: int = 3


class ArticleResponse(BaseModel):
    topic: str
    confidence: float
    summary: str


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": pipe is not None}


@app.post("/analyze", response_model=ArticleResponse)
def analyze(req: ArticleRequest):
    if pipe is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run train.py first.")

    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Article text must not be empty.")

    clean       = clean_text(req.text)
    class_index = int(pipe.predict([clean])[0])
    confidence  = float(pipe.predict_proba([clean])[0].max())
    summary     = extractive_summary(req.text, n_sentences=req.n_summary_sentences)

    return ArticleResponse(
        topic=LABEL_MAP[class_index],
        confidence=round(confidence, 4),
        summary=summary,
    )
