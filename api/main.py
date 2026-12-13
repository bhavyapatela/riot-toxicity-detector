from pathlib import Path
from typing import List, Optional
import io

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
TFIDF_PATH = MODELS_DIR / "tfidf.joblib"
CLF_PATH = MODELS_DIR / "baseline_lr.joblib"
EMB_MODEL_PATH = MODELS_DIR / "embeddings_lr.joblib"

app = FastAPI(title="Riot Toxicity Detector API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

tfidf = None
clf = None
embeddings_clf = None


@app.on_event("startup")
def load_models():
    global tfidf, clf, embeddings_clf
    if TFIDF_PATH.exists():
        tfidf = joblib.load(TFIDF_PATH)
    if CLF_PATH.exists():
        clf = joblib.load(CLF_PATH)
    if EMB_MODEL_PATH.exists():
        try:
            embeddings_clf = joblib.load(EMB_MODEL_PATH)
        except Exception:
            embeddings_clf = None


def predict_proba(texts: List[str]) -> np.ndarray:
    if embeddings_clf is not None:
        try:
            if (
                isinstance(embeddings_clf, dict)
                and "embedder" in embeddings_clf
                and "clf" in embeddings_clf
            ):
                emb_vecs = embeddings_clf["embedder"].encode(texts)
                return embeddings_clf["clf"].predict_proba(emb_vecs)[:, 1]
        except Exception:
            pass

    if tfidf is None or clf is None:
        raise HTTPException(
            status_code=500,
            detail="Model artifacts not found. Train baseline first.",
        )

    X = tfidf.transform(texts)
    return clf.predict_proba(X)[:, 1]


def get_toxicity_details(toxicity_score: int) -> dict:
    if toxicity_score <= 3:
        return {
            "label": "SAFE",
            "color": "#22c55e",
            "action": "NO ACTION",
            "suggestion": "No moderation needed",
        }
    elif toxicity_score <= 6:
        return {
            "label": "WARNING",
            "color": "#facc15",
            "action": "WARN USER",
            "suggestion": "Send a warning message to the user",
        }
    elif toxicity_score <= 8:
        return {
            "label": "TOXIC",
            "color": "#fb923c",
            "action": "MUTE",
            "suggestion": "Mute the user temporarily",
        }
    else:
        return {
            "label": "HIGHLY TOXIC",
            "color": "#ef4444",
            "action": "TEMPORARY BAN",
            "suggestion": "Temporarily ban the user",
        }


def explain_tokens(text: str):
    if tfidf is None or clf is None:
        return {"positive": [], "negative": []}

    try:
        feat_names = tfidf.get_feature_names_out()
        X = tfidf.transform([text])
        coefs = clf.coef_[0]
        xarr = X.toarray()[0]
        contributions = xarr * coefs

        top_pos_idx = np.argsort(-contributions)[:12]
        top_neg_idx = np.argsort(contributions)[:12]

        top_pos = [
            {"token": str(feat_names[i]), "weight": float(contributions[i])}
            for i in top_pos_idx
            if xarr[i] > 0 and contributions[i] > 0
        ]
        top_neg = [
            {"token": str(feat_names[i]), "weight": float(contributions[i])}
            for i in top_neg_idx
            if xarr[i] > 0 and contributions[i] < 0
        ]
        return {"positive": top_pos, "negative": top_neg}
    except Exception:
        return {"positive": [], "negative": []}


class PredictRequest(BaseModel):
    text: str
    threshold: float = 0.5


class TokenContribution(BaseModel):
    token: str
    weight: float


class PredictResponse(BaseModel):
    text: str
    probability: float
    toxicity_score: int
    is_toxic: bool
    label: str
    color: str
    action: str
    suggestion: str
    confidence: float
    tokens: dict


@app.get("/health")
def health():
    return {
        "status": "ok",
        "tfidf_loaded": tfidf is not None,
        "clf_loaded": clf is not None,
        "embeddings_loaded": embeddings_clf is not None,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    proba = float(predict_proba([text])[0])
    toxicity_score = int(round(proba * 10))
    details = get_toxicity_details(toxicity_score)
    confidence = float(max(proba, 1.0 - proba))
    tokens = explain_tokens(text)

    return PredictResponse(
        text=text,
        probability=proba,
        toxicity_score=toxicity_score,
        is_toxic=proba >= req.threshold,
        label=details["label"],
        color=details["color"],
        action=details["action"],
        suggestion=details["suggestion"],
        confidence=confidence,
        tokens=tokens,
    )


@app.post("/predict/batch")
async def predict_batch(
    file: UploadFile = File(...),
    threshold: float = Query(0.5, ge=0.0, le=1.0),
):
    if not file.filename or not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file.")

    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid CSV: {e}")

    if "comment_text" not in df.columns:
        raise HTTPException(
            status_code=400,
            detail="CSV must contain a 'comment_text' column.",
        )

    texts = df["comment_text"].fillna("").astype(str).tolist()
    probs = predict_proba(texts)

    results = []
    for text, p in zip(texts, probs):
        proba = float(p)
        score = int(round(proba * 10))
        details = get_toxicity_details(score)
        results.append(
            {
                "comment_text": text,
                "probability": round(proba, 4),
                "toxicity_score": score,
                "is_toxic": proba >= threshold,
                "label": details["label"],
                "action": details["action"],
                "color": details["color"],
            }
        )

    return {"count": len(results), "results": results}
