"""Scoring service. Run with: uvicorn abuse_eval.api:app"""
from collections import deque
from functools import lru_cache

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .data import clean
from .monitor import psi
from .train import ARTIFACT

app = FastAPI(title="Abuse detection demo")
recent: deque[float] = deque(maxlen=5000)  # scores only, never the submitted text


class Post(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


@lru_cache
def bundle() -> dict:
    return joblib.load(ARTIFACT)


@app.post("/score")
def score(post: Post) -> dict:
    b = bundle()
    value = float(b["model"].predict_proba([clean(post.text)])[0, 1])
    recent.append(value)
    return {
        "score": round(value, 4),
        "send_to_human_review": value >= b["threshold"],
        "threshold": b["threshold"],
    }


@app.get("/drift")
def drift() -> dict:
    """Compare recent scores with validation scores. PSI above 0.2 is a common alert level."""
    if len(recent) < 200:
        return {"status": "not enough traffic", "n": len(recent)}
    value = psi(bundle()["reference_hist"], list(recent))
    return {"status": "alert" if value > 0.2 else "ok", "psi": round(value, 4), "n": len(recent)}
