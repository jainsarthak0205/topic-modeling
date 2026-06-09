"""FastAPI service for topic-modeling.

Endpoints:
  GET  /health             — liveness
  GET  /info               — model status + topic labels
  GET  /topics             — full topic summary (top words + auto labels)
  GET  /topics/{id}        — top words for one topic
  POST /train              — train on the bundled corpus
  POST /transform          — topic mixture for one document
  POST /transform/batch    — topic mixture for many documents
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from topic_modeling.dataset import load_bundled_corpus
from topic_modeling.model import ModelConfig, SUPPORTED_METHODS, TopicModel
from topic_modeling.training import train


DEFAULT_MODEL_PATH = os.environ.get("TOPIC_MODEL_PATH", "model.pkl")
MAX_BATCH = 256


# ---------- schemas ----------

class TrainRequest(BaseModel):
    method: str = Field("lda", description="lda or nmf")
    n_topics: int = Field(4, ge=2, le=50)
    seed: int = 0


class TrainResponse(BaseModel):
    method: str
    n_docs: int
    n_topics: int
    vocab_size: int
    purity: Optional[float] = None
    topics: List[dict]


class TransformRequest(BaseModel):
    text: str = Field(..., min_length=1)


class TransformBatchRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=MAX_BATCH)


class TransformItem(BaseModel):
    text: str
    topic_id: int
    topic_label: str
    mixture: dict


class TransformResponse(BaseModel):
    topic_id: int
    topic_label: str
    mixture: dict


class TransformBatchResponse(BaseModel):
    items: List[TransformItem]


class InfoResponse(BaseModel):
    fitted: bool
    model_path: str
    method: Optional[str] = None
    n_topics: Optional[int] = None
    vocab_size: Optional[int] = None
    topic_labels: Optional[List[str]] = None


class TopicSummaryResponse(BaseModel):
    topics: List[dict]


# ---------- state ----------

class _State:
    def __init__(self):
        self.model: Optional[TopicModel] = None
        self.model_path: str = DEFAULT_MODEL_PATH

    def ensure_loaded(self) -> TopicModel:
        if self.model is not None:
            return self.model
        p = Path(self.model_path)
        if p.exists():
            self.model = TopicModel.load(p)
            return self.model
        raise HTTPException(
            status_code=409,
            detail=(
                f"No model loaded. POST /train first, or set TOPIC_MODEL_PATH "
                f"to an existing file (looked at {p.resolve()})."
            ),
        )


state = _State()


# ---------- app ----------

app = FastAPI(
    title="topic-modeling",
    description="Unsupervised topic modeling — LDA and NMF.",
    version="0.1.0",
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info", response_model=InfoResponse)
def info():
    if state.model is None:
        p = Path(state.model_path)
        if p.exists():
            try:
                state.model = TopicModel.load(p)
            except Exception:
                pass
    if state.model is None:
        return InfoResponse(fitted=False, model_path=str(Path(state.model_path).resolve()))
    m = state.model
    return InfoResponse(
        fitted=True,
        model_path=str(Path(state.model_path).resolve()),
        method=m.config.method,
        n_topics=m.config.n_topics,
        vocab_size=m.vocab_size(),
        topic_labels=m.topic_labels_,
    )


@app.get("/topics", response_model=TopicSummaryResponse)
def topics():
    m = state.ensure_loaded()
    return TopicSummaryResponse(topics=m.topic_summary(n_words=10))


@app.get("/topics/{topic_id}")
def topic_top_words(topic_id: int, n: int = 10):
    m = state.ensure_loaded()
    if not 0 <= topic_id < m.config.n_topics:
        raise HTTPException(
            status_code=404,
            detail=f"topic_id must be in [0, {m.config.n_topics}), got {topic_id}",
        )
    return {
        "topic_id": topic_id,
        "label": m.topic_labels_[topic_id],
        "top_words": m.top_words(topic_id, n=n),
    }


@app.post("/train", response_model=TrainResponse)
def train_endpoint(req: TrainRequest):
    if req.method not in SUPPORTED_METHODS:
        raise HTTPException(
            status_code=400,
            detail=f"method must be one of {SUPPORTED_METHODS}",
        )
    texts, labels = load_bundled_corpus()
    cfg = ModelConfig(method=req.method, n_topics=req.n_topics, seed=req.seed)
    result = train(texts, labels, config=cfg)
    state.model = result.model
    try:
        result.model.save(state.model_path)
    except Exception:
        pass
    return TrainResponse(
        method=cfg.method,
        n_docs=result.n_docs,
        n_topics=cfg.n_topics,
        vocab_size=result.vocab_size,
        purity=result.purity,
        topics=result.summary,
    )


@app.post("/transform", response_model=TransformResponse)
def transform(req: TransformRequest):
    model = state.ensure_loaded()
    W = model.transform([req.text])[0]
    argmax = int(W.argmax())
    return TransformResponse(
        topic_id=argmax,
        topic_label=model.topic_labels_[argmax],
        mixture={str(i): float(p) for i, p in enumerate(W)},
    )


@app.post("/transform/batch", response_model=TransformBatchResponse)
def transform_batch(req: TransformBatchRequest):
    model = state.ensure_loaded()
    W = model.transform(req.texts)
    items = []
    for text, row in zip(req.texts, W):
        argmax = int(row.argmax())
        items.append(
            TransformItem(
                text=text,
                topic_id=argmax,
                topic_label=model.topic_labels_[argmax],
                mixture={str(i): float(p) for i, p in enumerate(row)},
            )
        )
    return TransformBatchResponse(items=items)
