"""HTTP API tests for topic-modeling."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    model_path = tmp_path / "model.pkl"
    monkeypatch.setenv("TOPIC_MODEL_PATH", str(model_path))
    # drop any cached api module so the env var is picked up fresh
    sys.modules.pop("topic_modeling.api", None)
    from topic_modeling import api  # noqa: WPS433
    return TestClient(api.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_info_before_train(client):
    r = client.get("/info")
    assert r.status_code == 200
    assert r.json()["fitted"] is False


def test_transform_before_train_returns_409(client):
    r = client.post("/transform", json={"text": "hello world"})
    assert r.status_code == 409


def test_topics_before_train_returns_409(client):
    r = client.get("/topics")
    assert r.status_code == 409


def test_train_lda_then_topics(client):
    r = client.post("/train", json={"method": "lda", "n_topics": 4, "seed": 0})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["method"] == "lda"
    assert body["n_topics"] == 4
    # LDA on short docs is noisier than NMF — see README "Design notes".
    # On the 20 Newsgroups subset LDA purity sits ~0.33 (NMF wins
    # decisively at ~0.74). Both clear chance (0.25). See README.
    assert body["purity"] is not None and body["purity"] >= 0.30
    assert len(body["topics"]) == 4

    r = client.get("/topics")
    assert r.status_code == 200
    assert len(r.json()["topics"]) == 4


def test_train_nmf_then_transform_returns_distribution(client):
    r = client.post("/train", json={"method": "nmf", "n_topics": 4, "seed": 0})
    assert r.status_code == 200, r.text
    r = client.post(
        "/transform",
        json={"text": "the soccer team scored two goals in the championship final"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert "topic_id" in body and "topic_label" in body
    mixture = body["mixture"]
    assert abs(sum(mixture.values()) - 1.0) < 1e-6


def test_transform_batch(client):
    client.post("/train", json={"method": "lda", "n_topics": 4, "seed": 0})
    r = client.post(
        "/transform/batch",
        json={
            "texts": [
                "the basketball star scored a triple double",
                "the chef created a delicious dessert with fresh fruit",
                "the senator introduced a new climate bill",
            ]
        },
    )
    assert r.status_code == 200, r.text
    items = r.json()["items"]
    assert len(items) == 3
    for item in items:
        assert abs(sum(item["mixture"].values()) - 1.0) < 1e-6


def test_topic_top_words(client):
    client.post("/train", json={"method": "lda", "n_topics": 4, "seed": 0})
    r = client.get("/topics/0")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["topic_id"] == 0
    assert len(body["top_words"]) == 10


def test_topic_top_words_out_of_range(client):
    client.post("/train", json={"method": "lda", "n_topics": 4, "seed": 0})
    r = client.get("/topics/99")
    assert r.status_code == 404


def test_invalid_method_rejected(client):
    r = client.post("/train", json={"method": "kmeans", "n_topics": 4})
    # pydantic-side validation might still accept the string, then our
    # 400 inside the handler should fire
    assert r.status_code in (400, 422)


def test_info_after_train(client):
    client.post("/train", json={"method": "lda", "n_topics": 4, "seed": 0})
    r = client.get("/info")
    body = r.json()
    assert body["fitted"] is True
    assert body["method"] == "lda"
    assert body["n_topics"] == 4
    assert len(body["topic_labels"]) == 4
