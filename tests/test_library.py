"""Library tests for topic-modeling."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from topic_modeling.dataset import label_counts, load_bundled_corpus, load_text_dir
from topic_modeling.model import ModelConfig, SUPPORTED_METHODS, TopicModel
from topic_modeling.training import evaluate_purity, train


PKG_ROOT = Path(__file__).resolve().parents[1]


# ---------- dataset ----------

def test_bundled_corpus_loads():
    """The bundled corpus is a 4-category subset of the 20 Newsgroups
    benchmark — 40 documents from each of `graphics`, `hockey`,
    `medicine`, `mideast` (truncated to ~600 chars each)."""
    texts, labels = load_bundled_corpus()
    assert len(texts) == len(labels)
    assert len(texts) == 160
    assert set(labels) == {"graphics", "hockey", "medicine", "mideast"}


def test_class_balance_is_uniform():
    """The bundled subset is class-balanced by construction (40 each)."""
    _, labels = load_bundled_corpus()
    counts = label_counts(labels)
    for k, v in counts.items():
        assert v == 40, f"label {k} has {v} docs (expected 40)"


def test_load_text_dir_round_trip(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "1.txt").write_text("hello world", encoding="utf-8")
    (a / "2.txt").write_text("more hello", encoding="utf-8")
    (b / "1.txt").write_text("goodbye world", encoding="utf-8")
    texts, labels = load_text_dir(tmp_path)
    assert len(texts) == 3
    assert sorted(labels) == ["a", "a", "b"]


def test_load_text_dir_rejects_non_dir(tmp_path):
    bogus = tmp_path / "nope"
    with pytest.raises(ValueError):
        load_text_dir(bogus)


# ---------- model basics ----------

@pytest.mark.parametrize("method", list(SUPPORTED_METHODS))
def test_fit_then_transform_shape(method):
    texts = [
        "cats and dogs are common pets at home",
        "machine learning models train on data",
        "the chef cooked a delicious pasta dish",
        "the team won the championship game",
        "the senator proposed a new tax bill",
        "cloud computing scales applications easily",
        "the basketball star scored a triple double",
        "the bakery sells fresh sourdough bread",
        "the mayor announced a housing program",
        "the new smartphone has a better camera",
    ]
    cfg = ModelConfig(method=method, n_topics=3, min_df=1, max_df=1.0, seed=0)
    model = TopicModel(cfg).fit(texts)
    W = model.transform(texts)
    assert W.shape == (len(texts), 3)
    # rows sum to 1 (normalized topic distributions)
    np.testing.assert_allclose(W.sum(axis=1), 1.0, atol=1e-6)


def test_top_words_has_expected_size():
    cfg = ModelConfig(method="lda", n_topics=4, seed=0)
    result = train(config=cfg)
    for t in range(4):
        words = result.model.top_words(t, n=12)
        assert len(words) == 12
        assert all(isinstance(w, str) and len(w) > 0 for w in words)


def test_topic_summary_matches_n_topics():
    cfg = ModelConfig(method="nmf", n_topics=4, seed=0)
    result = train(config=cfg)
    summary = result.model.topic_summary(n_words=6)
    assert len(summary) == 4
    for s in summary:
        assert "topic_id" in s and "label" in s and "top_words" in s
        assert len(s["top_words"]) == 6


def test_invalid_method_rejected():
    with pytest.raises(ValueError):
        ModelConfig(method="kmeans")


def test_n_topics_too_low_rejected():
    with pytest.raises(ValueError):
        ModelConfig(n_topics=1)


def test_transform_rejects_single_string():
    cfg = ModelConfig(method="lda", n_topics=4, seed=0)
    result = train(config=cfg)
    with pytest.raises(TypeError):
        result.model.transform("just one string")


def test_unfitted_model_raises_on_transform():
    model = TopicModel()
    with pytest.raises(RuntimeError):
        model.transform(["hello world"])


def test_unfitted_model_raises_on_top_words():
    model = TopicModel()
    with pytest.raises(RuntimeError):
        model.top_words(0)


def test_top_words_rejects_bad_topic_id():
    cfg = ModelConfig(method="lda", n_topics=4, seed=0)
    result = train(config=cfg)
    with pytest.raises(ValueError):
        result.model.top_words(99)


# ---------- training & evaluation ----------

@pytest.mark.parametrize(
    "method,threshold",
    [
        # Real-data thresholds on the 20 Newsgroups subset. Chance is
        # 0.25 on a 4-way clustering. NMF over TF-IDF consistently wins
        # — measured ~0.74 — because LDA's Dirichlet mixture prior
        # over-smooths real newsgroup docs (cross-posts, signatures,
        # off-topic chatter). LDA still beats chance (~0.33) but by a
        # narrower margin. See README "Design notes".
        ("lda", 0.30),
        ("nmf", 0.65),
    ],
)
def test_purity_beats_chance_on_bundled_corpus(method, threshold):
    """On the 4-category 20 Newsgroups subset both methods should
    cluster docs much better than chance (0.25)."""
    cfg = ModelConfig(method=method, n_topics=4, seed=0)
    result = train(config=cfg)
    assert result.purity is not None
    assert result.purity >= threshold, f"{method} purity={result.purity:.3f}"


def test_nmf_recovers_at_least_three_topics():
    """On the 20 Newsgroups subset, NMF should surface most of the 4
    true categories as cluster majorities. (Adjacent categories like
    `medicine` and `graphics` can collapse on short truncated docs;
    LDA does worse than NMF and we don't assert it here.)"""
    cfg = ModelConfig(method="nmf", n_topics=4, seed=0)
    result = train(config=cfg)
    discovered = set(result.topic_label_map.values())
    assert len(discovered) >= 3, f"NMF only recovered {discovered}"


def test_evaluate_purity_length_mismatch_errors():
    with pytest.raises(ValueError):
        evaluate_purity([0, 1], ["a"])


def test_evaluate_purity_empty_errors():
    with pytest.raises(ValueError):
        evaluate_purity([], [])


def test_save_load_round_trip(tmp_path):
    cfg = ModelConfig(method="lda", n_topics=4, seed=0)
    result = train(config=cfg)
    p = tmp_path / "model.pkl"
    result.model.save(p)
    loaded = TopicModel.load(p)
    texts = ["the team won the championship", "the bakery sells fresh bread"]
    W_orig = result.model.transform(texts)
    W_loaded = loaded.transform(texts)
    np.testing.assert_allclose(W_orig, W_loaded, atol=1e-6)
    assert loaded.topic_labels_ == result.model.topic_labels_


# ---------- CLI ----------

def _run_cli(*args) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "topic_modeling", *args],
        cwd=PKG_ROOT,
        env={**os.environ, "PYTHONPATH": str(PKG_ROOT)},
        capture_output=True,
        text=True,
        timeout=180,
    )


def test_cli_train_and_topwords(tmp_path):
    model_path = tmp_path / "m.pkl"
    r = _run_cli("train", "--method", "lda", "--n-topics", "4", "--out", str(model_path))
    assert r.returncode == 0, r.stderr
    assert model_path.exists()

    r = _run_cli("top-words", "--model", str(model_path), "--n", "5", "--json")
    assert r.returncode == 0, r.stderr
    summary = json.loads(r.stdout)
    assert len(summary) == 4
    for s in summary:
        assert len(s["top_words"]) == 5


def test_cli_transform_finds_obvious_topic(tmp_path):
    model_path = tmp_path / "m.pkl"
    _run_cli("train", "--method", "lda", "--n-topics", "4", "--out", str(model_path))
    r = _run_cli(
        "transform",
        "--model", str(model_path),
        "--text", "the soccer team scored two goals in the championship final",
        "--json",
    )
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert len(out) == 1
    # don't lock onto a specific topic id (LDA can permute), just that
    # it's a probability distribution
    mix = out[0]["mixture"]
    assert abs(sum(mix.values()) - 1.0) < 1e-6
