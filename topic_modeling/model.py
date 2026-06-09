"""TopicModel — LDA or NMF over a sklearn TF/TF-IDF vectorizer."""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


SUPPORTED_METHODS = ("lda", "nmf")


@dataclass
class ModelConfig:
    """Hyperparameters for TopicModel.

    Convention:
      - LDA expects raw counts → `CountVectorizer`
      - NMF expects TF-IDF     → `TfidfVectorizer`

    `n_topics` is how many topics we ask the model to find. The bundled
    corpus has 4 latent topics; we default to 4 so demos look clean.
    """

    method: str = "lda"
    n_topics: int = 4
    max_features: int = 2000
    min_df: int = 2
    max_df: float = 0.95
    ngram_min: int = 1
    ngram_max: int = 1
    stop_words: Optional[str] = "english"
    # LDA-specific
    lda_max_iter: int = 100
    lda_learning_method: str = "batch"
    # Smaller doc_topic_prior makes documents more single-topic, which
    # matches a labeled corpus where each doc is genuinely one topic.
    lda_doc_topic_prior: Optional[float] = 0.1
    lda_topic_word_prior: Optional[float] = 0.01
    # NMF-specific
    nmf_max_iter: int = 400
    nmf_init: str = "nndsvda"
    seed: int = 0

    def __post_init__(self):
        if self.method not in SUPPORTED_METHODS:
            raise ValueError(
                f"method must be one of {SUPPORTED_METHODS}, got {self.method!r}"
            )
        if self.n_topics < 2:
            raise ValueError("n_topics must be >= 2")


class TopicModel:
    """Unsupervised topic model with a unified API across LDA and NMF.

    Workflow:
        model.fit(texts)
        model.transform(new_texts)            -> (n_docs, n_topics) probabilities
        model.top_words(topic_idx, n=10)      -> list of str
        model.label_topics(...)               -> assigns a one-word label per topic
                                                 from the top word
        model.save(path) / TopicModel.load(p) -> pickle persistence

    Note that we always L1-normalize NMF's `transform` output so callers can
    treat both methods' rows as topic *distributions* over a document.
    """

    def __init__(self, config: Optional[ModelConfig] = None):
        self.config = config or ModelConfig()
        self.vectorizer = None
        self.model = None
        self.feature_names_: List[str] = []
        self.topic_labels_: List[str] = []

    # ---- building blocks ---------------------------------------------

    def _build_vectorizer(self):
        c = self.config
        if c.method == "lda":
            return CountVectorizer(
                max_features=c.max_features,
                min_df=c.min_df,
                max_df=c.max_df,
                ngram_range=(c.ngram_min, c.ngram_max),
                stop_words=c.stop_words,
                lowercase=True,
                strip_accents="unicode",
            )
        # nmf -> tf-idf
        return TfidfVectorizer(
            max_features=c.max_features,
            min_df=c.min_df,
            max_df=c.max_df,
            ngram_range=(c.ngram_min, c.ngram_max),
            stop_words=c.stop_words,
            lowercase=True,
            strip_accents="unicode",
            sublinear_tf=True,
        )

    def _build_estimator(self):
        c = self.config
        if c.method == "lda":
            return LatentDirichletAllocation(
                n_components=c.n_topics,
                max_iter=c.lda_max_iter,
                learning_method=c.lda_learning_method,
                doc_topic_prior=c.lda_doc_topic_prior,
                topic_word_prior=c.lda_topic_word_prior,
                random_state=c.seed,
            )
        # nmf
        return NMF(
            n_components=c.n_topics,
            init=c.nmf_init,
            max_iter=c.nmf_max_iter,
            random_state=c.seed,
        )

    # ---- fit / transform ---------------------------------------------

    def fit(self, texts: Sequence[str]) -> "TopicModel":
        if not texts:
            raise ValueError("Cannot fit on empty corpus")
        if len(texts) < 2:
            raise ValueError("Need at least 2 documents to fit a topic model")
        self.vectorizer = self._build_vectorizer()
        X = self.vectorizer.fit_transform(list(texts))
        if X.shape[1] == 0:
            raise ValueError(
                "Vocabulary is empty after vectorization. "
                "Try lowering min_df or removing stop_words."
            )
        self.model = self._build_estimator()
        self.model.fit(X)
        self.feature_names_ = list(self.vectorizer.get_feature_names_out())
        self.topic_labels_ = self._auto_label_topics()
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        """Return an (n_docs, n_topics) array of topic mixtures.

        Rows are normalized so they sum to 1 (interpret as a probability
        distribution over topics).
        """
        self._require_fitted()
        if isinstance(texts, str):
            raise TypeError("transform expects an iterable of strings")
        X = self.vectorizer.transform(list(texts))
        W = self.model.transform(X)
        # L1-normalize so each row is a proper distribution
        row_sums = W.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return W / row_sums

    def predict_topic(self, texts: Sequence[str]) -> List[int]:
        """Return the argmax topic id per input."""
        W = self.transform(texts)
        return [int(i) for i in np.argmax(W, axis=1)]

    # ---- introspection -----------------------------------------------

    def top_words(self, topic_idx: int, n: int = 10) -> List[str]:
        self._require_fitted()
        if not 0 <= topic_idx < self.config.n_topics:
            raise ValueError(
                f"topic_idx must be in [0, {self.config.n_topics}), got {topic_idx}"
            )
        comp = self.model.components_[topic_idx]
        top = np.argsort(comp)[::-1][:n]
        return [self.feature_names_[i] for i in top]

    def all_top_words(self, n: int = 10) -> List[List[str]]:
        return [self.top_words(t, n) for t in range(self.config.n_topics)]

    def _auto_label_topics(self) -> List[str]:
        """Default topic labels are the highest-weighted word per topic."""
        out = []
        for t in range(self.config.n_topics):
            words = self.top_words(t, n=1)
            out.append(words[0] if words else f"topic_{t}")
        return out

    def topic_summary(self, n_words: int = 8) -> List[dict]:
        return [
            {
                "topic_id": t,
                "label": self.topic_labels_[t],
                "top_words": self.top_words(t, n=n_words),
            }
            for t in range(self.config.n_topics)
        ]

    # ---- persistence -------------------------------------------------

    def save(self, path: Path | str) -> None:
        self._require_fitted()
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "config": self.config,
                    "vectorizer": self.vectorizer,
                    "model": self.model,
                    "feature_names_": self.feature_names_,
                    "topic_labels_": self.topic_labels_,
                },
                f,
            )

    @classmethod
    def load(cls, path: Path | str) -> "TopicModel":
        with open(path, "rb") as f:
            blob = pickle.load(f)
        m = cls(blob["config"])
        m.vectorizer = blob["vectorizer"]
        m.model = blob["model"]
        m.feature_names_ = blob["feature_names_"]
        m.topic_labels_ = blob["topic_labels_"]
        return m

    # ---- helpers ----------------------------------------------------

    def _require_fitted(self):
        if self.model is None or self.vectorizer is None:
            raise RuntimeError("Model is not fitted yet. Call fit(...) first.")

    def vocab_size(self) -> int:
        if self.vectorizer is None or not hasattr(self.vectorizer, "vocabulary_"):
            return 0
        return len(self.vectorizer.vocabulary_)
