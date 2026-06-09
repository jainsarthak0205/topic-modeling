"""Training entry point + unsupervised-friendly evaluation."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from topic_modeling.dataset import load_bundled_corpus
from topic_modeling.model import ModelConfig, TopicModel


@dataclass
class TrainResult:
    model: TopicModel
    summary: List[dict] = field(default_factory=list)
    purity: Optional[float] = None
    topic_label_map: Dict[int, str] = field(default_factory=dict)
    n_docs: int = 0
    vocab_size: int = 0


def evaluate_purity(
    topic_assignments: Sequence[int],
    true_labels: Sequence[str],
) -> Tuple[float, Dict[int, str]]:
    """Topic purity: fraction of docs whose true label matches the most
    common true label of their assigned topic.

    Returns (purity, topic -> majority_true_label).

    `0.25` is chance on the bundled 4-topic corpus; LDA/NMF should land
    much higher (typically `> 0.85`) on these clean topics.
    """
    if len(topic_assignments) != len(true_labels):
        raise ValueError("topic_assignments and true_labels length mismatch")
    if not topic_assignments:
        raise ValueError("no documents to score")

    # majority true label per cluster
    by_topic: Dict[int, List[str]] = {}
    for t, l in zip(topic_assignments, true_labels):
        by_topic.setdefault(int(t), []).append(l)

    majority: Dict[int, str] = {}
    for t, labels in by_topic.items():
        majority[t] = Counter(labels).most_common(1)[0][0]

    correct = sum(
        1 for t, l in zip(topic_assignments, true_labels)
        if majority[int(t)] == l
    )
    return correct / len(true_labels), majority


def train(
    texts: Optional[Sequence[str]] = None,
    true_labels: Optional[Sequence[str]] = None,
    *,
    config: Optional[ModelConfig] = None,
    verbose: bool = False,
) -> TrainResult:
    """Train a topic model. If texts is None, uses the bundled corpus."""
    if texts is None:
        bundled_texts, bundled_labels = load_bundled_corpus()
        texts = bundled_texts
        if true_labels is None:
            true_labels = bundled_labels

    cfg = config or ModelConfig()
    model = TopicModel(cfg).fit(list(texts))

    summary = model.topic_summary(n_words=8)

    purity = None
    label_map: Dict[int, str] = {}
    if true_labels is not None and any(true_labels):
        topic_ids = model.predict_topic(list(texts))
        purity, label_map = evaluate_purity(topic_ids, list(true_labels))

    if verbose:
        print(f"method:    {cfg.method}")
        print(f"docs:      {len(texts)}")
        print(f"vocab:     {model.vocab_size()}")
        print(f"topics:    {cfg.n_topics}")
        for s in summary:
            words = " ".join(s["top_words"][:8])
            print(f"  topic {s['topic_id']}: {words}")
        if purity is not None:
            print(f"purity vs true labels: {purity:.3f}")
            for t in sorted(label_map):
                print(f"  topic {t} -> majority true label = {label_map[t]!r}")

    return TrainResult(
        model=model,
        summary=summary,
        purity=purity,
        topic_label_map=label_map,
        n_docs=len(texts),
        vocab_size=model.vocab_size(),
    )
