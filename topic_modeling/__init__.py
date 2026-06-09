"""Unsupervised topic modeling — LDA and NMF on a small bundled corpus."""

from topic_modeling.dataset import (
    load_bundled_corpus,
    load_text_dir,
)
from topic_modeling.model import (
    TopicModel,
    ModelConfig,
    SUPPORTED_METHODS,
)
from topic_modeling.training import train, evaluate_purity, TrainResult

__all__ = [
    "load_bundled_corpus",
    "load_text_dir",
    "TopicModel",
    "ModelConfig",
    "SUPPORTED_METHODS",
    "train",
    "evaluate_purity",
    "TrainResult",
]
