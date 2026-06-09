"""Bundled corpus loaders for topic-modeling.

Named `dataset.py` (not `data.py`) so it doesn't collide with the
`topic_modeling/data/` package directory.
"""
from __future__ import annotations

import csv
import importlib.resources as resources
from pathlib import Path
from typing import List, Optional, Tuple


def _read_tsv(path: Path | str) -> Tuple[List[str], List[str]]:
    texts: List[str] = []
    labels: List[str] = []
    p = Path(path)
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames is None or "label" not in reader.fieldnames or "text" not in reader.fieldnames:
            raise ValueError(
                f"TSV at {p} must have columns 'label' and 'text', found {reader.fieldnames}"
            )
        for row in reader:
            label = (row["label"] or "").strip().lower()
            text = (row["text"] or "").strip()
            if not text:
                continue
            labels.append(label)
            texts.append(text)
    if not texts:
        raise ValueError(f"TSV at {p} contains no rows")
    return texts, labels


def load_bundled_corpus() -> Tuple[List[str], List[str]]:
    """Load the bundled 4-topic corpus. Returns (texts, true_labels).

    Note: labels are NOT used for training — topic modeling is unsupervised.
    They are kept around so callers can score topic purity for sanity.
    """
    with resources.as_file(
        resources.files("topic_modeling.data").joinpath("corpus.tsv")
    ) as p:
        return _read_tsv(p)


def load_text_dir(directory: Path | str) -> Tuple[List[str], List[str]]:
    """Load every .txt file under `directory` (recursively).

    The relative path's first folder component is treated as the (optional)
    label, mirroring the sklearn `load_files` convention.
    """
    root = Path(directory)
    if not root.is_dir():
        raise ValueError(f"{root} is not a directory")
    texts: List[str] = []
    labels: List[str] = []
    for p in sorted(root.rglob("*.txt")):
        text = p.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        rel = p.relative_to(root)
        label = rel.parts[0] if len(rel.parts) > 1 else ""
        texts.append(text)
        labels.append(label)
    if not texts:
        raise ValueError(f"No non-empty .txt files under {root}")
    return texts, labels


def label_counts(labels: List[str]) -> dict:
    out: dict = {}
    for l in labels:
        out[l] = out.get(l, 0) + 1
    return dict(sorted(out.items()))
