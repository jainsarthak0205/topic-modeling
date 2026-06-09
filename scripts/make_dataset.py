"""Generate the bundled 4-category 20 Newsgroups subset.

Picks 40 documents from each of 4 categories
(comp.graphics / rec.sport.hockey / sci.med / talk.politics.mideast),
truncates each to the first ~600 chars, and writes the bundled
`topic_modeling/data/corpus.tsv`.

Run this once to (re)generate the bundle. Tests don't run it — they
load the pre-built TSV.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import List, Tuple

from sklearn.datasets import fetch_20newsgroups


CATEGORIES = [
    "comp.graphics",
    "rec.sport.hockey",
    "sci.med",
    "talk.politics.mideast",
]
SHORT_LABELS = {
    "comp.graphics": "graphics",
    "rec.sport.hockey": "hockey",
    "sci.med": "medicine",
    "talk.politics.mideast": "mideast",
}
N_PER_CATEGORY = 40
MAX_CHARS = 1500


def _clean(text: str) -> str:
    # Drop excess whitespace and any tab characters (the bundle is TSV).
    text = text.replace("\t", " ").replace("\r", " ").replace("\n", " ")
    text = " ".join(text.split())
    return text[:MAX_CHARS]


def main():
    data = fetch_20newsgroups(
        subset="train",
        categories=CATEGORIES,
        remove=("headers", "footers", "quotes"),
        random_state=0,
    )
    rng = random.Random(0)

    # Bucket by category, shuffle, take N_PER_CATEGORY each.
    by_cat: dict = {c: [] for c in CATEGORIES}
    for text, tgt in zip(data.data, data.target):
        cat = data.target_names[tgt]
        cleaned = _clean(text)
        if len(cleaned) < 50:
            # Skip nearly-empty docs (mostly signature blocks).
            continue
        by_cat[cat].append(cleaned)

    rows: List[Tuple[str, str]] = []
    for cat in CATEGORIES:
        rng.shuffle(by_cat[cat])
        picked = by_cat[cat][:N_PER_CATEGORY]
        if len(picked) < N_PER_CATEGORY:
            raise SystemExit(
                f"only {len(picked)} valid docs in {cat}; need {N_PER_CATEGORY}"
            )
        for text in picked:
            rows.append((SHORT_LABELS[cat], text))

    rng.shuffle(rows)

    out_path = Path(__file__).resolve().parents[1] / "topic_modeling" / "data" / "corpus.tsv"
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["label", "text"])
        for lbl, text in rows:
            w.writerow([lbl, text])
    size_kb = out_path.stat().st_size / 1024
    print(f"wrote {len(rows)} rows ({size_kb:.1f} KB) -> {out_path}")
    print(f"per-label counts: {dict((c, sum(1 for r in rows if r[0]==c)) for c in SHORT_LABELS.values())}")


if __name__ == "__main__":
    main()
