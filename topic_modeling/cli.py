"""CLI for topic-modeling: train, transform, top-words, compare, info."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import numpy as np

from topic_modeling.dataset import load_bundled_corpus, load_text_dir
from topic_modeling.model import ModelConfig, SUPPORTED_METHODS, TopicModel
from topic_modeling.training import evaluate_purity, train


def _read_texts(texts_arg: str | None, file_arg: str | None) -> List[str]:
    if texts_arg is not None:
        return [texts_arg]
    if file_arg is not None:
        return [
            line.rstrip("\n")
            for line in Path(file_arg).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    return [line.rstrip("\n") for line in sys.stdin.read().splitlines() if line.strip()]


def _cmd_train(args: argparse.Namespace) -> int:
    if args.dir:
        texts, labels = load_text_dir(args.dir)
    else:
        texts, labels = load_bundled_corpus()
    cfg = ModelConfig(
        method=args.method,
        n_topics=args.n_topics,
        seed=args.seed,
    )
    result = train(texts, labels, config=cfg, verbose=True)
    out = Path(args.out)
    result.model.save(out)
    print(f"saved model -> {out.resolve()}")
    return 0


def _cmd_transform(args: argparse.Namespace) -> int:
    model = TopicModel.load(args.model)
    texts = _read_texts(args.text, args.file)
    if not texts:
        print("no input texts", file=sys.stderr)
        return 1
    W = model.transform(texts)
    out = []
    for t, row in zip(texts, W):
        argmax = int(np.argmax(row))
        out.append(
            {
                "text": t,
                "topic_id": argmax,
                "topic_label": model.topic_labels_[argmax],
                "mixture": {
                    str(i): float(p) for i, p in enumerate(row)
                },
            }
        )
    if args.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        for item in out:
            mix = " ".join(
                f"t{i}={p:.2f}" for i, p in sorted(
                    item["mixture"].items(), key=lambda kv: -float(kv[1])
                )[:3]
            )
            print(f"[topic {item['topic_id']} = {item['topic_label']!r}] {mix}  {item['text'][:60]}…")
    return 0


def _cmd_top_words(args: argparse.Namespace) -> int:
    model = TopicModel.load(args.model)
    if args.topic is not None:
        words = model.top_words(args.topic, n=args.n)
        if args.json:
            print(json.dumps({"topic": args.topic, "top_words": words}))
        else:
            print(f"topic {args.topic} ({model.topic_labels_[args.topic]!r}): {' '.join(words)}")
        return 0
    summary = model.topic_summary(n_words=args.n)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        for s in summary:
            print(f"topic {s['topic_id']} ({s['label']!r}): {' '.join(s['top_words'])}")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    model = TopicModel.load(args.model)
    print(f"model:       {args.model}")
    print(f"method:      {model.config.method}")
    print(f"n_topics:    {model.config.n_topics}")
    print(f"vocab size:  {model.vocab_size()}")
    print("topic labels:")
    for i, lbl in enumerate(model.topic_labels_):
        print(f"  {i}: {lbl}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    texts, labels = load_bundled_corpus()
    print(f"corpus: {len(texts)} documents, true topics: {sorted(set(labels))}")
    print(f"{'method':<8}{'vocab':>8}{'purity':>10}")
    print("-" * 26)
    for method in SUPPORTED_METHODS:
        cfg = ModelConfig(method=method, n_topics=args.n_topics, seed=args.seed)
        result = train(texts, labels, config=cfg, verbose=False)
        purity = result.purity if result.purity is not None else float("nan")
        print(f"{method:<8}{result.vocab_size:>8}{purity:>10.4f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="topic-modeling", description="Unsupervised topic modeling: LDA + NMF.")
    sub = p.add_subparsers(dest="cmd", required=True)

    tp = sub.add_parser("train", help="Train a topic model and save it")
    tp.add_argument("--method", choices=SUPPORTED_METHODS, default="lda")
    tp.add_argument("--n-topics", type=int, default=4)
    tp.add_argument("--dir", default=None, help="Directory of .txt files (else bundled corpus)")
    tp.add_argument("--seed", type=int, default=0)
    tp.add_argument("--out", default="model.pkl")
    tp.set_defaults(func=_cmd_train)

    rp = sub.add_parser("transform", help="Get the topic mixture for one or many docs")
    rp.add_argument("--model", required=True)
    grp = rp.add_mutually_exclusive_group()
    grp.add_argument("--text", default=None)
    grp.add_argument("--file", default=None, help="Text file, one document per line")
    rp.add_argument("--json", action="store_true")
    rp.set_defaults(func=_cmd_transform)

    wp = sub.add_parser("top-words", help="Show the top words per topic")
    wp.add_argument("--model", required=True)
    wp.add_argument("--topic", type=int, default=None, help="A single topic id (default: all)")
    wp.add_argument("--n", type=int, default=10)
    wp.add_argument("--json", action="store_true")
    wp.set_defaults(func=_cmd_top_words)

    ip = sub.add_parser("info", help="Inspect a saved model")
    ip.add_argument("--model", required=True)
    ip.set_defaults(func=_cmd_info)

    cp = sub.add_parser("compare", help="Head-to-head: LDA vs NMF purity on bundled corpus")
    cp.add_argument("--n-topics", type=int, default=4)
    cp.add_argument("--seed", type=int, default=0)
    cp.set_defaults(func=_cmd_compare)

    return p


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
