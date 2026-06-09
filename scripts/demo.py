"""End-to-end demo: train LDA + NMF, show topics, transform new docs."""
from __future__ import annotations

from topic_modeling import ModelConfig, TopicModel, load_bundled_corpus, train


def main():
    texts, labels = load_bundled_corpus()
    print(f"corpus: {len(texts)} documents, true topics: {sorted(set(labels))}\n")

    for method in ("lda", "nmf"):
        print(f"--- {method.upper()} ---")
        cfg = ModelConfig(method=method, n_topics=4, seed=0)
        result = train(texts, labels, config=cfg, verbose=False)
        for s in result.summary:
            words = " ".join(s["top_words"][:8])
            print(f"  topic {s['topic_id']}: {words}")
        print(f"  purity: {result.purity:.3f}")
        for t in sorted(result.topic_label_map):
            print(f"    topic {t} -> {result.topic_label_map[t]!r}")
        print()

        examples = [
            "the basketball star scored a triple double",
            "the chef prepared a tasting menu with fresh ingredients",
            "the senator proposed a new climate bill",
            "the new smartphone uses an advanced neural processor",
        ]
        W = result.model.transform(examples)
        for text, row in zip(examples, W):
            top = int(row.argmax())
            print(f"  [topic {top}] p={row[top]:.2f}  {text}")
        print()


if __name__ == "__main__":
    main()
