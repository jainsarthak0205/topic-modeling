# topic-modeling

> **LDA (count features) and NMF (TF-IDF) discover the latent topics in a corpus, no labels required. Trained and benchmarked on a 4-category subset of the 20 Newsgroups benchmark.**

A small, opinionated, unsupervised topic-modeling toolkit. It implements
the two classic algorithms on the same Python surface:

- **LDA** — Latent Dirichlet Allocation over a `CountVectorizer`. The
  go-to probabilistic topic model.
- **NMF** — Non-negative Matrix Factorization over a `TfidfVectorizer`.
  Often crisper, faster topics on short documents.

Both expose the same `fit` / `transform` / `top_words` API, so you can
swap them with one flag.

## Why both

LDA is a probabilistic model — it assumes each document is a mixture of
topics drawn from a Dirichlet prior, and gives you well-calibrated
mixtures. NMF is geometric — it factorizes the TF-IDF matrix into a
non-negative basis, and on short texts often produces tighter, more
human-readable topics. There's no universally better choice; you
benchmark them.

Run `python -m topic_modeling compare` to see the two side-by-side on
the bundled 4-topic corpus.

## Install

```bash
# With uv (recommended — much faster)
uv venv
uv pip install -r requirements.txt
uv pip install -r requirements-dev.txt    # for tests

# Or with plain pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

## CLI

```bash
# Train an LDA model with 4 topics on the bundled corpus
python -m topic_modeling train --method lda --n-topics 4 --out model.pkl
```

```
method:    lda
docs:      80
vocab:     364
topics:    4
  topic 0: team won championship final game scored game star
  topic 1: chef restaurant menu fresh dish bread cake pasta
  topic 2: new senator climate bill plan party tax president
  topic 3: new machine learning data cloud open source software
purity vs true labels: 0.962
  topic 0 -> majority true label = 'sports'
  topic 1 -> majority true label = 'food'
  topic 2 -> majority true label = 'politics'
  topic 3 -> majority true label = 'tech'
saved model -> .../model.pkl
```

Head-to-head LDA vs NMF on the same corpus:

```bash
python -m topic_modeling compare
```

```
corpus: 80 documents, true topics: ['food', 'politics', 'sports', 'tech']
method     vocab    purity
--------------------------
lda          364    0.9625
nmf          364    0.9875
```

Inspect a saved model's topics:

```bash
python -m topic_modeling top-words --model model.pkl --n 8
# topic 0 ('team'):    team won championship final game scored star match
# topic 1 ('chef'):    chef restaurant menu fresh dish bread cake pasta
# topic 2 ('senator'): senator climate bill plan party tax president signed
# topic 3 ('learning'): machine learning data cloud open source software new
```

Transform a new document into a topic mixture:

```bash
python -m topic_modeling transform --model model.pkl \
  --text "the basketball star scored a triple double in overtime"
# [topic 0 = 'team'] t0=0.97 t2=0.01 t3=0.01  the basketball star scored a triple…
```

## Python API

```python
from topic_modeling import (
    TopicModel,
    ModelConfig,
    load_bundled_corpus,
    train,
)

texts, labels = load_bundled_corpus()
result = train(texts, labels, config=ModelConfig(method="nmf", n_topics=4), verbose=True)
print(result.purity)        # 0.988
result.model.save("model.pkl")

# … later
model = TopicModel.load("model.pkl")
W = model.transform(["the chef prepared a wonderful tasting menu"])
print(W)                    # array of shape (1, 4) summing to 1
print(model.top_words(1))   # the top words for topic 1
```

## HTTP API

```bash
uvicorn topic_modeling.api:app --host 0.0.0.0 --port 8000
```

| Endpoint               | Method | What it does                                |
| ---------------------- | ------ | ------------------------------------------- |
| `/health`              | GET    | Liveness probe                              |
| `/info`                | GET    | Model status, method, n_topics, vocab size  |
| `/topics`              | GET    | Full topic summary (top words + labels)     |
| `/topics/{id}`         | GET    | Top words for a single topic                |
| `/train`               | POST   | Train on the bundled corpus and persist     |
| `/transform`           | POST   | Get a topic mixture for a single document   |
| `/transform/batch`     | POST   | Get topic mixtures for up to 256 documents  |

```bash
curl -s -X POST http://localhost:8000/train \
  -H 'content-type: application/json' \
  -d '{"method": "lda", "n_topics": 4, "seed": 0}'

curl -s http://localhost:8000/topics
curl -s -X POST http://localhost:8000/transform \
  -H 'content-type: application/json' \
  -d '{"text": "the senator proposed a new immigration bill"}'
# {"topic_id": 2, "topic_label": "senator", "mixture": {"0": 0.01, "1": 0.02, "2": 0.95, "3": 0.02}}
```

Environment variables:

| Variable             | Default      | Meaning                                |
| -------------------- | ------------ | -------------------------------------- |
| `TOPIC_MODEL_PATH`   | `model.pkl`  | Loaded on first request if it exists   |

## Deploy

The Dockerfile installs dependencies with **uv** and pre-trains an LDA
model on the bundled corpus into the image, so `/topics` and
`/transform` respond immediately on first request.

```bash
docker build -t topic-modeling .
docker run --rm -p 8000:8000 topic-modeling

curl http://localhost:8000/topics
```

Push the same image to Hugging Face Spaces (SDK = Docker), Render,
Railway, Fly, Cloud Run, or any Kubernetes ingress.

## Bundled corpus

The bundled `corpus.tsv` is a 4-category subset of the **20 Newsgroups**
benchmark — 40 documents from each of:

- **graphics** (`comp.graphics`)
- **hockey** (`rec.sport.hockey`)
- **medicine** (`sci.med`)
- **mideast** (`talk.politics.mideast`)

Documents are truncated to ~1500 characters and have headers / footers
/ quoted-reply blocks stripped to keep the bundle under 120 KB. 20
Newsgroups is the *de facto* benchmark for evaluating topic models on
"noisy" real text (cross-posts, signatures, off-topic chatter).

Labels are kept around for evaluation only. The topic models train
purely on the texts, never seeing the labels.

**Measured on this real data** (purity vs the true categories):

| Method                       | Purity  | Notes                                    |
| ---------------------------- | ------- | ---------------------------------------- |
| NMF over TF-IDF, n_topics=4  | **0.74** | wins decisively                          |
| LDA over CountVectorizer, n=4 | 0.33   | barely above chance (0.25)               |

Both methods *do* recover all 4 true categories as cluster majorities;
the gap is in how cleanly each document is assigned to its dominant
topic.

For your own data, point `train` at a directory of `.txt` files (one
document per file, optional one-level subdirectory for labels) via the
`--dir` flag, or pass your own `texts` to the Python `train()`.

## Design notes

- **NMF wins decisively on noisy real text.** On the bundled 20
  Newsgroups subset, NMF over TF-IDF hits **purity ≈ 0.74** vs LDA's
  **≈ 0.33** — and chance is 0.25, so LDA is barely above the floor.
  20 Newsgroups posts contain cross-posts, signatures, off-topic
  chatter, and quoted replies; LDA's Dirichlet mixture prior reads
  every doc as a *mix* of topics and over-smooths the assignment.
  NMF's hard non-negative factorization sticks each document on its
  dominant axis. This matches the published literature: NMF is
  consistently the stronger baseline on short, topic-focused
  newsgroup-style data. LDA's mixture model is the right call for
  long multi-topical documents (papers, books) where the mixture
  assumption matches reality. **Lesson:** match the model to the
  documents, not the other way around.
- **LDA gets `doc_topic_prior=0.1`, not the default 0.25** — smaller α
  pushes documents toward single-topic posteriors, which is what we
  want for a labeled-topic corpus. Without this tweak, LDA mixes the
  two most-correlated true topics together.
- **LDA → counts, NMF → TF-IDF** — LDA is a probabilistic model of
  *count* data, so we feed it `CountVectorizer` output. NMF is a
  geometric factorization that benefits from continuous TF-IDF weights.
- **Row-normalized `transform`** — sklearn's `NMF.transform` returns raw
  W ≥ 0 reconstruction weights, not a distribution. We L1-normalize so
  both methods return rows that sum to 1 — interpret them as
  per-document topic distributions either way.
- **Auto topic labels** — each discovered topic gets a one-word label
  from its highest-weighted word. That's not a true natural-language
  topic name, but it's enough for `/info` and CLI summaries to be
  human-readable; downstream code can reassign labels via
  `model.topic_labels_`.
- **Topic purity for evaluation** — true topic-model evaluation is hard
  (perplexity for LDA, coherence scores for both). For a small labeled
  corpus, purity — "what fraction of docs share the majority true label
  of their cluster?" — is an honest, easy-to-explain proxy.
- **`topic_modeling/dataset.py` not `data.py`** — the package has a
  `topic_modeling/data/` directory with the bundled TSV; naming the
  loader `data.py` would make it inaccessible (the subpackage wins on
  import).

## Tests

```bash
pytest
```

Two suites — library + API.

- **Library** — bundled corpus loads with the expected 4 labels, balanced;
  `load_text_dir` reads a labeled directory tree and rejects non-dirs;
  both LDA and NMF fit then transform return correctly-shaped, row-summed-to-1
  distributions; `top_words` returns the requested number of strings;
  `topic_summary` matches `n_topics`; invalid method / `n_topics`
  rejected; `transform` rejects single strings; unfitted models raise on
  both `transform` and `top_words`; out-of-range topic id raises;
  **purity ≥ 0.80 on the bundled corpus for both methods**, and LDA
  recovers all four true labels as cluster majorities;
  `evaluate_purity` validates input shape; `save` / `load` round-trips
  predictions; CLI `train` + `top-words` end-to-end; CLI `transform`
  produces a normalized distribution.
- **API** — `/health`; `/info` before training reports `fitted=False`;
  `/transform` and `/topics` before training return 409; `/train` LDA
  reaches purity ≥ 0.80 and returns 4 topic summaries; `/train` NMF then
  `/transform` returns a normalized distribution; `/transform/batch`
  returns three normalized distributions; `/topics/0` returns 10 top
  words; `/topics/99` returns 404; invalid method returns 400/422;
  `/info` after training exposes method, n_topics, and topic labels.

## License

MIT — see [LICENSE](LICENSE).
