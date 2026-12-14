"""Fit an article-text baseline on the official human-only MM-Health split."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline


def score(labels, predictions):
    return {
        "macro_f1": f1_score(labels, predictions, average="macro"),
        "accuracy": accuracy_score(labels, predictions),
        "unreliable_f1": f1_score(labels, predictions, pos_label=0),
        "confusion_matrix_label_order_0_1": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def load(path):
    return {
        name: {split: [(row["text"]["original"], row["label"]) for row in rows]
               for split, rows in partitions.items()}
        for name, partitions in json.loads(path.read_bytes()).items()
    }


def text_model(c):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True),
        LogisticRegression(C=c, class_weight="balanced", max_iter=500, random_state=0),
    )


def source_holdout(sources, regularization):
    scores = {}
    for held_out, partitions in sources.items():
        train = [entry for name, group in sources.items() if name != held_out for entry in group["train"]]
        train_hashes = {fingerprint(text) for text, _ in train}
        test = [entry for entry in partitions["test"] if fingerprint(entry[0]) not in train_hashes]
        train_text, train_labels = zip(*train)
        test_text, test_labels = zip(*test)
        model = text_model(regularization)
        model.fit(train_text, train_labels)
        scores[held_out] = {"n": len(test), **score(test_labels, model.predict(test_text))}
    return scores


def fingerprint(text):
    words = re.findall(r"\w+", text.casefold())
    return hashlib.sha256(" ".join(words).encode()).digest()


def run(path, artifact=None):
    sources = load(path)
    partitions = {split: [row for group in sources.values() for row in group[split]]
                  for split in ("train", "val", "test")}
    token_hashes = {name: {fingerprint(text) for text, _ in entries}
                    for name, entries in partitions.items()}
    train_text, train_labels = zip(*partitions["train"])
    val_text, val_labels = zip(*partitions["val"])
    test_text, test_labels = zip(*partitions["test"])
    models = []
    for regularization in (0.1, 1.0, 10.0):
        model = text_model(regularization)
        model.fit(train_text, train_labels)
        val_metrics = score(val_labels, model.predict(val_text))
        models.append((val_metrics["macro_f1"], regularization, model))
    validation_f1, regularization, model = max(models, key=lambda value: value[0])
    if artifact:
        joblib.dump(model, artifact, compress=3)
    predictions = model.predict(test_text)
    seen = token_hashes["train"] | token_hashes["val"]
    new = np.array([fingerprint(text) not in seen for text in test_text])
    return {
        "experiment": "Human original text only, article-level labels, official split",
        "counts_by_label": {name: dict(Counter(label for _, label in entries))
                            for name, entries in partitions.items()},
        "exact_normalized_text_overlap": {
            f"{a}_{b}": len(token_hashes[a] & token_hashes[b])
            for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
        },
        "regularization_selected_on_validation": regularization,
        "validation_macro_f1": validation_f1,
        "test_majority": score(test_labels, np.full(len(test_labels), Counter(train_labels).most_common(1)[0][0])),
        "test_tfidf": score(test_labels, predictions),
        "test_new_text_count": int(new.sum()),
        "test_new_text_tfidf": score(np.asarray(test_labels)[new], predictions[new]),
        "source_holdout_fixed_c_1": source_holdout(sources, regularization=1),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", type=Path)
    p.add_argument("--artifact", type=Path)
    args = p.parse_args()
    print(json.dumps(run(args.split, args.artifact), indent=2))
