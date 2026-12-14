"""Compare locked supervised configurations on MM-Health Task 1 (human-origin inputs)."""
import argparse
from collections import OrderedDict
import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
from PIL import Image
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
import torch
from transformers import AutoImageProcessor, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from finetune_text import ROOT, SPLITS, dataset, thresholds
from text_baseline import fingerprint, score

MAX_IMAGES = 5
MAX_TOKENS = 256
C_GRID = (.1, 1, 10, 100)
TEXT_MODELS = ("modernbert", "gte", "qwen-embedding")
IMAGE_MODELS = ("siglip2", "dinov2")
NAMES = {"modernbert": "ModernBERT", "gte": "GTE ModernBERT",
         "qwen-embedding": "Qwen3 Embedding", "siglip2": "SigLIP2", "dinov2": "DINOv2"}
MIXES = (.25, .5, .75)


def text_embeddings(rows, name, batch):
    path = ROOT / "models" / name
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tuned = name == "modernbert-tuned"
    loader = AutoModelForSequenceClassification if tuned else AutoModel
    model = loader.from_pretrained(path, local_files_only=True, attn_implementation="sdpa", dtype=torch.bfloat16)
    model = model.eval().cuda()
    vectors, probabilities = [], []
    with torch.inference_mode():
        for offset in range(0, len(rows), batch):
            inputs = tokenizer([r["text"]["original"] for r in rows[offset:offset + batch]],
                               max_length=MAX_TOKENS, truncation=True, padding=True, return_tensors="pt").to("cuda")
            if tuned:
                probabilities.append(model(**inputs).logits.float().softmax(dim=-1)[:, 1].cpu().numpy())
                output = model.base_model(**inputs).last_hidden_state
            else:
                output = model(**inputs).last_hidden_state
            mask = inputs.attention_mask
            if name == "gte":
                vector = output[:, 0]
            elif name == "qwen-embedding":
                position = mask.sum(dim=1) - 1
                if tokenizer.padding_side == "left":
                    position = torch.full_like(position, mask.shape[1] - 1)
                vector = output[torch.arange(len(output), device="cuda"), position]
            else:
                vector = (output.float() * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
            vectors.append(vector.float().cpu().numpy())
            if offset % (64 * batch) == 0:
                print(f"{name}: text {min(offset + batch, len(rows))}/{len(rows)}", flush=True)
    return {"vectors": normalize(np.concatenate(vectors)),
            "probabilities": np.concatenate(probabilities) if tuned else np.empty(0)}


def image_embeddings(rows, name, batch):
    path = ROOT / "models" / name
    processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)
    full_model = AutoModel.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16)
    has_pool = name == "siglip2"
    encoder = (full_model.vision_model if has_pool else full_model).eval().cuda()
    size = encoder.config.hidden_size if not has_pool else full_model.config.vision_config.hidden_size
    del full_model
    sums = np.zeros((len(rows), size), dtype=np.float32)
    counts = np.zeros(len(rows), dtype=np.int32)
    with ZipFile(ROOT / "data/human_data.zip") as archive, torch.inference_mode():
        available = set(archive.namelist())
        placements = {}
        for i, row in enumerate(rows):
            names = (n for n in dict.fromkeys(row["image"]["original"]) if n in available)
            for j, filename in enumerate(names):
                if j == MAX_IMAGES:
                    break
                placements.setdefault(filename, []).append(i)
        paths = list(placements)
        for offset in range(0, len(paths), batch):
            images, readers = [], []
            for filename in paths[offset:offset + batch]:
                try:
                    with Image.open(io.BytesIO(archive.read(filename))) as image:
                        images.append(image.convert("RGB"))
                except (OSError, Image.DecompressionBombError):
                    continue
                readers.append(placements[filename])
            if images:
                inputs = processor(images=images, return_tensors="pt").to("cuda")
                inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
                output = encoder(**inputs)
                representations = output.pooler_output if has_pool else output.last_hidden_state[:, 0]
                for indices, vector in zip(readers, normalize(representations.float().cpu().numpy())):
                    sums[indices] += vector
                    counts[indices] += 1
            if offset % (64 * batch) == 0:
                print(f"{name}: images {min(offset + batch, len(paths))}/{len(paths)}", flush=True)
    return {"vectors": normalize(sums), "missing_image_groups": np.array((counts == 0).sum())}


def cached(rows, name, output, split_hash, batch):
    cache = output / "features"
    cache.mkdir(parents=True, exist_ok=True)
    weights = ROOT / "models" / name / "model.safetensors"
    checkpoint = weights.stat()
    cache_key = hashlib.sha256(f"sweep1:{split_hash}:{name}:{checkpoint.st_size}:{checkpoint.st_mtime_ns}".encode()).hexdigest()[:16]
    path = cache / f"{name}-{cache_key}.npz"
    if not path.exists():
        features = image_embeddings(rows, name, batch) if name in IMAGE_MODELS else text_embeddings(rows, name, batch)
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, **features)
        os.replace(temp, path)
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def probability_fit(features, labels, train, val):
    choices = []
    for c in C_GRID:
        model = LogisticRegression(C=c, max_iter=700, class_weight="balanced", random_state=42)
        model.fit(features[train], labels[train])
        probs = model.predict_proba(features[val])[:, 1]
        f1, threshold = thresholds(labels[val], probs)
        choices.append((f1, -abs(threshold - .5), -c, threshold, model))
    f1, _, neg_c, threshold, model = max(choices, key=lambda row: row[:3])
    return model.predict_proba(features)[:, 1], f1, threshold, {"C": -neg_c}, model


def bootstrap(labels, left, right, repetitions=3000):
    rng = np.random.default_rng(42)
    selectors = np.concatenate([rng.choice(group, (repetitions, len(group)), replace=True)
                                for group in [np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)]], axis=1)

    def f1(preds):
        truth = labels[selectors]
        pred = preds[selectors]
        tp = ((truth == 1) & (pred == 1)).sum(axis=1)
        tn = ((truth == 0) & (pred == 0)).sum(axis=1)
        errors = (truth != pred).sum(axis=1)
        return (tp / (2 * tp + errors) + tn / (2 * tn + errors))

    return np.quantile(f1(left) - f1(right), [0.025, 0.975]).tolist()


def run(output, feature_only):
    torch.set_num_threads(6)
    splits = dataset()
    rows = [row for name in SPLITS for row in splits[name]]
    labels = np.array([row["label"] for row in rows])
    train, val, test = np.split(np.arange(len(rows)), [len(splits["train"]), len(splits["train"]) + len(splits["val"])])
    texts = [row["text"]["original"] for row in rows]
    fingerprints = [fingerprint(text) for text in texts]
    seen = {fingerprints[i] for i in np.r_[train, val]}
    novel = [i for i in test if fingerprints[i] not in seen]
    split_hash = hashlib.file_digest((ROOT / "data/train_test_splited_data.json").open("rb"), "sha256").hexdigest()
    names = (*TEXT_MODELS, *IMAGE_MODELS) if feature_only else (*TEXT_MODELS, *IMAGE_MODELS, "modernbert-tuned")
    features = {name: cached(rows, name, output, split_hash, 32 if name != "qwen-embedding" else 24)
                for name in names}
    if feature_only:
        return

    configurations = OrderedDict()
    heads = {}
    def fit_candidate(name, matrix, components):
        probs, f1, threshold, config, model = probability_fit(matrix, labels, train, val)
        configurations[name] = (probs, f1, threshold, {**config, "components": components})
        heads[name] = model
        print(f"{name}: validation {f1:.4f}", flush=True)

    dense = {name: row["vectors"] for name, row in features.items()}
    for name in names:
        fit_candidate(NAMES.get(name, "Fine-tuned ModernBERT embeddings"), dense[name], [name])
    tuned_probs = features["modernbert-tuned"]["probabilities"]
    f1, threshold = thresholds(labels[val], tuned_probs[val])
    configurations["Fine-tuned ModernBERT"] = (tuned_probs, f1, threshold, {"components": ["modernbert-tuned-head"]})
    for name in (*TEXT_MODELS, "modernbert-tuned"):
        for vision in IMAGE_MODELS:
            readable = NAMES.get(name, "Fine-tuned ModernBERT") + " + " + NAMES[vision]
            fit_candidate(readable, np.column_stack([dense[name], dense[vision]]), [name, vision])
    fit_candidate("All semantic encoders", np.column_stack([dense[name] for name in names]), list(names))

    vectorizers = []
    matrices = []
    for analyzer, span, maximum in (("word", (1, 2), 120000), ("char", (3, 5), 140000)):
        vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=span, sublinear_tf=True, min_df=2, max_features=maximum,
                                    dtype=np.float32)
        vectorizer.fit([texts[i] for i in train])
        matrices.append(vectorizer.transform(texts))
        vectorizers.append(vectorizer)
    lexical = sparse.hstack(matrices, format="csr")
    fit_candidate("Word + character TF-IDF", lexical, ["word-tfidf", "char-tfidf"])
    baseline = joblib.load(ROOT / "models/tfidf.joblib")
    baseline_probs = baseline.predict_proba(texts)[:, 1]
    baseline_validation = score(labels[val], baseline_probs[val] >= .5)["macro_f1"]

    # Blend families are fixed before test scoring. Pick proportions and thresholds on validation only.
    dense_fusions = [name for name, (_, _, _, cfg) in configurations.items()
                     if set(cfg["components"]) & set(IMAGE_MODELS) and len(cfg["components"]) > 1]
    semantic = configurations["Fine-tuned ModernBERT"][0]
    lexical_probs = configurations["Word + character TF-IDF"][0]
    for left_name, left in (("TF-IDF + Fine-tuned ModernBERT", (lexical_probs, semantic)),):
        trials = []
        for weight in MIXES:
            probs = weight * left[0] + (1 - weight) * left[1]
            f1, threshold = thresholds(labels[val], probs[val])
            trials.append((f1, weight, threshold, probs))
        f1, weight, threshold, probs = max(trials, key=lambda row: row[0])
        configurations[left_name] = (probs, f1, threshold, {"lexical_weight": weight, "components": [
            "Word + character TF-IDF", "Fine-tuned ModernBERT"]})

    strong_text = configurations["TF-IDF + Fine-tuned ModernBERT"][0]
    for candidate in dense_fusions:
        raw = configurations[candidate][0]
        trials = []
        for weight in (.1, .25, .4, .55):
            probs = (1 - weight) * strong_text + weight * raw
            f1, threshold = thresholds(labels[val], probs[val])
            trials.append((f1, weight, threshold, probs))
        f1, weight, threshold, probs = max(trials, key=lambda row: row[0])
        configurations[f"Text ensemble + {candidate}"] = (
            probs, f1, threshold, {"dense_weight": weight, "components": ["TF-IDF + Fine-tuned ModernBERT", candidate]})

    winner = max(configurations, key=lambda name: configurations[name][1])
    has_image = set(dense_fusions) | {f"Text ensemble + {candidate}" for candidate in dense_fusions}
    multimodal = max(has_image, key=lambda name: (configurations[name][1], name))
    configurations["Original TF-IDF baseline"] = (baseline_probs, baseline_validation, .5, {"components": ["saved baseline"]})

    def result(entry, indices):
        return score(labels[indices], entry[0][indices] >= entry[2])

    report = {
        "task": "MM-Health Task 1 reliability, original human content, supervised comparison",
        "partition_sha256": split_hash,
        "sizes": {key: len(value) for key, value in splits.items()},
        "max_images": MAX_IMAGES, "max_neural_tokens": MAX_TOKENS,
        "missing_image_groups": {name: int(features[name]["missing_image_groups"]) for name in IMAGE_MODELS},
        "device": torch.cuda.get_device_name(), "feature_dtype": "bfloat16",
        "selected_on_validation": winner, "selected_multimodal_on_validation": multimodal,
        "novel_exact_text_count": len(novel),
        "paired_delta": {},
        "models": {name: {"validation_macro_f1": entry[1], "threshold": entry[2], "configuration": entry[3],
                          "test": result(entry, test), "test_novel_exact_text": result(entry, novel)}
                   for name, entry in configurations.items()},
    }
    for selected in dict.fromkeys([winner, multimodal]):
        entry = configurations[selected]
        scores = report["models"][selected]["test"]["macro_f1"]
        report["paired_delta"][selected] = {
            "against": "Original TF-IDF baseline",
            "macro_f1_delta": scores - report["models"]["Original TF-IDF baseline"]["test"]["macro_f1"],
            "paired_bootstrap_95": bootstrap(labels[test], entry[0][test] >= entry[2], baseline_probs[test] >= .5),
        }

    (output / "models").mkdir(exist_ok=True)
    joblib.dump({"heads": heads, "vectorizers": vectorizers}, output / "models/supervised-heads.joblib", compress=3)
    np.savez_compressed(output / "held-out-predictions.npz", y=labels[test],
                        **{name: entry[0][test] for name, entry in configurations.items()})
    temporary = output / "comparison.tmp"
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(output / "comparison.json")
    print(f"Selected {winner} and multimodal {multimodal}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/model-sweep")
    parser.add_argument("--features-only", action="store_true")
    args = parser.parse_args()
    run(args.output, args.features_only)
