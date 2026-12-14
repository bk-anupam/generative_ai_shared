"""Train a fusion classifier on original MM-Health article text and images."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
import torch
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

from text_baseline import fingerprint, score

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
CANDIDATES = (0.01, 0.1, 1, 10, 100)


def text_vectors(rows, device, batch_size):
    path = ROOT / "models/modernbert"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    encoder = AutoModel.from_pretrained(path, local_files_only=True, attn_implementation="sdpa")
    encoder = encoder.eval().to(device)
    vectors = []
    with torch.inference_mode():
        for offset in range(0, len(rows), batch_size):
            texts = [row["text"]["original"] for row in rows[offset:offset + batch_size]]
            inputs = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            output = encoder(**inputs).last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1)
            vectors.append(((output * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)).cpu().numpy())
            if offset % (64 * batch_size) == 0:
                print(f"Text embeddings {offset + len(texts)}/{len(rows)}", flush=True)
    return normalize(np.concatenate(vectors))


def image_vectors(rows, device, batch_size):
    path = ROOT / "models/siglip2"
    processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True)
    encoder = model.vision_model.eval().to(device)
    sums = np.zeros((len(rows), model.config.vision_config.hidden_size), dtype=np.float32)
    del model
    totals = np.zeros(len(rows), dtype=np.int32)
    work = [(i, filename) for i, row in enumerate(rows)
            for filename in dict.fromkeys(row["image"]["original"][:2])]
    with ZipFile(ROOT / "data/human_data.zip") as archive, torch.inference_mode():
        for offset in range(0, len(work), batch_size):
            images = []
            indices = []
            for i, filename in work[offset:offset + batch_size]:
                try:
                    with Image.open(io.BytesIO(archive.read(filename))) as image:
                        images.append(image.convert("RGB"))
                except (KeyError, OSError, Image.DecompressionBombError):
                    continue
                indices.append(i)
            if images:
                inputs = processor(images=images, return_tensors="pt").to(device)
                output = encoder(**inputs).pooler_output.cpu().numpy()
                np.add.at(sums, indices, normalize(output))
                np.add.at(totals, indices, 1)
            if offset % (64 * batch_size) == 0:
                print(f"Image embeddings {offset + len(images)}/{len(work)}", flush=True)
    return normalize(sums), int((totals == 0).sum())


def fit(features, labels, train, validation, test, clean_test):
    choices = []
    for c in CANDIDATES:
        model = LogisticRegression(C=c, max_iter=1000, class_weight="balanced", random_state=0)
        model.fit(features[train], labels[train])
        validation_metrics = score(labels[validation], model.predict(features[validation]))
        choices.append((validation_metrics["macro_f1"], c, model))
    val_f1, c, winner = max(choices, key=lambda choice: choice[0])
    return winner, {
        "C": c,
        "validation_macro_f1": val_f1,
        "test": score(labels[test], winner.predict(features[test])),
        "test_novel_exact_text": score(labels[clean_test], winner.predict(features[clean_test])),
    }


def run(args):
    split_data = json.loads((ROOT / "data/train_test_splited_data.json").read_bytes())
    entries = {name: [dict(row, dataset_source=source) for source, group in split_data.items()
                      for row in group[name]][:args.limit] for name in SPLITS}
    rows = [row for group in entries.values() for row in group]
    labels = np.array([row["label"] for row in rows])
    train, val, test = np.split(np.arange(len(rows)),
                                [len(entries["train"]), len(entries["train"]) + len(entries["val"])])
    seen = {fingerprint(rows[i]["text"]["original"]) for i in np.r_[train, val]}
    clean_test = [i for i in test if fingerprint(rows[i]["text"]["original"]) not in seen]
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    language = text_vectors(rows, device, args.batch_size)
    vision, no_image = image_vectors(rows, device, args.batch_size)
    features = np.concatenate([language, vision], axis=1)
    result = {
        "experiment": "Frozen ModernBERT and SigLIP2, official human-only article splits, up to two images per article",
        "device": args.device,
        "sizes": {name: len(entries[name]) for name in SPLITS},
        "no_readable_image": no_image,
        "test_novel_exact_text_count": len(clean_test),
    }
    for name, data in (("text_only", language), ("image_only", vision), ("fusion", features)):
        winner, result[name] = fit(data, labels, train, val, test, clean_test)
        if args.artifact_dir is not None:
            args.artifact_dir.mkdir(parents=True, exist_ok=True)
            np.savez(args.artifact_dir / f"{name}.npz", weights=winner.coef_, bias=winner.intercept_, classes=winner.classes_)
        elif name == "fusion":
            np.savez(args.output.with_suffix(".npz"), weights=winner.coef_, bias=winner.intercept_,
                     classes=winner.classes_)

    if args.source_holdout:
        sources = np.array([row["dataset_source"] for row in rows])
        result["source_holdout"] = {}
        for source in sorted(set(sources)):
            other_train = train[sources[train] != source]
            other_val = val[sources[val] != source]
            source_test = test[sources[test] == source]
            hashes = {fingerprint(rows[i]["text"]["original"]) for i in other_train}
            novel = [i for i in source_test if fingerprint(rows[i]["text"]["original"]) not in hashes]
            _, metrics = fit(features, labels, other_train, other_val, source_test, novel)
            result["source_holdout"][source] = {"n": len(novel), **metrics["test_novel_exact_text"]}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--source-holdout", action="store_true")
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
