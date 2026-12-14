"""Measure standalone supervised encoders and prompted vision-language models on MM-Health."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import runpy
from zipfile import ZipFile

import numpy as np
from PIL import Image
from sklearn.metrics import f1_score
import torch
from transformers import AutoModelForMultimodalLM, AutoModelForSequenceClassification, AutoProcessor, AutoTokenizer

from finetune_text import ROOT, dataset
from model_sweep import bootstrap
from text_baseline import fingerprint, score

REPORT = ROOT / "results/single-models"
TEXT_CANDIDATES = ("modernbert-tuned", "modernbert-large-tuned")
VISION_CANDIDATES = ("qwen35-2b", "qwen3-vl-2b")
TEXT_LIMIT = 4096
IMAGES = 5
IMAGE_BOUND = 224


def summarize(truth, pred, novel):
    metrics = {}
    for key, selector in (("test", slice(None)), ("test_novel_exact_text", novel)):
        actual, found = truth[selector], pred[selector]
        if np.all(found >= 0):
            metrics[key] = score(actual, found)
            continue
        by_class = f1_score(actual, found, labels=[0, 1], average=None, zero_division=0)
        metrics[key] = {
            "macro_f1": float(by_class.mean()), "unreliable_f1": float(by_class[0]),
            "accuracy": float((actual == found).mean()),
            "invalid": int((found < 0).sum()),
            "confusion_matrix_columns_0_1_invalid": [[int(((actual == i) & (found == j)).sum())
                                                      for j in (0, 1, -1)] for i in (0, 1)],
        }
    return metrics


def supervised(path, rows, size):
    history = json.loads((path / "training.json").read_text())
    selected = max(history, key=lambda row: row["validation_macro_f1"])
    threshold = selected["threshold"]
    a = path.name
    # Keep the original recorded base-model prediction protocol for the prior sweep.
    if a == "modernbert-tuned":
        sweep = ROOT / "results/model-sweep"
        saved = json.loads((sweep / "comparison.json").read_text())["models"]["Fine-tuned ModernBERT"]
        threshold = saved["threshold"]
        selected = {**selected, "threshold": threshold, "validation_macro_f1": saved["validation_macro_f1"]}
        with np.load(sweep / "held-out-predictions.npz", allow_pickle=False) as predictions:
            expected = np.array([row["label"] for row in rows])
            if not np.array_equal(predictions["y"], expected):
                raise RuntimeError("Recorded base-model predictions are on a different partition.")
            return predictions["Fine-tuned ModernBERT"] >= threshold, {"selected": selected, "max_text_tokens": 256}
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, attn_implementation="sdpa", dtype=torch.bfloat16).eval().cuda()
    outputs = []
    with torch.inference_mode():
        for offset in range(0, len(rows), size):
            inputs = tokenizer([r["text"]["original"] for r in rows[offset:offset + size]],
                               max_length=256, truncation=True, padding=True, return_tensors="pt").to("cuda")
            probs = model(**inputs).logits.float().softmax(dim=-1)[:, 1].cpu().numpy()
            outputs.append(probs)
    return np.concatenate(outputs) >= threshold, {"selected": selected, "max_text_tokens": 256}


def input_images(row, archive, available):
    images = []
    for name in row["image"]["original"]:
        if name not in available:
            continue
        try:
            with Image.open(io.BytesIO(archive.read(name))) as image:
                rgb = image.convert("RGB")
                rgb.thumbnail((IMAGE_BOUND, IMAGE_BOUND))
                images.append(rgb)
        except (OSError, Image.DecompressionBombError):
            continue
        if len(images) == IMAGES:
            break
    return images


def decode_label(decoded):
    labels = set(re.findall(r"(?<![\w])(?:real_information|misinformation)(?![\w])", decoded.lower()))
    return {"real_information": 1, "misinformation": 0}.get(next(iter(labels))) if len(labels) == 1 else -1



def generate_labels(model, processor, prompts, images_by_article, device):
    tokenizer = processor.tokenizer
    inputs = None
    try:
        inputs = processor(text=prompts, images=[im for group in images_by_article for im in group] or None,
                           padding=True, return_tensors="pt").to(device)
        sequences = model.generate(**inputs, max_new_tokens=12, do_sample=False,
                                   pad_token_id=tokenizer.pad_token_id)
        return tokenizer.batch_decode(sequences[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    except torch.cuda.OutOfMemoryError:
        if len(prompts) == 1:
            raise
    del inputs
    torch.cuda.empty_cache()
    middle = len(prompts) // 2
    print(f"Retrying {len(prompts)} prompts in smaller batches for GPU memory.", flush=True)
    return (generate_labels(model, processor, prompts[:middle], images_by_article[:middle], device)
            + generate_labels(model, processor, prompts[middle:], images_by_article[middle:], device))

def prompt_vlm(path, rows, size, limit, device="cuda"):
    templates = runpy.run_path(str(ROOT / "upstream/src/llms/prompts/task1_prompt.py"))
    instruction = templates["TASK1_TEXT_IMAGE_FOR_NOT_OPENAI_V3"]
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"
    model = AutoModelForMultimodalLM.from_pretrained(
        path, local_files_only=True, attn_implementation="sdpa", dtype=torch.bfloat16).eval().to(device)
    totals = np.full(len(rows), -1, dtype=np.int16)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]["original"]))
    truncation = []
    found_images = 0

    with ZipFile(ROOT / "data/human_data.zip") as archive, torch.inference_mode():
        available = set(archive.namelist())
        for offset in range(0, len(order), size):
            selected = order[offset:offset + size]
            prompts, batch_images = [], []
            for i in selected:
                article = rows[i]["text"]["original"]
                ids = tokenizer.encode(article, add_special_tokens=False, verbose=False)
                if len(ids) > limit:
                    article = tokenizer.decode(ids[:limit], skip_special_tokens=True)
                    truncation.append(i)
                images = input_images(rows[i], archive, available)
                found_images += bool(images)
                message = [{"role": "user", "content": [
                    {"type": "text", "text": instruction.format(article_content=article)},
                    *({"type": "image"} for _ in images)
                ]}]
                prompts.append(processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True,
                                                             enable_thinking=False))
                batch_images.append(images)
            decoded = generate_labels(model, processor, prompts, batch_images, device)
            totals[selected] = [decode_label(text) for text in decoded]
            if offset % (16 * size) == 0:
                print(f"{path.name}: {min(offset+size,len(rows))}/{len(rows)}, "
                      f"{int((totals[order[:offset+size]] < 0).sum())} invalid. Example: {decoded[0]!r}", flush=True)
    return totals, {
        "protocol": "Zero-shot, upstream non-OpenAI Task 1 text-and-image prompt",
        "image_max_side": IMAGE_BOUND, "max_images": IMAGES, "articles_with_images": found_images,
        "max_text_tokens": limit, "truncated_articles": len(truncation), "invalid_predictions": int((totals < 0).sum()),
        "max_new_tokens": 12, "generation": "greedy",
    }


def run(name, batch_size, limit):
    torch.set_num_threads(6)
    splits = dataset()
    path = ROOT / "models" / name
    rows = splits["test"]
    truth = np.array([row["label"] for row in rows])
    known = {fingerprint(row["text"]["original"]) for split in ("train", "val") for row in splits[split]}
    novel = np.array([fingerprint(row["text"]["original"]) not in known for row in rows])
    if name in TEXT_CANDIDATES:
        pred, config = supervised(path, rows, batch_size)
        protocol = "Supervised standalone text classifier"
    else:
        pred, config = prompt_vlm(path, rows, batch_size, limit)
        protocol = "Standalone multimodal zero-shot"
    REPORT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "data/train_test_splited_data.json").open("rb") as manifest:
        digest = hashlib.file_digest(manifest, "sha256").hexdigest()
    report = {"name": name, "protocol": protocol, "partition_sha256": digest, "test_count": len(rows),
              "novel_test_count": int(novel.sum()), "device": torch.cuda.get_device_name(),
              "settings": config, **summarize(truth, pred, novel)}
    if name in TEXT_CANDIDATES:
        sweep = ROOT / "results/model-sweep"
        benchmark = json.loads((sweep / "comparison.json").read_text())
        deployed = benchmark["selected_multimodal_on_validation"]
        with np.load(sweep / "held-out-predictions.npz", allow_pickle=False) as previous:
            if not np.array_equal(previous["y"], truth):
                raise RuntimeError("TF-IDF baseline predictions use another partition.")
            baseline = previous["Original TF-IDF baseline"] >= .5
            ensemble = previous[deployed] >= benchmark["models"][deployed]["threshold"]
        report["paired_vs_deployed_ensemble"] = {
            "against": deployed,
            "macro_f1_delta": report["test"]["macro_f1"] - score(truth, ensemble)["macro_f1"],
            "paired_bootstrap_95": bootstrap(truth, pred, ensemble),
        }
        report["paired_vs_tfidf"] = {
            "macro_f1_delta": report["test"]["macro_f1"] - score(truth, baseline)["macro_f1"],
            "paired_bootstrap_95": bootstrap(truth, pred, baseline),
        }
    np.savez_compressed(REPORT / f"{name}-predictions.npz", labels=truth, predictions=pred)
    destination = REPORT / f"{name}.json"
    pending = destination.with_suffix(".tmp")
    pending.write_text(json.dumps(report, indent=2) + "\n")
    pending.replace(destination)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=(*TEXT_CANDIDATES, *VISION_CANDIDATES))
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--text-limit", type=int, default=TEXT_LIMIT)
    args = parser.parse_args()
    run(args.name, args.batch_size, args.text_limit)
