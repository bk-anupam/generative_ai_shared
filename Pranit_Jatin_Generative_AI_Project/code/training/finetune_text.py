"""Supervised ModernBERT training using only the official train and validation partitions."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
SEED = 42


def dataset():
    raw = json.loads((ROOT / "data/train_test_splited_data.json").read_bytes())
    return {split: [dict(row, source_dataset=source) for source, group in raw.items()
                    for row in group[split]] for split in SPLITS}


def thresholds(labels, probabilities):
    return max(
        ((float(f1_score(labels, probabilities >= threshold, average="macro", zero_division=0)), float(threshold))
         for threshold in np.linspace(.25, .75, 21)),
        key=lambda element: (element[0], -abs(element[1] - .5)),
    )


def batches(tokenizer, rows, indices, size):
    for begin in range(0, len(indices), size):
        selected = [rows[index] for index in indices[begin:begin + size]]
        inputs = tokenizer([row["text"]["original"] for row in selected], return_tensors="pt",
                           max_length=256, truncation=True, padding=True, pad_to_multiple_of=8)
        yield inputs.to("cuda"), torch.tensor([row["label"] for row in selected], device="cuda")


def train(output, epochs, batch_size, path):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(SEED)
    generator = random.Random(SEED)
    rows = dataset()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, num_labels=2, attn_implementation="sdpa", local_files_only=True).cuda()
    model.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=.01, fused=True)
    weights = np.bincount([row["label"] for row in rows["train"]])
    class_weight = torch.tensor((weights.sum() / (2 * weights)) ** .5, device="cuda", dtype=torch.float32)
    steps = epochs * ((len(rows["train"]) + batch_size - 1) // batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=2e-5, total_steps=steps, pct_start=.1)
    best = -1.0
    history = []
    for epoch in range(epochs):
        indices = list(range(len(rows["train"])))
        generator.shuffle(indices)
        model.train()
        for i, (inputs, labels) in enumerate(batches(tokenizer, rows["train"], indices, batch_size)):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**inputs).logits
                loss = torch.nn.functional.cross_entropy(logits.float(), labels, weight=class_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            if i % 100 == 0:
                print(f"Epoch {epoch + 1}/{epochs} step {i} loss {float(loss.detach()):.4f}", flush=True)
        model.eval()
        values = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for inputs, labels in batches(tokenizer, rows["val"], range(len(rows["val"])), batch_size):
                probs = model(**inputs).logits.float().softmax(dim=-1)[:, 1]
                values.extend(probs.cpu().tolist())
        f1, threshold = thresholds([row["label"] for row in rows["val"]], np.array(values))
        history.append({"epoch": epoch + 1, "validation_macro_f1": f1, "threshold": threshold})
        print(history[-1], flush=True)
        if f1 > best:
            best = f1
            model.save_pretrained(output)
            tokenizer.save_pretrained(output)
    (output / "training.json").write_text(json.dumps(history, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, default=ROOT / "models/modernbert-tuned")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/modernbert")
    args = parser.parse_args()
    train(args.output, args.epochs, args.batch_size, args.checkpoint)
