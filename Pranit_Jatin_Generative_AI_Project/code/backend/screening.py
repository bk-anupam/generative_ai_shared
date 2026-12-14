"""Serve the validated multimodal screening configuration from the RTX sweep."""
from functools import lru_cache
import json

import joblib
import numpy as np
from scipy import sparse
import torch
from transformers import AutoImageProcessor, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from .models import LOCK, MODELS, ROOT, unit

REPORT = ROOT / "results/model-sweep/comparison.json"
VISION = {"siglip2", "dinov2"}


@lru_cache(maxsize=1)
def trained_heads():
    return joblib.load(REPORT.parent / "models/supervised-heads.joblib")


@lru_cache(maxsize=6)
def encoders(name):
    path = MODELS / name
    if name in VISION:
        processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)
        model = AutoModel.from_pretrained(path, local_files_only=True)
        return processor, (model.vision_model if name == "siglip2" else model).eval()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    loader = AutoModelForSequenceClassification if name == "modernbert-tuned" else AutoModel
    return tokenizer, loader.from_pretrained(path, local_files_only=True, attn_implementation="sdpa").eval()


def selection():
    if not REPORT.is_file():
        return None
    report = json.loads(REPORT.read_text())
    chosen = report["selected_multimodal_on_validation"]
    improvement = report.get("paired_vs_previous_fusion", {}).get(chosen, {})
    if not improvement or improvement["paired_bootstrap_95"][0] <= 0:
        return None
    return report, chosen


def screen(text, image):
    if image is None or (configured := selection()) is None:
        return None
    report, name = configured
    weights = trained_heads()
    cached = {}

    def encode(key):
        embedding, predictor = cached.get(key, (None, None))
        if embedding is not None:
            return embedding, predictor
        process, model = encoders(key)
        if key in VISION:
            inputs = process(images=[image], return_tensors="pt")
            output = model(**inputs)
            vector = output.pooler_output[0] if key == "siglip2" else output.last_hidden_state[0, 0]
        else:
            inputs = process(text, return_tensors="pt", truncation=True, max_length=report["max_neural_tokens"])
            if key == "modernbert-tuned":
                predictor = model(**inputs).logits[0].float().softmax(dim=0)[1].item()
                output = model.base_model(**inputs).last_hidden_state[0]
            else:
                output = model(**inputs).last_hidden_state[0]
            if key == "gte":
                vector = output[0]
            elif key == "qwen-embedding":
                vector = output[-1]
            else:
                mask = inputs.attention_mask[0].bool()
                vector = output[mask].mean(dim=0)
        cached[key] = (unit(vector.float().cpu().numpy()), predictor)
        return cached[key]

    def probability(key):
        config = report["models"][key]["configuration"]
        parts = config["components"]
        if "dense_weight" in config:
            weight = config["dense_weight"]
            return (1 - weight) * probability(parts[0]) + weight * probability(parts[1])
        if "lexical_weight" in config:
            weight = config["lexical_weight"]
            return weight * probability(parts[0]) + (1 - weight) * probability(parts[1])
        if parts == ["modernbert-tuned-head"]:
            return encode("modernbert-tuned")[1]
        if parts == ["word-tfidf", "char-tfidf"]:
            values = sparse.hstack([item.transform([text]) for item in weights["vectorizers"]], format="csr")
        else:
            values = np.concatenate([encode(part)[0] for part in parts])[None, :]
        return weights["heads"][key].predict_proba(values)[0, 1]

    with LOCK, torch.inference_mode():
        reliable = probability(name) >= report["models"][name]["threshold"]
    return {"label": "Reliable-like" if reliable else "Unreliable-like",
            "detail": "Article-level resemblance to MM-Health examples. See the claim findings for the source evidence.",
            "configuration": name}
