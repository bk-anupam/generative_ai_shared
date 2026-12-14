"""Reproduce previous fusion predictions and compare them on the shared held-out rows."""
import json
import os

import numpy as np
from scipy.special import expit
import torch

from finetune_text import ROOT, dataset
from model_sweep import bootstrap
from multimodal_pilot import image_vectors, text_vectors
from text_baseline import score

if __name__ == "__main__":
    torch.set_num_threads(6)
    records = dataset()["test"]
    labels = np.array([record["label"] for record in records])
    device = torch.device("cuda")
    text = text_vectors(records, device, 32)
    images, missing = image_vectors(records, device, 32)
    with np.load(ROOT / "models/fusion.npz", allow_pickle=False) as saved:
        old = expit((np.c_[text, images] @ saved["weights"].T + saved["bias"]).ravel()) >= .5
    historical = json.loads((ROOT / "results/fusion-pilot-cuda.json").read_text())["fusion"]["test"]
    original = score(labels, old)
    if original["confusion_matrix_label_order_0_1"] != historical["confusion_matrix_label_order_0_1"]:
        raise RuntimeError("Historical fusion scores did not reproduce; skipping formal paired comparison.")
    folder = ROOT / "results/model-sweep"
    path = folder / "comparison.json"
    report = json.loads(path.read_text())
    with np.load(folder / "held-out-predictions.npz", allow_pickle=False) as predictions:
        assert np.array_equal(predictions["y"], labels)
        report["paired_vs_previous_fusion"] = {}
        for name in dict.fromkeys([report["selected_on_validation"], report["selected_multimodal_on_validation"]]):
            candidate = report["models"][name]
            new = predictions[name] >= candidate["threshold"]
            delta = candidate["test"]["macro_f1"] - historical["macro_f1"]
            report["paired_vs_previous_fusion"][name] = {
                "macro_f1_delta": delta, "paired_bootstrap_95": bootstrap(labels, new, old),
            }
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(temp, path)
    print(report["paired_vs_previous_fusion"], flush=True)
