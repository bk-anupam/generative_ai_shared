# Health Claim Auditor

Audit a health claim from an article or screenshot, see the evidence passages, and ask cited follow-up questions. This is a research and education demo.

## Run locally

Use Python 3.11 or 3.12. The production frontend is included in `public/`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
HF_HUB_OFFLINE=1 python -m uvicorn backend.app:app --host 127.0.0.1 --port 8001
```

Open <http://localhost:8001>. Click **Audit the SPRINT example**, then **Ask about this claim**. The bundled example contains a deliberately overbroad claim and points to the original trial. The first audit and first chat may take longer while models load.

The package includes English OCR for Ubuntu 24.04 x86-64 under `tools/ocr`; other systems can install Tesseract and its English language data. The local chat model uses CUDA if at least 5 GiB of VRAM is free when it loads. Set `AUDITOR_CHAT_DEVICE=cpu` to force CPU inference. PubMed and DailyMed lookup require network access. Screenshot bytes and chat generation remain local. The web server binds to loopback and keeps recent audits in memory for up to one hour.

Rebuild the React, Tailwind CSS, and Framer Motion frontend with Node 22.

```bash
npm ci
npm run build
```

## Demo architecture

1. **NLP and multimodal training.** Tesseract reads a screenshot. ModernBERT embeds the text and SigLIP2 embeds the image. A trained logistic regression head combines both representations. Its output describes similarity to labels assigned to entire articles.
2. **Agentic evidence routing.** The backend breaks text into up to three candidate claims and chooses a PubMed or DailyMed lookup. It asks for missing study or drug details when needed. Each audit displays the tool used and provides original source links.
3. **Generative AI.** A local Qwen model answers follow-up questions using the selected claim’s evidence passages. The server checks citation indices and the browser maps each valid citation to its original source. For missing evidence, the chat asks for the information required to continue.

## Reproduce training and evaluation

```bash
python training/text_baseline.py data/train_test_splited_data.json --artifact models/tfidf.joblib
HF_HUB_OFFLINE=1 python training/multimodal_pilot.py --device cuda --threads 6 --batch-size 32 \
  --source-holdout --artifact-dir models/ablations --output results/fusion-source-holdout.json
```

Use `--device cpu` for CPU evaluation. The standard test contains 1,159 human-authored articles. Use macro F1 to account for class imbalance. Source holdout refits the classifier with the named source excluded and evaluates its test partition, filtering exact normalized text matches in the remaining training partitions. Published prompted baselines use different evaluation settings.

| Artifact | Included |
| --- | --- |
| `data/` | Official MM-Health split and text, human-image, and machine-image archives |
| `models/` | ModernBERT, SigLIP2, Qwen, trained MM-Health fusion head, and trained baselines |
| `results/` | Official-split pilot and source-holdout reports |
| `upstream/` | Pinned public MM-Health source and its license |
| `training/` | Local benchmark and model-training code |

## Credits and licenses

- MM-Health code is MIT. The dataset is CC BY-NC 4.0. [Repository](https://github.com/grantzyr/MM-Health-Dataset) · [Dataset](https://huggingface.co/datasets/zzha6204/MM-Health) · [Paper](https://aclanthology.org/2025.findings-emnlp.1316/).
- The pretrained encoders and chat model use Apache 2.0. [ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base) · [SigLIP2](https://huggingface.co/google/siglip2-base-patch16-224) · [Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
- The included OCR distribution retains the Ubuntu package copyright notices under `tools/ocr/usr/share/doc/`.

## RTX model comparison

```bash
HF_HUB_OFFLINE=1 python training/finetune_text.py
HF_HUB_OFFLINE=1 python training/model_sweep.py
HF_HUB_OFFLINE=1 python training/compare_pilot.py
```

The comparison uses MM-Health Task 1, the original human-authored inputs, the official train / validation / test partitions (4,154 / 463 / 1,159 articles), and macro F1. Vision encoders receive the first five available images, matching the cap in the authors’ prompt code. The original fusion pilot used two images. New neural text encoders share a 256-token cap, and five images are pooled into an article representation. The paper evaluates prompted zero- and five-shot models. This experiment trains on the official training set and chooses epochs, regularization, thresholds, configurations, and blending weights on validation. Results are for the supervised human-origin subset rather than all paper conditions.

The sweep stores model settings and scores in `results/model-sweep/comparison.json`, the held-out predictions for paired comparison, and the trained heads and vectorizers. The original TF-IDF checkpoint establishes the common local reference. The comparison script recomputes predictions from the previous fusion checkpoint on the same articles. The app serves the validation-selected multimodal configuration once its paired improvement over the old screen has been verified. The report also includes exact-text novel-subset metrics and a 95% paired stratified bootstrap interval for the selected configurations. The test split was used by earlier pilots and should be treated as a benchmark test, with external confirmation required for generalization.

- [GTE ModernBERT](https://huggingface.co/Alibaba-NLP/gte-modernbert-base), [Qwen3 Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), and [DINOv2](https://huggingface.co/facebook/dinov2-base) checkpoints are pinned by the revision files in their model folders.

### Sample screenshots

- [SPRINT](public/examples/sprint.png) shows an overbroad blood-pressure trial claim. [Original study](https://pubmed.ncbi.nlm.nih.gov/26551272/).
- [DAPA-HF](public/examples/dapa-hf.png) summarizes the outcome in the studied heart-failure population. [Original study](https://pubmed.ncbi.nlm.nih.gov/31535829/).
- [TAILORx](public/examples/tailorx.png) omits important breast cancer subgroups. [NCI study summary](https://www.cancer.gov/news-events/press-releases/2018/tailorx-breast-cancer-chemotherapy).

The images are synthetic examples and are separate from the training and evaluation data. The in-app sample picker runs them through the same OCR and evidence workflow as an upload.

## Standalone model evaluation

```bash
HF_HUB_OFFLINE=1 python training/finetune_text.py --checkpoint models/modernbert-large --output models/modernbert-large-tuned
HF_HUB_OFFLINE=1 python training/single_models.py modernbert-tuned --batch-size 32
HF_HUB_OFFLINE=1 python training/single_models.py modernbert-large-tuned --batch-size 24
HF_HUB_OFFLINE=1 python training/single_models.py qwen3-vl-2b --batch-size 8
HF_HUB_OFFLINE=1 python training/single_models.py qwen35-2b --batch-size 8
```

All rows use the same 1,159 original human-authored test articles. The supervised encoders use only article text, a 256-token input cap, and validation-selected checkpoints and thresholds. The vision-language rows use the released MM-Health non-OpenAI zero-shot prompt, greedy generation, up to five images with a maximum side of 224 pixels, and a 4,096-token article cap. Unparseable responses count as wrong and are reported separately. These runs are independent of the deployed ensemble. The paper compares individually prompted models using another runtime and does not supply per-example predictions for a paired comparison.

The [MM-Health paper](https://aclanthology.org/2025.findings-emnlp.1316/) evaluated a roster of models, one at a time. A standalone vision-language checkpoint can process text and images internally. The local text ensemble combines independent predictors at the output. In the TF-IDF baseline, TF-IDF produces word features and a logistic-regression classifier learns from labels.

Standalone reports and predictions are written to `results/single-models/`.
