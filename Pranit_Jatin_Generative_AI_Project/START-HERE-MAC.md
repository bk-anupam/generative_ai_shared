# Health Claim Auditor on a Mac

Contents: the report (.docx and .pdf), the slides (.pdf) and `code/`.

Left out because of size (about 25 GB): pretrained and fine-tuned model weights, the MM-Health archives, cached features, `node_modules`, and the Linux-only OCR binaries. The "Included" table in `code/README.md` describes the full original folder.

## Run the app

    brew install python@3.12 tesseract
    cd code
    python3.12 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    AUDITOR_CHAT_DEVICE=cpu python -m uvicorn backend.app:app --host 127.0.0.1 --port 8001

Open http://localhost:8001. Without weights, evidence lookup works, screening shows "Screen unavailable", and chat returns the evidence summary instead of a generated answer. The bundled examples use saved records; PubMed and DailyMed need internet access.

## Optional: generated chat answers (about 3 GB)

    pip install -U huggingface_hub
    hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir models/qwen

The weights on the original machine came from this model; its exact revision was not recorded.

## Screening

The deployed screen also needs GTE ModernBERT, DINOv2 and the fine-tuned `models/modernbert-tuned` weights (0.6 GB). The fine-tuned weights exist only on the original Linux machine; copy them over or retrain with `training/finetune_text.py` (needs CUDA).
