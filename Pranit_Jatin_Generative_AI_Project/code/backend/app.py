"""Standalone local web application for the Health Claim Auditor."""
from collections import OrderedDict
import io
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
from time import monotonic
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import models, screening as benchmark_screen
from .evidence import audit_claims, extract_claims

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "public"
MAX_UPLOAD = 8 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 12_000_000
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]"])
app.mount("/assets", StaticFiles(directory=PUBLIC), name="assets")
AUDITS = OrderedDict()


class FollowUp(BaseModel):
    audit_id: str = Field(min_length=32, max_length=32)
    claim_index: int = Field(ge=0, le=2)
    question: str = Field(min_length=5, max_length=550)


def decode_image(raw):
    try:
        with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as image:
            if image.width * image.height > Image.MAX_IMAGE_PIXELS:
                raise ValueError("Choose an image smaller than 12 megapixels.")
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Choose a valid PNG, JPEG, or WebP image.") from exc


def ocr(image):
    standalone = ROOT / "tools/ocr/usr"
    executable = standalone / "bin/tesseract"
    env = os.environ.copy()
    arguments = []
    if executable.exists():
        env["LD_LIBRARY_PATH"] = str(standalone / "lib/x86_64-linux-gnu") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        arguments = ["--tessdata-dir", str(standalone / "share/tesseract-ocr/5/tessdata")]
    else:
        local_ocr = shutil.which("tesseract")
        if local_ocr is None:
            raise ValueError("OCR is unavailable. Paste the article text to continue.")
        executable = Path(local_ocr)
    pixels = image.copy()
    pixels.thumbnail((2500, 2500))
    data = io.BytesIO()
    pixels.save(data, format="PNG")
    try:
        text = subprocess.run([str(executable), "stdin", "stdout", "-l", "eng", "--psm", "3", *arguments],
                              env=env, input=data.getvalue(), capture_output=True, timeout=12, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("OCR could not read this image. Paste the article text to continue.") from exc
    raw_text = text.stdout.decode(errors="replace").strip()
    paragraphs = [re.sub(r"\s+", " ", line).strip() for line in re.split(r"\n\s*\n", raw_text)]
    content = "\n".join(line for line in paragraphs if not line.upper().startswith("SYNTHETIC HEADLINE") and not (line.isupper() and line.endswith("RESEARCH")))
    content = re.sub(r"(?<![.!?])\n(?=[a-z])", " ", content)
    return re.sub(r"\bTAILOR[«»‹›]\s*x\b", "TAILORx", content, flags=re.I)[:12000]


@app.get("/")
def home():
    return FileResponse(PUBLIC / "index.html")


@app.get("/api/benchmarks")
def benchmarks():
    filenames = {"fusion": "fusion-pilot-cuda.json", "text": "pilot.json"}
    holdout = ROOT / "results/fusion-source-holdout.json"
    if holdout.is_file():
        filenames["holdout"] = holdout.name
    if (ROOT / "results/model-sweep/comparison.json").is_file():
        filenames["comparison"] = "model-sweep/comparison.json"
    reports = {name: json.loads((ROOT / "results" / filename).read_text()) for name, filename in filenames.items()}
    standalone = ROOT / "results/single-models"
    names = ("modernbert-tuned", "modernbert-large-tuned", "qwen3-vl-2b", "qwen35-2b")
    reports["standalone"] = [json.loads(path.read_text()) for name in names
                             if (path := standalone / f"{name}.json").is_file()]
    return reports


@app.post("/api/audit")
async def audit(text: str = Form("", max_length=12000), medicine: str = Form("", max_length=60),
                example: bool = Form(False), case: Literal["sprint", "dapa-hf", "tailorx"] | None = Form(None),
                image: UploadFile | None = File(None)):
    sample = case or ("sprint" if example else None)
    text = "" if sample else text.strip()
    picture = None
    route = ["Article text"]
    try:
        if sample:
            picture = await run_in_threadpool(decode_image, (PUBLIC / "examples" / f"{sample}.png").read_bytes())
        elif image is not None:
            raw = await image.read(MAX_UPLOAD + 1)
            if len(raw) > MAX_UPLOAD:
                raise HTTPException(413, "Choose an image under 8 MB.")
            picture = await run_in_threadpool(decode_image, raw)
        if picture is not None and not text:
            text = await run_in_threadpool(ocr, picture)
            route = ["Screenshot → OCR"]
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if len(text.split()) < 3:
        raise HTTPException(422, "Add an article claim or upload a screenshot with readable text.")
    claims = await audit_claims(extract_claims(text), medicine)
    try:
        screening = await run_in_threadpool(benchmark_screen.screen, text, picture)
        if screening is None:
            screening = await run_in_threadpool(models.screen, text, picture)
    except Exception:
        screening = {"label": "Screen unavailable", "detail": "Evidence review is still available."}
    audit_id = uuid4().hex
    now = monotonic()
    while AUDITS and (len(AUDITS) >= 24 or next(iter(AUDITS.values()))[0] < now - 3600):
        AUDITS.popitem(last=False)
    AUDITS[audit_id] = (now, claims)
    return {"audit_id": audit_id, "claims": claims, "screening": screening,
            "tools": route + (["Text + image screening"] if picture is not None else [])
                     + list(dict.fromkeys(row["tool"] for row in claims))}


@app.post("/api/chat")
async def chat(data: FollowUp):
    stored = AUDITS.get(data.audit_id)
    if stored is None or stored[0] < monotonic() - 3600:
        raise HTTPException(404, "This audit expired. Run it again to start a new chat.")
    if data.claim_index >= len(stored[1]):
        raise HTTPException(422, "Select an audited claim.")
    record = stored[1][data.claim_index]
    sources = record["sources"]
    if not sources:
        return {"answer": record["note"], "mode": "Clarification", "sources": []}

    def generate():
        try:
            return models.explain(data.question, record["claim"], sources)
        except Exception:
            return None

    answer = await run_in_threadpool(generate)
    return {"answer": answer or f"{record['note']} [1]", "mode": "Generated from evidence" if answer else "Evidence summary",
            "sources": sources}
