"""
api.py — lightweight live backend for the actual scanner app.

This is separate from pipeline.py (the lab/report runner). It loads the
extractor + templates that pipeline.py already built and saved to disk,
then exposes three things over HTTP:

  POST /enroll/{modality}   - add a new person's image as a new template
  POST /verify/{modality}   - "is this really person X?" (1:1)
  POST /identify/{modality} - "who is this?" (1:N)

Run with real data, run the CLI pipeline first (python -m backend.pipeline)
so templates/*_extractor.pkl and templates/*_enrol_templates.pkl exist
before starting this API.

Start the server with:
    uvicorn backend.api:app --reload --port 8000
"""
import pickle
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel

from backend.config import MODALITIES, TEMPLATES_DIR, ACCEPT_THRESHOLDS
from backend import feature_extraction, matching, evaluation

app = FastAPI(title="Biometric Scanner API")

# in-memory state, loaded at startup from whatever pipeline.py last saved
_state = {}  # { "face": {"extractor":..., "templates": {...}}, "fingerprint": {...} }


def _save_probe_to_tempfile(upload: UploadFile) -> Path:
    suffix = Path(upload.filename).suffix or ".png"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    with tmp as f:
        shutil.copyfileobj(upload.file, f)
    return Path(tmp.name)


def _get_modality_state(modality: str):
    if modality not in MODALITIES:
        raise HTTPException(400, f"Unknown modality '{modality}'. Use 'face' or 'fingerprint'.")
    if modality not in _state:
        try:
            extractor = feature_extraction.load_extractor(modality)
            templates = feature_extraction.load_templates(modality)
        except FileNotFoundError as e:
            raise HTTPException(503, str(e))
        _state[modality] = {"extractor": extractor, "templates": templates}
    return _state[modality]


class VerifyResponse(BaseModel):
    claimed_id: str
    score: float
    decision: str
    threshold: float


class IdentifyResponse(BaseModel):
    best_match_id: str | None
    score: float


class EnrollResponse(BaseModel):
    subject_id: str
    modality: str
    templates_now: int


@app.get("/health")
def health():
    return {
        "status": "ok",
        "modalities_loaded": list(_state.keys()),
        "modalities_available": list(MODALITIES.keys()),
    }


@app.post("/enroll/{modality}", response_model=EnrollResponse)
def enroll(modality: str, subject_id: str, file: UploadFile = File(...)):
    """Adds one more image as a template for subject_id. Creates the
    subject if they don't exist yet. Persists back to disk."""
    state = _get_modality_state(modality)
    probe_path = _save_probe_to_tempfile(file)
    try:
        template = state["extractor"].extract(probe_path)
        if template is None:
            raise HTTPException(422, "Could not extract features from this image.")

        state["templates"].setdefault(subject_id, []).append(template)

        templates_path = TEMPLATES_DIR / f"{modality}_enrol_templates.pkl"
        with open(templates_path, "wb") as f:
            pickle.dump(state["templates"], f)

        return EnrollResponse(
            subject_id=subject_id,
            modality=modality,
            templates_now=len(state["templates"][subject_id]),
        )
    finally:
        probe_path.unlink(missing_ok=True)


@app.post("/verify/{modality}", response_model=VerifyResponse)
def verify(modality: str, claimed_id: str, file: UploadFile = File(...)):
    """1:1 check: does this image match the claimed person's stored templates?"""
    state = _get_modality_state(modality)
    if claimed_id not in state["templates"]:
        raise HTTPException(404, f"No enrolled templates for '{claimed_id}'.")

    probe_path = _save_probe_to_tempfile(file)
    try:
        template = state["extractor"].extract(probe_path)
        if template is None:
            raise HTTPException(422, "Could not extract features from this image.")

        score = matching.verify(template, claimed_id, state["templates"])
        threshold = ACCEPT_THRESHOLDS[modality]
        decision = evaluation.classify(score, threshold)
        return VerifyResponse(claimed_id=claimed_id, score=score, decision=decision, threshold=threshold)
    finally:
        probe_path.unlink(missing_ok=True)


@app.post("/identify/{modality}", response_model=IdentifyResponse)
def identify(modality: str, file: UploadFile = File(...)):
    """1:N search: who does this image best match among all enrolled people?"""
    state = _get_modality_state(modality)
    probe_path = _save_probe_to_tempfile(file)
    try:
        template = state["extractor"].extract(probe_path)
        if template is None:
            raise HTTPException(422, "Could not extract features from this image.")

        best_id, best_score = matching.identify(template, state["templates"])
        return IdentifyResponse(best_match_id=best_id, score=best_score)
    finally:
        probe_path.unlink(missing_ok=True)
