# Biometric Scanner — Face + Fingerprint

A dual-modality biometric authentication system built for CYB 302 Lab
(Biometric Security). In simple terms, this project is a small demo of a
biometric scanner that can look at a face and a fingerprint, compare them
against stored examples, and decide whether they match.

This project is meant to show the full flow of a biometric system:
1. collect sample images,
2. clean and prepare them,
3. turn them into compact signatures,
4. compare those signatures,
5. measure accuracy,
6. combine face + fingerprint results,
7. protect the stored templates.

If you are new to this project, start with the beginner guide:
- [README_GUIDE.md](README_GUIDE.md)

Two ways to use this project:
- **CLI pipeline** (`backend/pipeline.py`) — runs the whole lab end-to-end,
  produces the charts/numbers for your report.
- **Live API** (`backend/api.py`) — a running server you can send images to,
  for enroll / verify / identify, like a real scanner would work.

---

## 1. Setup

```bash
pip install -r requirements.txt --break-system-packages
```

On Windows, if `python`/`python3` is not recognized, use the installed Python launcher instead:

```bash
py -3 -m pip install -r requirements.txt
```

## 2. Folder structure

```
project/
├── backend/
│   ├── config.py             # all paths & settings — change things here
│   ├── data_prep.py          # Task 1: enrol/test split
│   ├── preprocessing.py      # Task 2: image cleanup
│   ├── feature_extraction.py # Task 3: PCA (face) / ORB (fingerprint) templates
│   ├── matching.py           # Task 4: verify / identify / score collection
│   ├── evaluation.py         # Task 5+6: threshold sweep, FAR/FRR/EER, ROC/DET
│   ├── fusion.py             # Task 7: combine face + fingerprint scores
│   ├── security.py           # Task 8: permissions, encryption, cancelable biometrics
│   ├── pipeline.py           # CLI entry point — runs everything, saves charts
│   └── api.py                # Live API entry point — enroll/verify/identify
├── data/
│   ├── face/{raw,enrol,test,enrol_processed,test_processed}/
│   └── fingerprint/{raw,enrol,test,enrol_processed,test_processed}/
├── templates/                 # saved templates, extractors, encrypted templates
├── outputs/                   # all generated charts (score dist., ROC, DET)
├── scripts/00_make_dummy_data.py   # generates placeholder images for testing
└── requirements.txt
```

Each `raw/` folder expects one subfolder per person:
```
data/face/raw/
├── s1/  1.png  2.png  ...
├── s2/  1.png  2.png  ...
```

## 3. Using real datasets

Currently loaded with **dummy/placeholder images** (`scripts/00_make_dummy_data.py`)
so the pipeline can be tested before real data is ready.

To swap in real data:
1. **Face** — AT&T/ORL Database of Faces (Kaggle, or `sklearn.datasets.fetch_olivetti_faces()`
   on a machine with normal internet access).
2. **Fingerprint** — SOCOFing (Sokoto Coventry Fingerprint Dataset), on Kaggle.
3. Drop the images into `data/face/raw/<subject>/...` and
   `data/fingerprint/raw/<subject>/...`, matching the folder-per-person layout above.
4. Re-run the pipeline (step 4 below) — no code changes needed.

**Important:** for Task 7 fusion to mean anything, the *same* people need
to appear in both `data/face/raw` and `data/fingerprint/raw` (subject IDs
don't need to match by name, just need to correspond 1:1 in order/count).
Fusing scores from unrelated people (as the dummy data currently does)
produces meaningless numbers.

## 4. Running the CLI pipeline (for your report)

```bash
py -3 -m backend.pipeline
```

If you prefer a helper script, you can also run:

```bash
python3.bat -m backend.pipeline
```

This runs Tasks 1–8 for both modalities and prints a summary, e.g.:
```
=== FACE ===
Task 1: 10 subjects split into enrol/test
Task 2: preprocessed 60 enrol images, 40 test images
Task 3: built templates for 10 subjects, 30-D vectors
Task 4: 40 genuine comparisons, 360 impostor comparisons
Task 5: swept 200 thresholds
Task 6: EER = 0.00% at threshold 0.143
...
=== FUSION (Task 7) ===
Face-only EER:        0.00%
Fingerprint-only EER: 29.86%
Fused EER:            54.58%
...
```

Charts are saved to `outputs/`:
- `<modality>_score_distribution.png` — genuine vs impostor histograms (Task 4)
- `<modality>_roc.png`, `<modality>_det.png` — ROC/DET curves (Task 6)
- `fused_roc.png`, `fused_det.png` — fusion results (Task 7)

Encrypted/locked templates are saved to `templates/`:
- `<modality>_enrol_templates.pkl` — raw templates
- `<modality>_enrol_templates.enc` — Fernet-encrypted version (Task 8)
- `<modality>_extractor.pkl` — the fitted extractor (PCA model / ORB settings),
  needed by the live API so it doesn't have to refit on every startup

**For your report write-up:** each task's discussion question and answer
is documented as comments inside the corresponding module — check
`data_prep.py`, `feature_extraction.py`, `fusion.py`, and `security.py`
docstrings. Task 1 also requires a manual visual inspection + written log
of image quality issues (blur, lighting, etc.) — this is a write-up step,
not something the code produces automatically.

## 5. Running the live API

```bash
py -3 -m uvicorn backend.api:app --reload --port 8000
```

**You must run the CLI pipeline at least once first** (step 4) — the API
loads the saved templates/extractors from `templates/`, it doesn't build
them itself.

Interactive docs (try it in the browser): `http://127.0.0.1:8000/docs`

### Endpoints

| Method | Path                     | Purpose                                      |
|--------|--------------------------|-----------------------------------------------|
| GET    | `/health`                | Check server status, which modalities loaded |
| POST   | `/enroll/{modality}`     | Add an image as a new template for a subject |
| POST   | `/verify/{modality}`     | 1:1 — does this image match the claimed ID?  |
| POST   | `/identify/{modality}`   | 1:N — who does this image best match?        |

`{modality}` is `face` or `fingerprint`.

Example:
```bash
curl -X POST "http://127.0.0.1:8000/verify/face?claimed_id=s1" \
  -F "file=@probe.png"
```
Returns:
```json
{"claimed_id": "s1", "score": 0.589, "decision": "accept", "threshold": 0.5}
```

**Accept/reject thresholds** live in `backend/config.py` under
`ACCEPT_THRESHOLDS`. Defaults are placeholders (0.5) — after running the
pipeline, check `outputs/<modality>_det.png` for the real EER threshold
and update `config.py` to match your chosen security/convenience trade-off.

## 6. Known limitations (current state)

- Dummy data is unrelated random noise per person — good for testing that
  the *code* works, meaningless for judging real accuracy. Fingerprint
  matching in particular looks weak (EER ~30%) because ORB can't find real
  ridge structure in synthetic noise — expected to improve substantially
  with real fingerprint data.
- Fusion (Task 7) assumes face-subject-i and fingerprint-subject-i are the
  same real person, in order. This only becomes meaningful once real,
  correspondingly-paired data is used.
- Task 1's quality-issue log (`observations.md`) is a manual write-up step,
  not automated.
