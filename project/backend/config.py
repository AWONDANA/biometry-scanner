"""
config.py — every path and setting the backend uses, in one place.
Change things here (image size, split ratio, fusion weights) rather
than hunting through every file.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- data locations, one pair per modality ---
MODALITIES = {
    "face": {
        "raw": PROJECT_ROOT / "data/face/raw",
        "enrol": PROJECT_ROOT / "data/face/enrol",
        "test": PROJECT_ROOT / "data/face/test",
        "enrol_processed": PROJECT_ROOT / "data/face/enrol_processed",
        "test_processed": PROJECT_ROOT / "data/face/test_processed",
        "image_size": (64, 64),      # PCA works on flattened images, keep small
        "extractor": "pca",
    },
    "fingerprint": {
        "raw": PROJECT_ROOT / "data/fingerprint/raw",
        "enrol": PROJECT_ROOT / "data/fingerprint/enrol",
        "test": PROJECT_ROOT / "data/fingerprint/test",
        "enrol_processed": PROJECT_ROOT / "data/fingerprint/enrol_processed",
        "test_processed": PROJECT_ROOT / "data/fingerprint/test_processed",
        "image_size": (128, 128),
        "extractor": "orb",
    },
}

TEMPLATES_DIR = PROJECT_ROOT / "templates"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# --- Task 1: enrolment/test split ---
SPLIT_RATIO = 0.6      # 60% enrol, 40% test, per subject
RANDOM_SEED = 42

# --- Task 3: feature extraction ---
PCA_COMPONENTS = 30     # face template length
ORB_FEATURES = 64       # fingerprint keypoint budget -> 32-D template (descriptor mean)

# --- Task 5/6: threshold sweep ---
THRESHOLD_STEPS = 200

# --- Task 7: fusion weights (face, fingerprint) ---
FUSION_WEIGHTS = {"face": 0.5, "fingerprint": 0.5}

# --- live API: accept/reject cutoff per modality ---
# Defaults only — after running the pipeline, check outputs/*_det.png for the
# actual EER threshold and update these to match your chosen risk profile.
ACCEPT_THRESHOLDS = {"face": 0.5, "fingerprint": 0.5}

for cfg in MODALITIES.values():
    cfg["enrol_processed"].parent.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
