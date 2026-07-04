"""
data_prep.py — TASK 1: Biometric Data Capture and Dataset Preparation

Splits each subject's raw images into an enrolment set (what the system
"learns") and a test set (used to check recognition later).
"""
import random
import shutil
from pathlib import Path

from backend.config import SPLIT_RATIO, RANDOM_SEED


def split_dataset(raw_dir, enrol_dir, test_dir, split_ratio=SPLIT_RATIO, seed=RANDOM_SEED):
    raw_dir, enrol_dir, test_dir = Path(raw_dir), Path(enrol_dir), Path(test_dir)

    # wipe any previous split first, so re-running this never mixes an old
    # split with a new one (that was silently inflating counts before)
    if enrol_dir.exists():
        shutil.rmtree(enrol_dir)
    if test_dir.exists():
        shutil.rmtree(test_dir)
    enrol_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    n_subjects = 0

    for subject_dir in sorted(raw_dir.iterdir()):
        if not subject_dir.is_dir():
            continue
        n_subjects += 1
        images = sorted(subject_dir.glob("*"))
        rng.shuffle(images)
        split_point = int(len(images) * split_ratio)
        enrol_imgs, test_imgs = images[:split_point], images[split_point:]

        (enrol_dir / subject_dir.name).mkdir(parents=True, exist_ok=True)
        (test_dir / subject_dir.name).mkdir(parents=True, exist_ok=True)

        for img in enrol_imgs:
            shutil.copy(img, enrol_dir / subject_dir.name / img.name)
        for img in test_imgs:
            shutil.copy(img, test_dir / subject_dir.name / img.name)

    return n_subjects


def split_modality(modality_cfg):
    """Convenience wrapper: takes one entry from config.MODALITIES."""
    return split_dataset(
        modality_cfg["raw"], modality_cfg["enrol"], modality_cfg["test"]
    )
