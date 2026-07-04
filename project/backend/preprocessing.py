"""
preprocessing.py — TASK 2: Image Pre-processing and Quality Enhancement

Every image (enrol or test, face or fingerprint) goes through the same
cleanup so later comparisons are fair: grayscale -> resize -> normalize
brightness -> denoise -> boost contrast.
"""
import shutil
from pathlib import Path

import cv2
import numpy as np


def preprocess_image(img_path, size=(128, 128)):
    """Runs one image through all cleanup stages. Returns dict of each stage
    (useful for showing a before/after figure) plus the final 'enhanced' image."""
    img = cv2.imread(str(img_path))
    if img is None:
        raise ValueError(f"Could not read image: {img_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, size)
    normalized = cv2.normalize(resized, None, 0, 255, cv2.NORM_MINMAX)
    denoised = cv2.GaussianBlur(normalized, (3, 3), 0)
    enhanced = cv2.equalizeHist(denoised)

    return {
        "original": gray,
        "resized": resized,
        "normalized": normalized,
        "denoised": denoised,
        "enhanced": enhanced,
    }


def preprocess_dataset(src_dir, dst_dir, size=(128, 128)):
    """Runs preprocess_image over every file in src_dir/*/*, saving the
    'enhanced' result to the same subject-folder structure in dst_dir."""
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    count = 0
    for img_path in src_dir.glob("*/*"):
        out = preprocess_image(img_path, size)["enhanced"]
        out_path = dst_dir / img_path.parent.name / img_path.name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), out)
        count += 1
    return count


def preprocess_modality(modality_cfg):
    """Convenience wrapper: preprocesses both enrol and test sets for one modality."""
    size = modality_cfg["image_size"]
    n_enrol = preprocess_dataset(modality_cfg["enrol"], modality_cfg["enrol_processed"], size)
    n_test = preprocess_dataset(modality_cfg["test"], modality_cfg["test_processed"], size)
    return n_enrol, n_test
