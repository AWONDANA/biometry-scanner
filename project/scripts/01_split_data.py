"""
TASK 1 — Biometric Data Capture and Dataset Preparation

For each subject folder in raw/, shuffle their images and split:
  60% -> enrol/   (what the system "learns" as the reference)
  40% -> test/    (used later to check if the system recognizes them)

Run once per modality (face, fingerprint) — same logic, different folder.
"""
import shutil, random
from pathlib import Path

SPLIT_RATIO = 0.6
random.seed(42)

def split_dataset(raw_dir, enrol_dir, test_dir):
    raw_dir, enrol_dir, test_dir = Path(raw_dir), Path(enrol_dir), Path(test_dir)
    enrol_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    n_subjects = 0
    for subject_dir in sorted(raw_dir.iterdir()):
        if not subject_dir.is_dir():
            continue
        n_subjects += 1
        images = sorted(subject_dir.glob("*"))
        random.shuffle(images)
        split_point = int(len(images) * SPLIT_RATIO)
        enrol_imgs, test_imgs = images[:split_point], images[split_point:]

        (enrol_dir / subject_dir.name).mkdir(parents=True, exist_ok=True)
        (test_dir / subject_dir.name).mkdir(parents=True, exist_ok=True)

        for img in enrol_imgs:
            shutil.copy(img, enrol_dir / subject_dir.name / img.name)
        for img in test_imgs:
            shutil.copy(img, test_dir / subject_dir.name / img.name)

    print(f"{raw_dir}: {n_subjects} subjects split into enrol/test")

if __name__ == "__main__":
    split_dataset("project/data/face/raw", "project/data/face/enrol", "project/data/face/test")
    split_dataset("project/data/fingerprint/raw", "project/data/fingerprint/enrol", "project/data/fingerprint/test")
