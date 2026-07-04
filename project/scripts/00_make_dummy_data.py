"""
STEP 0 (not in the original guide) — makes fake face/fingerprint images
so we can test-drive the whole pipeline before real datasets are ready.

Each "subject" gets a unique random base pattern. Every photo of that
subject = base pattern + a little random noise, so it's recognizably
"the same person" but not identical every time (like real photos).
"""
import numpy as np
import cv2
from pathlib import Path

def make_fake_dataset(out_dir, n_subjects=10, n_images=10, size=(128, 128), seed=0):
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    for subj in range(1, n_subjects + 1):
        subj_dir = out_dir / f"s{subj}"
        subj_dir.mkdir(parents=True, exist_ok=True)

        # unique "identity pattern" for this subject
        base = rng.integers(0, 255, size=size, dtype=np.uint8)
        base = cv2.GaussianBlur(base, (15, 15), 0)  # smooth it so it looks photo-like

        for i in range(1, n_images + 1):
            noise = rng.normal(0, 12, size=size)
            img = np.clip(base.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            cv2.imwrite(str(subj_dir / f"{i}.png"), img)

    print(f"Created {n_subjects} subjects x {n_images} images at {out_dir}")

if __name__ == "__main__":
    make_fake_dataset("project/data/face/raw", n_subjects=10, n_images=10, seed=1)
    make_fake_dataset("project/data/fingerprint/raw", n_subjects=10, n_images=10, seed=2)
