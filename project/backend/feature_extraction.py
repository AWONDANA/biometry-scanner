"""
feature_extraction.py — TASK 3: Feature Extraction and Template Generation

Turns a cleaned-up image into a short "template" (a list of numbers that
captures what's unique about that face/fingerprint):
  - face        -> PCA / Eigenfaces  -> 30-D vector
  - fingerprint -> ORB keypoints     -> 32-D vector (mean descriptor)

A template is what actually gets stored and compared — never the raw image.
"""
import pickle
from pathlib import Path

import cv2
import numpy as np
from sklearn.decomposition import PCA

from backend.config import PCA_COMPONENTS, ORB_FEATURES, TEMPLATES_DIR


# ---------- shared helper ----------

def load_flat_images(directory, size):
    """Reads every image under directory/*/*, returns (vectors, labels, paths)."""
    paths, vectors, labels = [], [], []
    for img_path in sorted(Path(directory).glob("*/*")):
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, size)
        vectors.append(img.flatten())
        labels.append(img_path.parent.name)
        paths.append(img_path)
    return np.array(vectors), labels, paths


# ---------- face: PCA / Eigenfaces ----------

class FaceExtractor:
    """Fits PCA once on the enrolment set, then can turn any face image
    (enrol or test) into a template using that same fitted PCA."""

    def __init__(self, n_components=PCA_COMPONENTS, size=(64, 64)):
        self.n_components = n_components
        self.size = size
        self.pca = None

    def fit(self, enrol_dir):
        X_enrol, y_enrol, paths_enrol = load_flat_images(enrol_dir, self.size)
        self.pca = PCA(n_components=self.n_components, whiten=True, random_state=42)
        self.pca.fit(X_enrol)
        return X_enrol, y_enrol, paths_enrol

    def extract(self, img_path):
        if self.pca is None:
            raise RuntimeError("Call .fit(enrol_dir) before extracting templates.")
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, self.size)
        vec = img.flatten().reshape(1, -1)
        return self.pca.transform(vec)[0]


# ---------- fingerprint: ORB keypoints ----------

class FingerprintExtractor:
    """No fitting needed — ORB just finds keypoints per image.

    cv2.ORB objects can't be pickled directly, so we store just the
    settings and rebuild the ORB detector on demand / after unpickling.
    """

    def __init__(self, n_features=ORB_FEATURES, size=(128, 128)):
        self.n_features = n_features
        self.size = size
        self._orb = cv2.ORB_create(nfeatures=n_features)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_orb", None)  # drop the unpicklable part
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._orb = cv2.ORB_create(nfeatures=self.n_features)

    def extract(self, img_path):
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, self.size)
        keypoints, descriptors = self._orb.detectAndCompute(img, None)
        if descriptors is None:
            return None
        return descriptors.astype(np.float32).mean(axis=0)


# ---------- build + store templates for a whole enrolment set ----------

def build_templates(modality_name, modality_cfg):
    """Fits (if needed) an extractor and builds {subject_id: [templates]}
    from the processed enrolment set. Saves to templates/<name>_enrol.pkl."""
    size = modality_cfg["image_size"]

    if modality_cfg["extractor"] == "pca":
        extractor = FaceExtractor(size=size)
        _, y_enrol, paths_enrol = extractor.fit(modality_cfg["enrol_processed"])
    else:
        extractor = FingerprintExtractor(size=size)
        _, y_enrol, paths_enrol = load_flat_images(modality_cfg["enrol_processed"], size)

    templates = {}
    for path, label in zip(paths_enrol, y_enrol):
        t = extractor.extract(path)
        if t is not None:
            templates.setdefault(label, []).append(t)

    out_path = TEMPLATES_DIR / f"{modality_name}_enrol_templates.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(templates, f)

    extractor_path = TEMPLATES_DIR / f"{modality_name}_extractor.pkl"
    with open(extractor_path, "wb") as f:
        pickle.dump(extractor, f)

    return extractor, templates, out_path


def load_extractor(modality_name):
    extractor_path = TEMPLATES_DIR / f"{modality_name}_extractor.pkl"
    if not extractor_path.exists():
        raise FileNotFoundError(
            f"No saved extractor for '{modality_name}'. Run the pipeline (build_templates) first."
        )
    with open(extractor_path, "rb") as f:
        return pickle.load(f)


def load_templates(modality_name):
    templates_path = TEMPLATES_DIR / f"{modality_name}_enrol_templates.pkl"
    if not templates_path.exists():
        raise FileNotFoundError(
            f"No saved templates for '{modality_name}'. Run the pipeline (build_templates) first."
        )
    with open(templates_path, "rb") as f:
        return pickle.load(f)
