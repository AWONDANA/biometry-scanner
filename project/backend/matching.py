"""
matching.py — TASK 4: Biometric Matching (Verification & Identification)

Compares templates using cosine similarity (higher = more similar).
  - verify()   : 1:1 check against a claimed identity
  - identify() : 1:N search across everyone enrolled
  - collect_scores() : runs every test image against every enrolled subject,
    splitting results into "genuine" (compared to its true owner) and
    "impostor" (compared to someone else) — the raw material for Tasks 5/6.
"""
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cosine

from backend.feature_extraction import load_flat_images


def match_score(template_a, template_b):
    return 1 - cosine(template_a, template_b)


def verify(probe_template, claimed_id, enrol_templates):
    scores = [match_score(probe_template, t) for t in enrol_templates[claimed_id]]
    return max(scores)


def identify(probe_template, enrol_templates):
    best_id, best_score = None, -np.inf
    for subject_id, temps in enrol_templates.items():
        s = max(match_score(probe_template, t) for t in temps)
        if s > best_score:
            best_id, best_score = subject_id, s
    return best_id, best_score


def collect_scores(extractor, enrol_templates, test_dir, size):
    """Runs every processed test image against every enrolled subject's
    templates, splitting results into genuine vs impostor score lists."""
    genuine_scores, impostor_scores = [], []

    for img_path in sorted(Path(test_dir).glob("*/*")):
        true_label = img_path.parent.name
        probe = extractor.extract(img_path)
        if probe is None:
            continue
        for subject_id, temps in enrol_templates.items():
            s = max(match_score(probe, t) for t in temps)
            if subject_id == true_label:
                genuine_scores.append(s)
            else:
                impostor_scores.append(s)

    return genuine_scores, impostor_scores
