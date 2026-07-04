"""
fusion.py — TASK 7: Multimodal Biometric Fusion

Combines face scores + fingerprint scores into one fused score per
comparison. The idea: a bad lighting day hurts a face scan but not a
fingerprint scan (and vice versa), so combining rarely fails on both
at once -> lower error rate than either modality alone.
"""
import numpy as np

from backend.config import FUSION_WEIGHTS


def minmax_normalize(scores):
    scores = np.array(scores)
    return (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)


def fuse_scores(scores_a, scores_b, weight_a=0.5, weight_b=0.5):
    """scores_a and scores_b must be the same length and same order
    (i.e. score i in each list comes from the same comparison)."""
    a_norm = minmax_normalize(scores_a)
    b_norm = minmax_normalize(scores_b)
    return weight_a * a_norm + weight_b * b_norm


def fuse_modalities(face_genuine, face_impostor, fp_genuine, fp_impostor,
                     weights=FUSION_WEIGHTS):
    """Fuses face + fingerprint genuine/impostor score lists.
    NOTE: assumes same subject count/order between modalities so that
    genuine_scores[i] in face and fingerprint refer to comparable probes."""
    w_face, w_fp = weights["face"], weights["fingerprint"]

    n_gen = min(len(face_genuine), len(fp_genuine))
    n_imp = min(len(face_impostor), len(fp_impostor))

    fused_genuine = fuse_scores(face_genuine[:n_gen], fp_genuine[:n_gen], w_face, w_fp)
    fused_impostor = fuse_scores(face_impostor[:n_imp], fp_impostor[:n_imp], w_face, w_fp)

    return list(fused_genuine), list(fused_impostor)
