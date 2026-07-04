"""
evaluation.py — TASK 5 & 6: Threshold Selection + FAR/FRR/EER/ROC/DET

TASK 5 asks: "what happens if I set the accept-line here?"
TASK 6 formalizes it into two error rates and one summary number:
  - FAR (False Accept Rate)  : impostors that wrongly got in
  - FRR (False Reject Rate)  : genuine users wrongly kept out
  - EER (Equal Error Rate)   : the point where FAR == FRR — one number
                               to compare systems/modalities by.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.config import THRESHOLD_STEPS, OUTPUTS_DIR


def classify(score, threshold):
    return "accept" if score >= threshold else "reject"


def threshold_sweep(genuine_scores, impostor_scores, steps=THRESHOLD_STEPS):
    """TASK 5: for a range of thresholds, what fraction of genuine vs
    impostor scores would be accepted?"""
    all_scores = genuine_scores + impostor_scores
    thresholds = np.linspace(min(all_scores), max(all_scores), steps)

    results = []
    for t in thresholds:
        accepted_genuine = sum(s >= t for s in genuine_scores)
        accepted_impostor = sum(s >= t for s in impostor_scores)
        results.append({
            "threshold": t,
            "genuine_accept_rate": accepted_genuine / len(genuine_scores),
            "impostor_accept_rate": accepted_impostor / len(impostor_scores),
        })
    return results


def compute_far_frr(genuine_scores, impostor_scores, thresholds):
    far_list, frr_list = [], []
    for t in thresholds:
        fa = sum(s >= t for s in impostor_scores)   # impostor wrongly accepted
        fr = sum(s < t for s in genuine_scores)      # genuine wrongly rejected
        far_list.append(fa / len(impostor_scores))
        frr_list.append(fr / len(genuine_scores))
    return np.array(far_list), np.array(frr_list)


def find_eer(genuine_scores, impostor_scores, steps=THRESHOLD_STEPS):
    all_scores = genuine_scores + impostor_scores
    thresholds = np.linspace(min(all_scores), max(all_scores), steps)
    FAR, FRR = compute_far_frr(genuine_scores, impostor_scores, thresholds)

    eer_idx = np.argmin(np.abs(FAR - FRR))
    eer = (FAR[eer_idx] + FRR[eer_idx]) / 2
    eer_threshold = thresholds[eer_idx]
    return eer, eer_threshold, FAR, FRR, thresholds


def plot_score_distribution(genuine_scores, impostor_scores, name, out_name):
    plt.figure()
    plt.hist(genuine_scores, bins=30, alpha=0.6, label="Genuine")
    plt.hist(impostor_scores, bins=30, alpha=0.6, label="Impostor")
    plt.xlabel("Match Score")
    plt.ylabel("Frequency")
    plt.legend()
    plt.title(f"{name}: Genuine vs Impostor Score Distribution")
    plt.savefig(OUTPUTS_DIR / out_name)
    plt.close()


def plot_roc_det(FAR, FRR, eer, eer_idx, name, out_prefix):
    GAR = 1 - FRR

    plt.figure()
    plt.plot(FAR, GAR)
    plt.xlabel("False Acceptance Rate (FAR)")
    plt.ylabel("Genuine Accept Rate (1 - FRR)")
    plt.title(f"{name}: ROC Curve")
    plt.savefig(OUTPUTS_DIR / f"{out_prefix}_roc.png")
    plt.close()

    plt.figure()
    plt.plot(FAR, FRR)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("FAR (log scale)")
    plt.ylabel("FRR (log scale)")
    plt.title(f"{name}: DET Curve")
    plt.scatter([FAR[eer_idx]], [FRR[eer_idx]], color="red", label=f"EER = {eer:.2%}")
    plt.legend()
    plt.savefig(OUTPUTS_DIR / f"{out_prefix}_det.png")
    plt.close()
