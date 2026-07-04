"""
pipeline.py — runs the whole system end-to-end for one modality, then fuses.

This is the "conductor": it calls data_prep -> preprocessing ->
feature_extraction -> matching -> evaluation for face AND fingerprint
separately, then fusion.py to combine them, then security.py to lock
the results down.
"""
from backend.config import MODALITIES, TEMPLATES_DIR
from backend import data_prep, preprocessing, feature_extraction, matching, evaluation, fusion, security


def run_modality_pipeline(name):
    """TASKS 1-6 for a single modality (face or fingerprint)."""
    cfg = MODALITIES[name]
    print(f"\n=== {name.upper()} ===")

    n_subjects = data_prep.split_modality(cfg)
    print(f"Task 1: {n_subjects} subjects split into enrol/test")

    n_enrol, n_test = preprocessing.preprocess_modality(cfg)
    print(f"Task 2: preprocessed {n_enrol} enrol images, {n_test} test images")

    extractor, templates, templates_path = feature_extraction.build_templates(name, cfg)
    template_dim = len(next(iter(templates.values()))[0])
    print(f"Task 3: built templates for {len(templates)} subjects, {template_dim}-D vectors")

    genuine, impostor = matching.collect_scores(
        extractor, templates, cfg["test_processed"], cfg["image_size"]
    )
    print(f"Task 4: {len(genuine)} genuine comparisons, {len(impostor)} impostor comparisons")
    evaluation.plot_score_distribution(genuine, impostor, name, f"{name}_score_distribution.png")

    sweep = evaluation.threshold_sweep(genuine, impostor)
    print(f"Task 5: swept {len(sweep)} thresholds")

    eer, eer_threshold, FAR, FRR, thresholds = evaluation.find_eer(genuine, impostor)
    eer_idx = (abs(thresholds - eer_threshold)).argmin()
    evaluation.plot_roc_det(FAR, FRR, eer, eer_idx, name, name)
    print(f"Task 6: EER = {eer:.2%} at threshold {eer_threshold:.3f}")

    return {
        "genuine": genuine,
        "impostor": impostor,
        "eer": eer,
        "templates_path": templates_path,
    }


def run_fusion(face_result, fp_result):
    """TASK 7: combine face + fingerprint scores, compare fused EER to each alone."""
    fused_genuine, fused_impostor = fusion.fuse_modalities(
        face_result["genuine"], face_result["impostor"],
        fp_result["genuine"], fp_result["impostor"],
    )
    fused_eer, fused_threshold, FAR, FRR, thresholds = evaluation.find_eer(fused_genuine, fused_impostor)
    eer_idx = (abs(thresholds - fused_threshold)).argmin()
    evaluation.plot_roc_det(FAR, FRR, fused_eer, eer_idx, "fused", "fused")

    print("\n=== FUSION (Task 7) ===")
    print(f"Face-only EER:        {face_result['eer']:.2%}")
    print(f"Fingerprint-only EER: {fp_result['eer']:.2%}")
    print(f"Fused EER:            {fused_eer:.2%}")
    return fused_eer


def run_security_demo(templates_path):
    """TASK 8: permission lock, encryption, cancelable transform demo."""
    print("\n=== SECURITY (Task 8) ===")
    perms = security.lock_file_permissions(templates_path)
    print(f"Task 8.2: file permissions locked to {perms} (owner read/write only)")

    enc_path = templates_path.with_suffix(".enc")
    key = security.encrypt_templates(templates_path, enc_path)
    print(f"Task 8.3: templates encrypted -> {enc_path.name}")

    import pickle
    with open(templates_path, "rb") as f:
        templates = pickle.load(f)
    sample_template = next(iter(templates.values()))[0]

    v1 = security.cancelable_transform(sample_template, user_key=12345)
    v2 = security.cancelable_transform(sample_template, user_key=67890)
    print(f"Task 8.4: cancelable versions differ: {not (v1 == v2).all()}")


def run_full_pipeline():
    face_result = run_modality_pipeline("face")
    fp_result = run_modality_pipeline("fingerprint")
    run_fusion(face_result, fp_result)
    run_security_demo(face_result["templates_path"])


if __name__ == "__main__":
    run_full_pipeline()
