"""
security.py — TASK 8: Privacy, Security, and Protection of Biometric Data

Three concrete protections on top of the pipeline:
  1. File permission lockdown (owner-only read/write)
  2. Fernet encryption of stored templates
  3. Cancelable biometrics (BioHashing-style): a keyed, non-invertible
     transform so a leaked template can be "revoked" by changing the
     key — the real face/fingerprint is never exposed and never changes.
"""
import os
import pickle
import stat

import numpy as np
from cryptography.fernet import Fernet


def lock_file_permissions(filepath):
    """Owner-only read/write. (Linux/macOS; no-op meaning differs on Windows.)"""
    os.chmod(filepath, stat.S_IRUSR | stat.S_IWUSR)
    return oct(os.stat(filepath).st_mode)[-3:]


def encrypt_templates(pkl_path, enc_path, key=None):
    """Encrypts a pickled templates file with Fernet. Returns the key —
    store this separately from the encrypted file in any real deployment."""
    key = key or Fernet.generate_key()
    cipher = Fernet(key)

    with open(pkl_path, "rb") as f:
        raw_data = f.read()

    encrypted = cipher.encrypt(raw_data)
    with open(enc_path, "wb") as f:
        f.write(encrypted)

    return key


def decrypt_templates(enc_path, key):
    cipher = Fernet(key)
    with open(enc_path, "rb") as f:
        decrypted = cipher.decrypt(f.read())
    return pickle.loads(decrypted)


def cancelable_transform(template, user_key, output_dim=None):
    """Projects the template into a new space using a user-specific random
    projection matrix seeded by user_key. Non-invertible without the key,
    and revocable by simply changing user_key."""
    output_dim = output_dim or len(template)
    rng = np.random.default_rng(seed=user_key)
    projection_matrix = rng.normal(size=(output_dim, len(template)))
    transformed = projection_matrix @ template
    return (transformed > np.median(transformed)).astype(int)
