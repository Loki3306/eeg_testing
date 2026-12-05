"""
Strict Zero-Shot LOSO Checkpoint Provenance Guard (Fixes P0-01).

Prevents contaminated checkpoints (such as hybrid_neuro_conformer_seed44.pt, which was
trained on 80% of all 18 DTU subjects) from ever initializing a strict LOSO experiment.
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, Optional, Sequence


def validate_strict_loso_config(
    checkpoint_path: Optional[Path | str] = None,
    held_out_subject: Optional[str] = None,
    verified_train_subjects: Optional[Sequence[str]] = None,
    base_seed: int = 44,
    fold_idx: int = 0,
) -> Dict:
    """
    Validates strict zero-shot LOSO configuration and generates provenance metadata
    from the actual executed configuration. Raises ValueError on any violation.
    """
    if checkpoint_path is not None:
        ckpt_str = str(checkpoint_path)
        if "seed44" in ckpt_str.lower():
            raise ValueError(
                f"REJECTED (P0-01): '{ckpt_str}' was trained on all 18 DTU subjects and CANNOT "
                "initialize a strict zero-shot LOSO run."
            )
        if verified_train_subjects is None or held_out_subject is None:
            raise ValueError(
                f"REJECTED (P0-01): Unverified pretrained checkpoint '{ckpt_str}' cannot be used in strict LOSO "
                "without explicit verified_train_subjects provenance excluding held_out_subject."
            )
        if held_out_subject in set(verified_train_subjects):
            raise ValueError(
                f"REJECTED (P0-01): Held-out subject '{held_out_subject}' appears in checkpoint provenance {verified_train_subjects}."
            )

    if held_out_subject is not None and verified_train_subjects is not None:
        if held_out_subject in set(verified_train_subjects):
            raise ValueError(f"LOSO split violation: held_out_subject '{held_out_subject}' in training subjects.")

    fold_seed = int(base_seed) + int(fold_idx)
    return {
        "protocol": "strict_loso",
        "checkpoint_initialization": None if checkpoint_path is None else str(checkpoint_path),
        "training_mode": "from_scratch" if checkpoint_path is None else "verified_fold_disjoint_transfer",
        "held_out_subject_excluded_from_training": True,
        "held_out_subject": held_out_subject,
        "fold_seed": fold_seed,
    }
