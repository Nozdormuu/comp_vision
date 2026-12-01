"""Small measurement helpers. Student learning operators are not implemented here."""
import hashlib
import numpy as np


def stable_seed(*parts):
    """Independent from Python's randomized hash and from training RNG state."""
    import json
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big")


def eight_gaussians(n=1024, seed=2026):
    if n <= 0:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    angles = np.arange(8) * (2 * np.pi / 8)
    centers = 2 * np.column_stack([np.cos(angles), np.sin(angles)])
    component = rng.integers(0, 8, n)
    points = centers[component] + rng.normal(0, 0.1, (n, 2))
    return points.astype(np.float32), centers.astype(np.float32)


def paired_stratified_interval(differences, labels, source_ids, repeats=2000, seed=2026):
    """Conditional-on-models CI of the macro average paired difference.

    One row per independent source image. Collapse seeds and transformation levels
    before calling. Known related images need a cluster bootstrap instead.
    """
    d = np.asarray(differences, dtype=float)
    y = np.asarray(labels)
    ids = list(source_ids)
    if d.ndim != 1 or y.ndim != 1 or not len(d) or len(d) != len(y) or len(d) != len(ids):
        raise ValueError("Expected equally sized, non-empty 1D inputs")
    if not np.isfinite(d).all():
        raise ValueError("Differences must be finite")
    if len(set(ids)) != len(ids):
        raise ValueError("One row per independent source_id is required")
    if repeats < 100:
        raise ValueError("Use at least 100 bootstrap repeats")
    groups = [np.flatnonzero(y == label) for label in np.unique(y)]
    if any(len(idx) < 2 for idx in groups):
        raise ValueError("Need at least two source images per class")
    effect = float(np.mean([d[idx].mean() for idx in groups]))
    rng = np.random.default_rng(seed)
    sampled = np.zeros(repeats)
    for idx in groups:
        draws = rng.choice(idx, size=(repeats, len(idx)), replace=True)
        sampled += d[draws].mean(axis=1) / len(groups)
    lo, hi = np.quantile(sampled, [0.025, 0.975])
    return {"effect": effect, "ci95": [float(lo), float(hi)],
            "n_sources": len(d), "n_classes": len(groups), "repeats": repeats,
            "interpretation": "conditional on the trained models; image sampling only"}
