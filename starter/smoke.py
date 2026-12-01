"""Offline infrastructure smoke test on synthetic images, not course results."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from baseline import run
from make_manifest import CLASSES, build_manifest, write_manifest
from protocol import eight_gaussians, paired_stratified_interval


def synthetic_pet(root):
    root = Path(root)
    (root / "images").mkdir(parents=True)
    (root / "annotations/trimaps").mkdir(parents=True)
    trainval, test = [], []
    rng = np.random.default_rng(2026)
    for label, name in enumerate(CLASSES):
        for i in range(12):
            image_id = f"{name}_{i+1}"
            (trainval if i < 8 else test).append(f"{image_id} {label+1} 1 {label+1}")
            pixels = rng.integers(0, 20, (24, 24, 3), dtype=np.uint8)
            pixels[4:20, 4:20, label % 3] = 90 + label * 40
            if label == 3:
                pixels[8:16, :, 1] = 220
            Image.fromarray(pixels).save(root / "images" / f"{image_id}.jpg")
            mask = np.full((24, 24), 2, dtype=np.uint8)
            mask[3:21, 3:21] = 3
            mask[4:20, 4:20] = 1
            Image.fromarray(mask).save(root / "annotations/trimaps" / f"{image_id}.png")
    (root / "annotations/trainval.txt").write_text("\n".join(trainval), encoding="utf-8")
    (root / "annotations/test.txt").write_text("\n".join(test), encoding="utf-8")


def smoke(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="atlas-smoke-") as tmp:
        root = Path(tmp) / "pets"
        synthetic_pet(root)
        rows = build_manifest(root, counts=(5, 3, 4))
        assert rows == build_manifest(root, counts=(5, 3, 4))
        write_manifest(rows, out / "manifest.csv", {"synthetic": True})
        summary = run(root, out / "manifest.csv", out / "baseline")
        assert np.isfinite(summary["balanced_accuracy"])
    points, _ = eight_gaussians()
    assert points.shape == (1024, 2)
    ci = paired_stratified_interval([0] * 16, np.repeat(range(4), 4), list(range(16)))
    assert ci["effect"] == 0 and ci["ci95"] == [0, 0]
    result = {"status": "passed", "data": "synthetic only", "baseline": summary,
              "paired_zero_control": ci}
    (out / "smoke_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/smoke"))
    args = p.parse_args()
    print(json.dumps(smoke(args.out), indent=2))
