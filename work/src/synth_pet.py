import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from common import CLASS_NAMES

_CLASS_COLORS = [
    (200, 160, 90),
    (120, 120, 200),
    (150, 110, 80),
    (90, 90, 90),
]


def _make_image(label, rng, size=72):
    img = np.zeros((size, size, 3), dtype=np.uint8)
    base = rng.integers(0, 30, (size, size, 3), dtype=np.uint8)
    img[:] = base
    cy, cx = size // 2, size // 2
    r = size // 4
    yy, xx = np.mgrid[0:size, 0:size]
    body = ((yy - cy) ** 2 + (xx - cx) ** 2) <= r ** 2
    color = np.array(_CLASS_COLORS[label], dtype=np.uint8)
    img[body] = np.clip(color + rng.integers(-15, 15, (body.sum(), 3)), 0, 255)
    if label == 1:
        img[cy - r:cy + r, cx - 2:cx + 2] = 30
    elif label == 2:
        img[cy - r:cy + r, cx:cx + 3] = 240
    elif label == 3:
        img[cy - 3:cy + 3, cx - 3:cx + 3] = 20
    return img


def _make_mask(size=72):
    cy, cx = size // 2, size // 2
    r = size // 4
    yy, xx = np.mgrid[0:size, 0:size]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    mask = np.full((size, size), 2, dtype=np.uint8)
    mask[dist <= r] = 3
    mask[dist <= r - 3] = 1
    return mask


def build(root, per_class=12, seed=2026):
    root = Path(root)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "annotations" / "trimaps").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    trainval, test = [], []
    for label, name in enumerate(CLASS_NAMES):
        for i in range(per_class + 1):
            image_id = f"{name}_{i + 1}"
            split_list = test if i == per_class else trainval
            split_list.append(f"{image_id} {label + 1} 1 {label + 1}")
            Image.fromarray(_make_image(label, rng)).save(root / "images" / f"{image_id}.jpg")
            Image.fromarray(_make_mask()).save(
                root / "annotations" / "trimaps" / f"{image_id}.png")
    (root / "annotations" / "trainval.txt").write_text("\n".join(trainval) + "\n", encoding="utf-8")
    (root / "annotations" / "test.txt").write_text("\n".join(test) + "\n", encoding="utf-8")
    return root


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-class", type=int, default=12)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    build(args.out, args.per_class, args.seed)
    print(f"синтетический набор готов: {args.out}")
