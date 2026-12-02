"""Build a deterministic Pet subset from official split lists, without leakage."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from PIL import Image

CLASSES = ("Abyssinian", "Bengal", "beagle", "pug")
COUNTS = {"standard": (60, 20, 40), "compact": (30, 10, 20)}
FIELDS = ("image_id", "source_id", "class_name", "class_id", "split",
          "image_path", "mask_path", "image_sha256", "mask_sha256")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest_digest(path):
    data = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


def read_list(path):
    ids = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            ids.append(line.split()[0])
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate image_id in {path}")
    return ids


def validate_manifest(rows):
    """Check identities and split integrity without opening held-out images.

    Related photos may share a source_id within a split, but never across splits.
    SHA-256 checks here detect exact file duplicates, not perceptual similarity.
    """
    if not rows:
        raise ValueError("Manifest must not be empty")
    seen_images, seen_hashes, source_splits, class_names = set(), set(), {}, {}
    for row in rows:
        if any(key not in row or row[key] is None or str(row[key]).strip() == ""
               for key in FIELDS):
            raise ValueError("Manifest has missing or empty required fields")
        if row["split"] not in ("train", "validation", "test"):
            raise ValueError(f"Unknown split: {row['split']}")
        try:
            class_id = int(row["class_id"])
        except (TypeError, ValueError) as exc:
            raise ValueError("class_id must be a nonnegative integer") from exc
        if str(class_id) != str(row["class_id"]) or class_id < 0:
            raise ValueError("class_id must be a nonnegative integer")
        if class_names.setdefault(class_id, row["class_name"]) != row["class_name"]:
            raise ValueError("Inconsistent class_id/class_name mapping")
        if row["image_id"] in seen_images:
            raise ValueError(f"Duplicate image_id: {row['image_id']}")
        if row["image_sha256"] in seen_hashes:
            raise ValueError(f"Exact duplicate image hash: {row['image_id']}")
        if source_splits.setdefault(row["source_id"], row["split"]) != row["split"]:
            raise ValueError(f"Source leakage: {row['source_id']}")
        for field in ("image_path", "mask_path"):
            path = Path(row[field])
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"{field} must be relative to the dataset root")
        for field in ("image_sha256", "mask_sha256"):
            value = row[field]
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"Invalid SHA-256 in {field}")
        seen_images.add(row["image_id"])
        seen_hashes.add(row["image_sha256"])
    if len(set(class_names.values())) != len(class_names):
        raise ValueError("Inconsistent class_id/class_name mapping")


def build_manifest(data_root, mode="compact", seed=2026, exclude=(), counts=None):
    root = Path(data_root)
    train_n, val_n, test_n = COUNTS[mode] if counts is None else counts
    if min(train_n, val_n, test_n) <= 0:
        raise ValueError("All split counts must be positive")
    tv = read_list(root / "annotations/trainval.txt")
    test = read_list(root / "annotations/test.txt")
    if set(tv) & set(test):
        raise ValueError("Official trainval/test overlap")
    excluded = set(exclude)
    rows, seen_hashes = [], {}

    def rank(image_id):
        return hashlib.sha256(f"{seed}:{image_id}".encode()).hexdigest()

    for class_id, name in enumerate(CLASSES):
        def select(ids):
            return sorted((i for i in ids if i.rsplit("_", 1)[0] == name
                           and i not in excluded), key=rank)
        candidates, candidates_test = select(tv), select(test)
        if len(candidates) < train_n + val_n or len(candidates_test) < test_n:
            raise ValueError(f"Insufficient examples for {name} after exclusions")
        chosen = {"train": candidates[:train_n],
                  "validation": candidates[train_n:train_n + val_n],
                  "test": candidates_test[:test_n]}
        for split, ids in chosen.items():
            for image_id in ids:
                image_path = Path("images") / f"{image_id}.jpg"
                mask_path = Path("annotations/trimaps") / f"{image_id}.png"
                with Image.open(root / image_path) as im, Image.open(root / mask_path) as mask:
                    im.load()
                    mask.load()
                    if im.size != mask.size:
                        raise ValueError(f"Image/mask size mismatch: {image_id}")
                    values = {value for _, value in mask.getcolors(maxcolors=256) or []}
                    if not values or not values <= {1, 2, 3}:
                        raise ValueError(f"Unexpected trimap values for {image_id}: {values}")
                sha = digest(root / image_path)
                if sha in seen_hashes:
                    raise ValueError(f"Exact duplicate: {image_id} and {seen_hashes[sha]}")
                seen_hashes[sha] = image_id
                rows.append({"image_id": image_id, "source_id": image_id,
                             "class_name": name, "class_id": class_id, "split": split,
                             "image_path": image_path.as_posix(), "mask_path": mask_path.as_posix(),
                             "image_sha256": sha, "mask_sha256": digest(root / mask_path)})
    return rows


def write_manifest(rows, path, metadata):
    validate_manifest(rows)
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("Manifest path must end in .csv (metadata uses .json)")
    path.parent.mkdir(parents=True, exist_ok=True)
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(out.getvalue(), encoding="utf-8")
    sidecar = {**metadata, "manifest_sha256": manifest_digest(path), "n": len(rows)}
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    return sidecar


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--mode", choices=COUNTS, default="compact")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--exclude", type=Path)
    p.add_argument("--out", type=Path, default=Path("results/manifest.csv"))
    args = p.parse_args()
    excluded = args.exclude.read_text(encoding="utf-8").split() if args.exclude else []
    rows = build_manifest(args.data_root, args.mode, args.seed, excluded)
    meta = write_manifest(rows, args.out, {"mode": args.mode, "seed": args.seed,
                                          "classes": CLASSES, "excluded": excluded})
    print(json.dumps(meta, indent=2))
