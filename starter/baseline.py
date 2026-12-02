"""Train-only preprocessing and a fixed-C pixel baseline, validation by default."""
import argparse
import csv
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from make_manifest import manifest_digest, validate_manifest


def run(data_root, manifest, out, split="validation"):
    root, out, manifest = Path(data_root), Path(out), Path(manifest)
    if split not in ("validation", "test"):
        raise ValueError("Evaluation split must be validation or test")
    manifest_sha256 = manifest_digest(manifest)
    sidecar = manifest.with_suffix(".json")
    if sidecar.exists():
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        if metadata.get("manifest_sha256") != manifest_sha256:
            raise ValueError("Manifest hash mismatch with metadata sidecar")
    with manifest.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    validate_manifest(rows)
    train = [r for r in rows if r["split"] == "train"]
    evaluation = [r for r in rows if r["split"] == split]
    if not train or not evaluation:
        raise ValueError("Missing train or requested evaluation split")
    if set(r["source_id"] for r in train) & set(r["source_id"] for r in evaluation):
        raise ValueError("Source leakage")

    def features(part):
        xs = []
        for row in part:
            path = root / row["image_path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["image_sha256"]:
                raise ValueError(f"Image hash mismatch: {row['image_id']}")
            with Image.open(path) as im:
                im = im.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR)
                xs.append(np.asarray(im, dtype=np.float32).reshape(-1) / 255)
        return np.stack(xs), np.array([int(r["class_id"]) for r in part])

    x_train, y_train = features(train)
    x_eval, y_eval = features(evaluation)
    if set(y_train) != set(y_eval):
        raise ValueError("Train and evaluation must contain the same class set")
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000, random_state=17))
    start = time.perf_counter()
    model.fit(x_train, y_train)
    train_seconds = time.perf_counter() - start
    pred = model.predict(x_eval)
    classes, counts = np.unique(y_train, return_counts=True)
    majority = int(classes[counts.argmax()])
    summary = {"method": "pixels16-logreg", "split": split,
               "n_train": len(train), "n_eval": len(evaluation),
               "balanced_accuracy": float(balanced_accuracy_score(y_eval, pred)),
               "constant_balanced_accuracy": float(balanced_accuracy_score(y_eval, np.full_like(y_eval, majority))),
               "confusion_matrix": confusion_matrix(y_eval, pred, labels=sorted(set(y_train))).tolist(),
               "class_ids": sorted(int(v) for v in set(y_train)),
               "train_seconds": train_seconds, "C": 1,
               "manifest_sha256": manifest_sha256}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out / "model.pkl").open("wb") as f:
        pickle.dump(model, f)
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["run_id", "method", "seed", "split", "image_id", "source_id", "class_id",
                  "transform", "level", "y_true", "y_pred", "correct", "eligible"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row, truth, guess in zip(evaluation, y_eval, pred):
            writer.writerow({"run_id": "M0-pixels", "method": "pixels16-logreg", "seed": 17,
                             "split": split, "image_id": row["image_id"], "source_id": row["source_id"],
                             "class_id": int(truth), "transform": "clean", "level": 0,
                             "y_true": int(truth), "y_pred": int(guess),
                             "correct": int(truth == guess), "eligible": 1})
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results/baseline"))
    p.add_argument("--split", choices=("validation", "test"), default="validation")
    args = p.parse_args()
    print(json.dumps(run(args.data_root, args.manifest, args.out, args.split), indent=2))
