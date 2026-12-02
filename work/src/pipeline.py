import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[1]
STARTER = ROOT / "starter"
MANIFEST = ROOT / "work" / "manifests" / "manifest.csv"
RESULTS = ROOT / "work" / "results"

sys.path.insert(0, str(SRC))
sys.path.insert(0, str(STARTER))

try:
    import certifi
    import os as _os
    for _v in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        _os.environ.setdefault(_v, certifi.where())
except ImportError:
    pass

from common import read_manifest, subset_hash, sha256_file, sha256_manifest


def _rows_by_split(rows, split):
    return [r for r in rows if r["split"] == split]


def ensure_manifest(data_root, mode="compact", exclude=None):
    if MANIFEST.exists():
        return read_manifest(MANIFEST)
    from make_manifest import build_manifest, write_manifest, CLASSES
    excl = exclude or []
    rows = build_manifest(data_root, mode=mode, exclude=excl)
    write_manifest(rows, MANIFEST, {"mode": mode, "seed": 2026,
                                    "classes": list(CLASSES), "excluded": excl})
    return rows


def _load_arrays(dataset):
    images, masks, labels, ids = [], [], [], []
    for i in range(len(dataset)):
        item = dataset[i]
        images.append(item["image"])
        masks.append(item["mask"])
        labels.append(item["class_id"])
        ids.append(item["image_id"])
    return (np.stack(images), np.stack(masks), np.array(labels), ids)


def _load_original_rows(data_root, rows):
    from m0_dataset import load_original_image, load_trimap

    images, masks = [], []
    for row in rows:
        if sha256_file(Path(data_root) / row["image_path"]) != row["image_sha256"]:
            raise ValueError(f"хеш изображения не совпал: {row['image_id']}")
        images.append(load_original_image(Path(data_root) / row["image_path"]))
        masks.append(load_trimap(Path(data_root) / row["mask_path"]))
    labels = np.array([int(row["class_id"]) for row in rows])
    ids = [row["image_id"] for row in rows]
    sources = [row["source_id"] for row in rows]
    return images, masks, labels, ids, sources


def _split_original(data_root, split):
    rows = [row for row in read_manifest(MANIFEST) if row["split"] == split]
    return (rows, *_load_original_rows(data_root, rows))


def _mode():
    return json.loads((ROOT / "work" / "manifests" / "manifest.json").read_text(encoding="utf-8"))["mode"]


def write_atlas(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["run_id", "method", "seed", "split", "subset_hash", "transform",
              "level", "metric", "value", "n_sources", "train_steps",
              "train_seconds", "inference_ms", "notes"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})


def write_predictions(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["run_id", "method", "seed", "split", "image_id", "source_id",
              "class_id", "transform", "level", "y_true", "y_pred", "correct", "eligible",
              "common_eligible"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})


def stage_m0(data_root, mode="compact"):
    from m0_dataset import PetDataset, batch_shapes, verify_no_leakage, manifest_matches_sidecar
    rows = ensure_manifest(data_root, mode)
    verify_no_leakage(rows)
    ds = PetDataset(data_root, MANIFEST, split="train", verify_hash=True)
    shapes = batch_shapes(ds, 12)
    from m0_dataset import load_original_image

    hashes, exact = {}, []
    for row in rows:
        digest = sha256_file(Path(data_root) / row["image_path"])
        if digest != row["image_sha256"]:
            raise ValueError(f"хеш изображения не совпал: {row['image_id']}")
        if digest in hashes:
            exact.append({"image_id": row["image_id"], "matches": hashes[digest]})
        hashes[digest] = row["image_id"]
    signatures = {}
    for row in rows:
        image = load_original_image(Path(data_root) / row["image_path"])
        from m0_dataset import preprocess_image
        gray = preprocess_image(image, 16).mean(axis=0)
        signatures[row["image_id"]] = gray > gray.mean()
    near = []
    for i, left in enumerate(rows):
        for right in rows[i + 1:]:
            distance = int(np.count_nonzero(
                signatures[left["image_id"]] != signatures[right["image_id"]]))
            if distance <= 12:
                near.append({"left_id": left["image_id"], "right_id": right["image_id"],
                             "left_split": left["split"], "right_split": right["split"],
                             "hamming_16x16": distance})
    near.sort(key=lambda row: (row["hamming_16x16"], row["left_id"], row["right_id"]))
    report = {
        "n_total": len(rows),
        "sizes": {s: len(_rows_by_split(rows, s)) for s in ("train", "validation", "test")},
        "batch_shapes": shapes,
        "manifest_sha256": sha256_manifest(MANIFEST),
        "sidecar_ok": manifest_matches_sidecar(MANIFEST),
        "subset_hash": subset_hash(r["source_id"] for r in rows),
        "image_hash_verified": True,
        "exact_duplicates": exact,
        "near_duplicate_rule": "16x16 grayscale aHash, Hamming <= 12; candidates, not proof of a series",
        "near_duplicate_candidates": len(near),
        "near_duplicate_cross_split": sum(row["left_split"] != row["right_split"] for row in near),
    }
    out = RESULTS / "M0"
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    with open(out / "duplicate_candidates.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["left_id", "right_id", "left_split",
                                               "right_split", "hamming_16x16"])
        writer.writeheader()
        writer.writerows(near)
    return report


def _train_classifier(data_root, epochs=10, augment_shift=0.0, seed=17):
    import torch
    from m0_dataset import PetDataset
    from m1_conv import CnnClassifier, count_parameters
    from train_utils import make_loader, set_seed, balanced_accuracy
    from m4_contrastive import random_shift

    set_seed(seed)
    train = PetDataset(data_root, MANIFEST, "train", verify_hash=True)
    val = PetDataset(data_root, MANIFEST, "validation")
    xtr, _, ytr, _ = _load_arrays(train)
    xva, _, yva, _ = _load_arrays(val)

    model = CnnClassifier(num_classes=4)
    aug_rng = np.random.default_rng(seed + 7919)

    def augment(batch):
        if augment_shift <= 0:
            return batch
        out = np.stack([random_shift(im, augment_shift, aug_rng) for im in batch.numpy()])
        return torch.as_tensor(out.astype(np.float32))

    def validation_predictions():
        model.eval()
        predictions = []
        xva_t = torch.as_tensor(xva, dtype=torch.float32)
        with torch.no_grad():
            for start in range(0, len(xva_t), 64):
                predictions.append(model(xva_t[start:start + 64]).argmax(1).numpy())
        return np.concatenate(predictions)

    import torch.nn as nn
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    loader = list(make_loader(xtr, ytr, batch_size=32, seed=seed))
    history, val_history = [], []
    train_seconds, train_steps = 0.0, 0
    for _ in range(epochs):
        total = 0.0
        model.train()
        for xb, yb in loader:
            started = time.perf_counter()
            xb = augment(xb)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            train_seconds += time.perf_counter() - started
            train_steps += 1
            total += float(loss.item()) * len(yb)
        history.append(total / len(ytr))
        epoch_pred = validation_predictions()
        val_history.append(balanced_accuracy(yva, epoch_pred, 4))

    pred = validation_predictions()
    acc = balanced_accuracy(yva, pred, 4)
    return {"history": history, "val_history": val_history,
            "val_balanced_accuracy": acc, "n_params": count_parameters(model),
            "train_steps": train_steps, "train_seconds": train_seconds,
            "train_examples": len(xtr), "encoder": model,
            "pred": pred, "yva": yva, "val_ids": [r["image_id"] for r in val.rows],
            "val_sources": [r["source_id"] for r in val.rows], "optimizer": opt}


def _prediction_rows(y_true, y_pred, image_ids, source_ids, method, run_id, seed=17,
                     split="validation", transform="clean", level=0, eligible=None,
                     common_eligible=None):
    rows = []
    for i, (t, p, iid, sid) in enumerate(zip(y_true, y_pred, image_ids, source_ids)):
        rows.append({"run_id": run_id, "method": method, "seed": seed, "split": split,
                     "image_id": iid, "source_id": sid, "class_id": int(t),
                     "transform": transform, "level": level, "y_true": int(t),
                     "y_pred": int(p), "correct": int(int(t) == int(p)),
                     "eligible": int(eligible[i]) if eligible is not None else 1,
                     "common_eligible": (int(common_eligible[i])
                                         if common_eligible is not None else 1)})
    return rows


def _atlas_row(method, value, n_sources, subset_hash_value, split="validation",
               transform="clean", level=0, run_id="run", seed=17, metric="balanced_accuracy",
               train_steps="", train_seconds="", inference_ms="", notes=""):
    return {"run_id": run_id, "method": method, "seed": seed, "split": split,
            "subset_hash": subset_hash_value, "transform": transform, "level": level,
            "metric": metric, "value": value, "n_sources": n_sources,
            "train_steps": train_steps, "train_seconds": train_seconds,
            "inference_ms": inference_ms, "notes": notes}


def _save_checkpoint(result, path, epochs, augment_shift, seed):
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    model = result["encoder"]
    torch.save({
        "encoder_state": model.encoder.state_dict(),
        "head_state": model.head.state_dict(),
        "optimizer_state": result["optimizer"].state_dict(),
        "config": {"epochs": epochs, "augment_shift": augment_shift, "seed": seed,
                   "arch": "Conv3x3-pad1-ReLU-MaxPool2 x3, GAP, Linear(32,4)",
                   "n_params": result["n_params"]},
        "val_balanced_accuracy": result["val_balanced_accuracy"],
    }, path)
    return str(path)


def _overfit_eight(data_root, seed=17, epochs=100):
    import torch
    from m0_dataset import PetDataset
    from m1_conv import CnnClassifier
    from train_utils import set_seed

    set_seed(seed)
    ds = PetDataset(data_root, MANIFEST, "train", verify_hash=True)
    chosen, counts = [], {}
    for i, row in enumerate(ds.rows):
        label = int(row["class_id"])
        if counts.get(label, 0) < 2:
            chosen.append(i)
            counts[label] = counts.get(label, 0) + 1
    items = [ds[i] for i in chosen]
    x = torch.as_tensor(np.stack([item["image"] for item in items]), dtype=torch.float32)
    y = torch.as_tensor([item["class_id"] for item in items], dtype=torch.long)
    model = CnnClassifier()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    started = time.perf_counter()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    elapsed = time.perf_counter() - started
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(1).numpy()
    return {"image_ids": [item["image_id"] for item in items], "epochs": epochs,
            "updates": epochs, "final_loss": float(loss.item()),
            "train_accuracy": float((pred == y.numpy()).mean()),
            "train_seconds": elapsed}


def _spatial_controls(seed=17):
    import torch
    from m1_conv import shift_image

    rng = np.random.default_rng(seed)
    image = rng.normal(size=(8, 8))
    conv = torch.nn.Conv2d(1, 1, 3, stride=2, padding=1, bias=False)
    with torch.no_grad():
        conv.weight.fill_(1.0)
        source = torch.as_tensor(image[None, None], dtype=torch.float32)
        shifted_two = torch.as_tensor(shift_image(image, 2, 0)[None, None], dtype=torch.float32)
        shifted_one = torch.as_tensor(shift_image(image, 1, 0)[None, None], dtype=torch.float32)
        base = conv(source).numpy()[0, 0]
        two = conv(shifted_two).numpy()[0, 0]
        one = conv(shifted_one).numpy()[0, 0]
    stride2_error = float(np.max(np.abs(two[:, 1:] - base[:, :-1])))
    one_left = shift_image(base, 1, 0)
    one_error = float(np.max(np.abs(one - one_left)))
    pool = torch.nn.MaxPool2d(2)
    impulse = np.zeros((4, 4), dtype=np.float32)
    impulse[0, 1] = 1.0
    with torch.no_grad():
        pooled = pool(torch.as_tensor(impulse[None, None])).numpy()[0, 0]
        pooled_shift = pool(torch.as_tensor(shift_image(impulse, 1, 0)[None, None])).numpy()[0, 0]
    return {"stride2_shift2_interior_max_abs": stride2_error,
            "stride2_shift1_vs_integer_shift_max_abs": one_error,
            "maxpool_shift1_output_difference": float(np.abs(pooled - pooled_shift).sum()),
            "note": "stride 2: input shift 2 -> output shift 1 only on common interior; shift 1 has no exact integer equivalent"}


def stage_m1(data_root, epochs=10):
    import torch
    from m1_conv import check_translation_equivariance
    from m0_perturbations import level_eligible
    from train_utils import balanced_accuracy, time_inference

    rows = read_manifest(MANIFEST)
    val_rows = [r for r in rows if r["split"] == "validation"]
    sh = subset_hash(r["source_id"] for r in val_rows)
    aug_off = _train_classifier(data_root, epochs=epochs, augment_shift=0.0)
    aug_on = _train_classifier(data_root, epochs=epochs, augment_shift=0.05)
    _, originals, raw_masks, yval, val_ids, val_sources = _split_original(data_root, "validation")
    robustness = {}
    robustness_predictions = []
    for name, result in (("no_augmentation", aug_off), ("shift_augmentation", aug_on)):
        entries = []
        clean_pred = None
        for kind in ("clean", "shift", "rotate", "brightness", "blur", "noise"):
            for level in ((0,) if kind == "clean" else (1, 2)):
                pred, acc_full = _eval_on_transform(result["encoder"], originals, yval, val_ids,
                                                    val_sources, kind, level)
                eligible = np.array([level_eligible(mask, image_id, kind, level)
                                     for mask, image_id in zip(raw_masks, val_ids)], dtype=bool)
                if kind == "clean":
                    clean_pred = pred
                acc = (balanced_accuracy(yval[eligible], pred[eligible], 4)
                       if eligible.any() and all((yval[eligible] == c).any() for c in range(4))
                       else float("nan"))
                clean_reference = balanced_accuracy(yval[eligible], clean_pred[eligible], 4)
                entries.append({"transform": kind, "level": level, "balanced_accuracy": acc,
                                "balanced_accuracy_full": acc_full,
                                "clean_balanced_accuracy_same_sources": clean_reference,
                                "delta_pp": (acc - clean_reference) * 100,
                                "n_excluded": int((~eligible).sum())})
                robustness_predictions.extend(_prediction_rows(
                    yval, pred, val_ids, val_sources, f"cnn-{name}", f"M1-{name}", seed=17,
                    transform=kind, level=level, eligible=eligible))
        robustness[name] = entries
    rng = np.random.default_rng(17)
    equiv = check_translation_equivariance(rng.normal(size=(16, 16)), np.ones((3, 3)))
    report = {
        "config": {"epochs": epochs, "batch": 32, "lr": 0.001, "seed": 17},
        "no_augmentation": {"val_balanced_accuracy": aug_off["val_balanced_accuracy"],
                            "n_params": aug_off["n_params"],
                            "final_train_loss": aug_off["history"][-1]},
        "shift_augmentation": {"val_balanced_accuracy": aug_on["val_balanced_accuracy"],
                               "n_params": aug_on["n_params"],
                               "final_train_loss": aug_on["history"][-1]},
        "histories": {"no_augmentation": {"train": aug_off["history"], "validation": aug_off["val_history"]},
                      "shift_augmentation": {"train": aug_on["history"], "validation": aug_on["val_history"]}},
        "robustness": robustness,
        "equivariance": equiv,
        "spatial_controls": _spatial_controls(),
        "overfit_eight": _overfit_eight(data_root),
    }
    out = RESULTS / "M1"
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out.parents[1] / "checkpoints" / "M1_cnn.pt"
    _save_checkpoint(aug_off, checkpoint, epochs=epochs, augment_shift=0.0, seed=17)
    report["checkpoint"] = {"path": "work/checkpoints/M1_cnn.pt",
                            "sha256": sha256_file(checkpoint),
                            "size_bytes": checkpoint.stat().st_size}
    from m0_dataset import preprocess_image
    sample = torch.as_tensor(np.stack([preprocess_image(originals[0])]), dtype=torch.float32)
    report["inference_ms_median"] = time_inference(aug_off["encoder"], sample)
    report["inference_scope"] = "batch=1 forward только по уже preprocessed 64x64; полный system timing — в atlas"
    (out / "cnn_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    preds = []
    for name, result in (("cnn-no-aug", aug_off), ("cnn-shift-aug", aug_on)):
        preds.extend(_prediction_rows(result["yva"], result["pred"], result["val_ids"],
                                     result["val_sources"], name, name, seed=17))
    write_predictions(preds, out / "predictions.csv")
    write_predictions(robustness_predictions, out / "robustness_predictions.csv")
    atlas = []
    for method, result in (("cnn-no-aug", aug_off), ("cnn-shift-aug", aug_on)):
        atlas.append(_atlas_row(
            method, result["val_balanced_accuracy"], len(result["val_ids"]), sh,
            run_id=method, seed=17, train_steps=result["train_steps"],
            train_seconds=result["train_seconds"], inference_ms=report["inference_ms_median"],
            notes=f"params={result['n_params']};train_examples={result['train_examples']}"))
    write_atlas(atlas, out / "atlas_m1.csv")
    return report


def stage_m2(data_root):
    from m0_dataset import PetDataset
    from m2_hog import hog_lite, fit_linear_probe
    train = PetDataset(data_root, MANIFEST, "train")
    val = PetDataset(data_root, MANIFEST, "validation")
    xtr, _, ytr, _ = _load_arrays(train)
    xva, _, yva, xva_ids = _load_arrays(val)
    val_sources = [r["source_id"] for r in val.rows]

    t0 = time.perf_counter()
    ftr = np.stack([hog_lite(im) for im in xtr])
    t_hog = time.perf_counter() - t0
    fva = np.stack([hog_lite(im) for im in xva])

    t0 = time.perf_counter()
    ptr = xtr.reshape(len(xtr), -1)
    pva = xva.reshape(len(xva), -1)
    pixel_extract_seconds = time.perf_counter() - t0
    pix = fit_linear_probe(ptr, ytr, pva, yva)
    hog = fit_linear_probe(ftr, ytr, fva, yva)
    from skimage.feature import hog as library_hog
    library_comparison = []
    for i in range(min(3, len(xtr))):
        gray = xtr[i].mean(axis=0)
        reference = library_hog(gray, orientations=9, pixels_per_cell=(8, 8),
                                cells_per_block=(2, 2), block_norm="L2-Hys",
                                feature_vector=True)
        ours = ftr[i]
        cosine = float(np.dot(ours, reference) /
                       max(np.linalg.norm(ours) * np.linalg.norm(reference), 1e-15))
        library_comparison.append({"image_id": train.rows[i]["image_id"],
                                   "hog_lite_dim": len(ours), "library_dim": len(reference),
                                   "cosine_diagnostic": cosine})
    from train_utils import confusion
    pix_pred = pix["model"].predict(pva)
    hog_pred = hog["model"].predict(fva)
    report = {
        "pixels": {"dim": int(ptr.shape[1]), "C": pix["C"],
                   "val_balanced_accuracy": pix["balanced_accuracy"],
                   "extract_seconds_total": pixel_extract_seconds,
                   "extract_seconds_per_image": pixel_extract_seconds / len(xtr),
                   "confusion_matrix": confusion(yva, pix_pred).tolist()},
        "hog_lite": {"dim": int(ftr.shape[1]), "C": hog["C"],
                     "val_balanced_accuracy": hog["balanced_accuracy"],
                     "extract_seconds_total": t_hog,
                     "extract_seconds_per_image": t_hog / len(xtr),
                     "confusion_matrix": confusion(yva, hog_pred).tolist()},
        "library_hog_comparison": library_comparison,
        "library_hog_note": "skimage uses spatial interpolation and L2-Hys; cosine is diagnostic, not expected equality",
    }
    out = RESULTS / "M2"
    out.mkdir(parents=True, exist_ok=True)
    (out / "hog_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_predictions(
        _prediction_rows(yva, pix_pred, xva_ids, val_sources, "pixels64-logreg", "M2-pix")
        + _prediction_rows(yva, hog_pred, xva_ids, val_sources, "hog-lite", "M2-hog"),
        out / "predictions.csv")
    rows = read_manifest(MANIFEST)
    sh = subset_hash(r["source_id"] for r in rows if r["split"] == "validation")
    write_atlas([
        _atlas_row("pixels64-logreg", pix["balanced_accuracy"], len(yva), sh,
                   run_id="M2-pix", notes=f"dim={ptr.shape[1]}"),
        _atlas_row("hog-lite", hog["balanced_accuracy"], len(yva), sh, run_id="M2-hog",
                   notes=f"dim={ftr.shape[1]},s/img={t_hog/len(xtr):.4f}"),
    ], out / "atlas_m2.csv")
    return report


def stage_m3(data_root, per_class=2):
    from PIL import Image
    from m3_geometry import evaluate_pair_methods

    rows = read_manifest(MANIFEST)

    def pick(split, n):
        chosen = {}
        for r in rows:
            if r["split"] != split:
                continue
            c = int(r["class_id"])
            if len(chosen.setdefault(c, [])) < n:
                with Image.open(Path(data_root) / r["image_path"]) as im:
                    img = np.asarray(im.convert("RGB"))
                chosen[c].append((r["image_id"], img))
        return [pair for items in chosen.values() for pair in items]

    versions = [(10, 0.9, 0.05), (-20, 1.1, 0.10)]
    thresholds = (0.6, 0.75, 0.9)

    def run_split(items, split_name, ratio):
        rows_out = []
        for image_id, img in items:
            for vi, (ang, sc, dx) in enumerate(versions):
                res = evaluate_pair_methods(img, ang, sc, dx, ratio=ratio)
                for method, m in res.items():
                    rows_out.append({"split": split_name, "image_id": image_id,
                                     "version": vi + 1, "method": method,
                                     "n_matches": m["n_matches"],
                                     "inlier_frac_gt": m["inlier_frac_gt"],
                                     "median_err": m["median_err"],
                                     "failed": int(m["failed"])})
        return rows_out

    def summarize(rws, method):
        sub = [r for r in rws if r["method"] == method]
        ok = [r for r in sub if not r["failed"] and r["inlier_frac_gt"] == r["inlier_frac_gt"]]
        fr = [r["inlier_frac_gt"] for r in ok]
        er = [r["median_err"] for r in ok]
        return {"method": method, "n_pairs": len(sub),
                "fail_rate": float(1 - len(ok) / len(sub)) if sub else float("nan"),
                "mean_inlier_frac": float(np.mean(fr)) if fr else float("nan"),
                "median_pair_median_err": float(np.median(er)) if er else float("nan")}

    # Step 1: pick the ratio threshold on the train stand only.
    train_items = pick("train", per_class)
    ratio_scores = {}
    for ratio in thresholds:
        trows = run_split(train_items, "train_stand", ratio)
        r = next(s for s in (summarize(trows, m) for m in ("ratio", "ratio_ransac"))
                 if s["method"] == "ratio")
        ratio_scores[ratio] = r["mean_inlier_frac"]
    frozen = max(thresholds, key=lambda t: (ratio_scores[t] if ratio_scores[t] == ratio_scores[t] else -1))

    # Step 2: frozen ratio is then applied unchanged on train + validation eval sets.
    rows_train = run_split(train_items, "train_stand", frozen)
    rows_val = run_split(pick("validation", per_class), "validation_eval", frozen)
    rows_all = rows_train + rows_val

    train_summary = [summarize(rows_train, m) for m in ("nearest", "ratio", "ratio_ransac")]
    val_summary = [summarize(rows_val, m) for m in ("nearest", "ratio", "ratio_ransac")]

    out = RESULTS / "M3"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "pairs.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["split", "image_id", "version", "method", "n_matches",
                  "inlier_frac_gt", "median_err", "failed"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_all)
    report = {"frozen_ratio": frozen,
              "ratio_selection": {"grid": list(thresholds),
                                  "mean_inlier_frac_on_train_stand": ratio_scores,
                                  "selected_on": "train_stand"},
              "train_stand": train_summary,
              "validation_eval": val_summary,
              "note": f"ratio={frozen} выбран на train-стенде по mean inlier; "
                      "validation_eval — только оценка; inliers по H_gt, tol=3px"}
    (out / "geometry_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _contrastive_once(data_root, epochs, batch, lr, tau, seed):
    import torch
    import torch.nn as nn
    from m0_dataset import PetDataset
    from m1_conv import CnnClassifier
    from m4_contrastive import nt_xent_torch, positive_pair
    from train_utils import make_loader, set_seed

    set_seed(seed)
    train = PetDataset(data_root, MANIFEST, "train")
    val = PetDataset(data_root, MANIFEST, "validation")
    xtr, _, ytr, _ = _load_arrays(train)
    xva, _, yva, _ = _load_arrays(val)
    model = CnnClassifier(num_classes=4)
    proj = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 16))
    opt = torch.optim.Adam(list(model.encoder.parameters()) + list(proj.parameters()), lr=lr)
    rng = np.random.default_rng(seed)
    loader = list(make_loader(xtr, ytr, batch_size=batch, seed=seed))
    model.train(); proj.train()
    train_steps = 0
    started = time.perf_counter()
    for _ in range(epochs):
        for xb, _ in loader:
            first, second = [], []
            for im in xb.numpy():
                a, b = positive_pair(im, rng)
                first.append(a); second.append(b)
            zv = torch.as_tensor(np.stack(first + second), dtype=torch.float32)
            loss = nt_xent_torch(proj(model.features(zv)), temperature=tau)
            opt.zero_grad(); loss.backward(); opt.step()
            train_steps += 1
    model.train_steps = train_steps
    model.train_seconds = time.perf_counter() - started
    model.eval()
    with torch.no_grad():
        ftr = model.features(torch.as_tensor(xtr, dtype=torch.float32)).numpy()
        fva = model.features(torch.as_tensor(xva, dtype=torch.float32)).numpy()
    return model, ftr, fva


def _summary(values):
    v = np.asarray(values, dtype=float)
    return {
        "values": [float(x) for x in v],
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "std": float(v.std()),
        "iqr": float(np.percentile(v, 75) - np.percentile(v, 25)),
        "range": [float(v.min()), float(v.max())],
    }


def stage_m4(data_root, epochs=10, seeds=(17, 29, 43, 53, 61, 71, 83)):
    import pickle
    import torch
    from m0_dataset import PetDataset
    from m1_conv import CnnClassifier
    from m4_contrastive import macro_precision_at_k, embedding_diagnostics
    from m2_hog import fit_linear_probe
    from train_utils import balanced_accuracy, confusion, set_seed

    batch, lr, tau = 32, 3e-3, 0.2
    train = PetDataset(data_root, MANIFEST, "train", verify_hash=True)
    val = PetDataset(data_root, MANIFEST, "validation")
    test = PetDataset(data_root, MANIFEST, "test")
    xtr, _, ytr, xtr_ids = _load_arrays(train)
    xva, _, yva, xva_ids = _load_arrays(val)
    xte, _, yte, xte_ids = _load_arrays(test)
    val_sources = [r["source_id"] for r in val.rows]
    test_sources = [r["source_id"] for r in test.rows]
    out = RESULTS / "M4"
    checkpoints = ROOT / "work" / "checkpoints" / "M4"
    out.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)

    def features(model, arrays):
        model.eval()
        with torch.no_grad():
            return model.features(torch.as_tensor(arrays, dtype=torch.float32)).numpy()

    methods = ("cnn-random-probe", "cnn-supervised-probe", "cnn-contrastive-probe")
    collected = {name: [] for name in methods}
    predictions, artifacts, query_rows, retrieval_rows = [], [], [], []
    for seed in seeds:
        set_seed(seed)
        random_model = CnnClassifier(num_classes=4)
        supervised = _train_classifier(data_root, epochs=epochs, augment_shift=0.0, seed=seed)
        contrastive, _, _ = _contrastive_once(data_root, epochs, batch, lr, tau, seed)
        models = {
            "cnn-random-probe": (random_model, 0, 0.0),
            "cnn-supervised-probe": (supervised["encoder"], supervised["train_steps"],
                                     supervised["train_seconds"]),
            "cnn-contrastive-probe": (contrastive, contrastive.train_steps,
                                      contrastive.train_seconds),
        }
        for name, (model, updates, train_seconds) in models.items():
            ftr = features(model, xtr)
            fva = features(model, xva)
            fte = features(model, xte)
            probe = fit_linear_probe(ftr, ytr, fva, yva)
            pred_val = probe["model"].predict(fva)
            pred_test = probe["model"].predict(fte)
            entry = {
                "seed": seed, "C": probe["C"], "cv_scores": probe["cv_scores"],
                "updates": updates, "train_seconds": train_seconds,
                "val_balanced_accuracy": balanced_accuracy(yva, pred_val, 4),
                "test_balanced_accuracy": balanced_accuracy(yte, pred_test, 4),
                "val_macro_precision@5": macro_precision_at_k(
                    fva, yva, ftr, ytr, xva_ids, xtr_ids, k=5),
                "test_macro_precision@5": macro_precision_at_k(
                    fte, yte, ftr, ytr, xte_ids, xtr_ids, k=5),
                "validation_confusion_matrix": confusion(yva, pred_val).tolist(),
                "embedding_diagnostics": embedding_diagnostics(fva),
            }
            query_records = []
            gallery_ids = np.asarray(xtr_ids)
            retrieval_train = ftr.astype(np.float64)
            gallery_norms = np.linalg.norm(retrieval_train, axis=1)
            for query_index, query_id in enumerate(xva_ids):
                query = fva[query_index].astype(np.float64)
                query_norm = np.linalg.norm(query)
                similarities = (retrieval_train @ query) / (
                    gallery_norms * query_norm + 1e-12)
                order = np.lexsort((gallery_ids, -similarities))
                picked = [int(j) for j in order if xtr_ids[j] != query_id][:5]
                top1_correct = bool(query_norm > 0 and picked and ytr[picked[0]] == yva[query_index])
                precision = (sum(ytr[j] == yva[query_index] for j in picked) / 5
                             if query_norm > 0 else 0.0)
                query_records.append((query_id, query_index, top1_correct, picked,
                                      similarities, precision))
            query_records.sort(key=lambda record: record[0])
            for query_id, query_index, _, picked, similarities, _ in query_records:
                for rank, gallery_index in enumerate(picked, start=1):
                    retrieval_rows.append({"seed": seed, "method": name, "split": "validation",
                                           "query_id": query_id, "query_class": int(yva[query_index]),
                                           "rank": rank, "gallery_id": xtr_ids[gallery_index],
                                           "gallery_class": int(ytr[gallery_index]),
                                           "similarity": float(similarities[gallery_index]),
                                           "relevant": int(ytr[gallery_index] == yva[query_index]),
                                           "refusal": int(np.linalg.norm(fva[query_index]) == 0)})
            for query_index, query_id in enumerate(xte_ids):
                query = fte[query_index].astype(np.float64)
                query_norm = np.linalg.norm(query)
                similarities = (retrieval_train @ query) / (gallery_norms * query_norm + 1e-12)
                order = np.lexsort((gallery_ids, -similarities))
                picked = [int(j) for j in order if xtr_ids[j] != query_id][:5]
                for rank, gallery_index in enumerate(picked, start=1):
                    retrieval_rows.append({"seed": seed, "method": name, "split": "test",
                                           "query_id": query_id, "query_class": int(yte[query_index]),
                                           "rank": rank, "gallery_id": xtr_ids[gallery_index],
                                           "gallery_class": int(ytr[gallery_index]),
                                           "similarity": float(similarities[gallery_index]),
                                           "relevant": int(ytr[gallery_index] == yte[query_index]),
                                           "refusal": int(query_norm == 0)})
            selected = [record for record in query_records if record[2]][:3] + [
                record for record in query_records if not record[2]][:3]
            for query_id, query_index, top1_correct, picked, similarities, precision in selected:
                for rank, gallery_index in enumerate(picked, start=1):
                    query_rows.append({
                        "seed": seed, "method": name, "query_id": query_id,
                        "query_class": int(yva[query_index]),
                        "probe_correct": int(pred_val[query_index] == yva[query_index]),
                        "top1_correct": int(top1_correct), "precision@5": precision,
                        "rank": rank, "gallery_id": xtr_ids[gallery_index],
                        "gallery_class": int(ytr[gallery_index]),
                        "similarity": float(similarities[gallery_index]),
                        "refusal": int(np.linalg.norm(fva[query_index]) == 0)})
            collected[name].append(entry)
            predictions.extend(_prediction_rows(
                yva, pred_val, xva_ids, val_sources, name, f"M4-{seed}", seed=seed))
            predictions.extend(_prediction_rows(
                yte, pred_test, xte_ids, test_sources, name, f"M4-{seed}", seed=seed,
                split="test"))
            probe_path = checkpoints / f"{name}_seed{seed}_probe.pkl"
            with probe_path.open("wb") as f:
                pickle.dump(probe["model"], f)
            weights_path = checkpoints / f"{name}_seed{seed}_encoder.pt"
            torch.save(model.encoder.state_dict(), weights_path)
            for path in (probe_path, weights_path):
                artifacts.append({"path": str(path.relative_to(ROOT)), "seed": seed,
                                  "method": name, "sha256": sha256_file(path),
                                  "size_bytes": path.stat().st_size})
        head_val = supervised["pred"]
        head_test = features(supervised["encoder"], xte)
        with torch.no_grad():
            head_test = supervised["encoder"].head(
                torch.as_tensor(head_test, dtype=torch.float32)).argmax(1).numpy()
        predictions.extend(_prediction_rows(
            yva, head_val, xva_ids, val_sources, "cnn-supervised-head", f"M4-head-{seed}",
            seed=seed))
        predictions.extend(_prediction_rows(
            yte, head_test, xte_ids, test_sources, "cnn-supervised-head", f"M4-head-{seed}",
            seed=seed, split="test"))

    report = {
        "config": {"epochs": epochs, "batch": batch, "lr": lr, "tau": tau,
                   "seeds": list(seeds), "probe_C_selection": "clean-validation (§M4)",
                   "probe_C_grid": [0.1, 1.0, 10.0],
                   "equal_update_rule": f"supervised and contrastive: epochs * ceil({len(train)}/32)"},
        "methods": {},
        "artifacts": artifacts,
        "retrieval_rule": "cosine on raw L2-normalized embeddings; gallery=all train; ties by image_id; self excluded",
        "query_examples_rule": "first 3 successful and first 3 failed validation queries ordered by image_id for each encoder",
    }
    for name, entries in collected.items():
        report["methods"][name] = {
            "per_seed": entries,
            "val_balanced_accuracy": _summary([e["val_balanced_accuracy"] for e in entries]),
            "test_balanced_accuracy": _summary([e["test_balanced_accuracy"] for e in entries]),
            "val_macro_precision@5": _summary([e["val_macro_precision@5"] for e in entries]),
            "test_macro_precision@5": _summary([e["test_macro_precision@5"] for e in entries]),
        }
    contrastive = report["methods"]["cnn-contrastive-probe"]
    report.update({
        "probe_C": collected["cnn-contrastive-probe"][-1]["C"],
        "probe_C_cv_scores": collected["cnn-contrastive-probe"][-1]["cv_scores"],
        "probe_balanced_accuracy": contrastive["val_balanced_accuracy"],
        "probe_balanced_accuracy_median": contrastive["val_balanced_accuracy"]["median"],
        "probe_balanced_accuracy_per_seed": contrastive["val_balanced_accuracy"]["values"],
        "retrieval_precision@5": contrastive["val_macro_precision@5"],
        "retrieval_precision@5_median": contrastive["val_macro_precision@5"]["median"],
        "retrieval_precision@5_per_seed": contrastive["val_macro_precision@5"]["values"],
        "embedding_mean_coord_var": float(np.median([
            e["embedding_diagnostics"]["mean_coord_var"]
            for e in collected["cnn-contrastive-probe"]])),
        "embedding_zero_fraction": float(np.median([
            e["embedding_diagnostics"]["zero_fraction"]
            for e in collected["cnn-contrastive-probe"]])),
    })
    (out / "contrastive_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    write_predictions(predictions, out / "predictions.csv")
    with (out / "query_examples.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["seed", "method", "query_id", "query_class", "probe_correct",
                  "top1_correct", "precision@5", "rank", "gallery_id",
                  "gallery_class", "similarity", "refusal"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(query_rows)
    with (out / "retrieval_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["seed", "method", "split", "query_id", "query_class", "rank",
                  "gallery_id", "gallery_class", "similarity", "relevant", "refusal"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(retrieval_rows)
    sh = subset_hash(val_sources)
    atlas = []
    for name in methods:
        stats = report["methods"][name]
        atlas.append(_atlas_row(
            name, stats["val_balanced_accuracy"]["median"], len(yva), sh,
            run_id="M4-aggregate", seed="median", notes=f"median of {len(seeds)} seeds"))
        atlas.append(_atlas_row(
            name, stats["val_macro_precision@5"]["median"], len(yva), sh,
            run_id="M4-aggregate", seed="median", metric="macro_precision@5",
            notes=f"gallery=train, median of {len(seeds)} seeds"))
    write_atlas(atlas, out / "atlas_m4.csv")
    return report


def stage_m5(data_root, per_class=None):
    from PIL import Image
    from m0_dataset import load_trimap, trimap_to_binary
    from m5_localization import (load_segmenter, predict_animal_mask, animal_confidence,
                                 mask_to_box, foreground_iou, pixel_accuracy, average_precision_05)

    per_class = per_class or {"compact": 5, "standard": 10}[_mode()]
    rows = read_manifest(MANIFEST)
    model, transform, cat_idx, dog_idx = load_segmenter()
    out = RESULTS / "M5"
    out.mkdir(parents=True, exist_ok=True)
    report = {"per_class": per_class,
              "classes_used": "cat+dog -> animal (LR-ASPP COCO_WITH_VOC_LABELS_V1)",
              "note": "бинарная локализация вида, не четырёх пород; модель не U-Net",
              "splits": {}}
    table = []
    for split in ("validation", "test"):
        chosen, seen = [], {}
        for r in rows:
            if r["split"] != split:
                continue
            c = int(r["class_id"])
            if seen.get(c, 0) < per_class:
                seen[c] = seen.get(c, 0) + 1
                chosen.append(r)
        per_image, predictions, ground_truth, baseline_boxes = [], [], {}, []
        for r in chosen:
            with Image.open(Path(data_root) / r["image_path"]) as im:
                img = np.asarray(im.convert("RGB"))
            raw = load_trimap(Path(data_root) / r["mask_path"])
            gt_bin = trimap_to_binary(raw)
            fg, conf = predict_animal_mask(model, transform, img, cat_idx, dog_idx)
            iou = foreground_iou(fg.astype(np.uint8), gt_bin)
            pacc = pixel_accuracy(fg.astype(np.uint8), gt_bin)
            box = mask_to_box(fg)
            gt_box = mask_to_box(gt_bin == 1)
            box_conf = animal_confidence(fg, conf)
            item = {"split": split, "image_id": r["image_id"],
                    "source_id": r["source_id"], "class_id": int(r["class_id"]),
                    "fg_iou": iou, "pixel_acc": pacc, "pred_box": box,
                    "gt_box": gt_box, "conf": box_conf}
            per_image.append(item)
            table.append(item)
            if box is not None:
                predictions.append({"image_id": r["image_id"], "confidence": float(box_conf),
                                    "box": box})
            if gt_box is not None:
                ground_truth[r["image_id"]] = [gt_box]
            H, W = img.shape[:2]
            baseline_boxes.append({"image_id": r["image_id"], "confidence": 1.0,
                                   "box": (0, 0, W, H)})
        valid_ious = [p["fg_iou"] for p in per_image if np.isfinite(p["fg_iou"])]
        valid_pa = [p["pixel_acc"] for p in per_image if np.isfinite(p["pixel_acc"])]
        report["splits"][split] = {
            "n_images": len(per_image),
            "mean_foreground_iou": float(np.mean(valid_ious)) if valid_ious else float("nan"),
            "mean_pixel_accuracy": float(np.mean(valid_pa)) if valid_pa else float("nan"),
            "ap50_pred": average_precision_05(predictions, ground_truth),
            "ap50_whole_frame_baseline": average_precision_05(baseline_boxes, ground_truth),
            "subset_hash": subset_hash(r["source_id"] for r in chosen),
        }
    report.update(report["splits"]["validation"])
    report["n_images"] = report["splits"]["validation"]["n_images"]
    with open(out / "localization.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["split", "image_id", "source_id", "class_id", "fg_iou", "pixel_acc",
                  "pred_box", "gt_box", "conf"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in table:
            row = dict(item)
            row["pred_box"] = json.dumps(row["pred_box"])
            row["gt_box"] = json.dumps(row["gt_box"])
            writer.writerow(row)
    (out / "localization_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    return report


def stage_gen2d(seed=17, gan_updates=500, ddpm_updates=1000):
    import torch
    from protocol import eight_gaussians
    from m7_generative import build_gan, gan_step, modes_covered
    from m8_diffusion import (linear_betas, alpha_bars, forward_diffuse, reverse_step,
                              build_eps_net)
    from train_utils import set_seed
    if not 0 <= gan_updates <= 500 or not 0 <= ddpm_updates <= 1000:
        raise ValueError("лимиты: GAN <= 500, DDPM <= 1000 обновлений")
    set_seed(seed)
    points, centers = eight_gaussians(2048, seed=2026)
    real = torch.as_tensor(points, dtype=torch.float32)
    rng = np.random.default_rng(seed)
    sample_rows = []

    G, D = build_gan()
    opt_d = torch.optim.Adam(D.parameters(), lr=1e-3)
    opt_g = torch.optim.Adam(G.parameters(), lr=1e-3)
    for _ in range(gan_updates):
        idx = rng.integers(0, len(real), 128)
        z = torch.as_tensor(rng.normal(size=(128, 2)), dtype=torch.float32)
        gan_step(D, G, real[idx], z, opt_d, opt_g)
    with torch.no_grad():
        z = torch.as_tensor(rng.normal(size=(1000, 2)), dtype=torch.float32)
        gen = G(z).numpy()
    gan_cov = modes_covered(gen, centers)

    T = 100
    betas = linear_betas(T)
    net = build_eps_net()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(ddpm_updates):
        idx = rng.integers(0, len(real), 128)
        x0 = real[idx].numpy()
        t_idx = rng.integers(1, T + 1, 128)
        eps = rng.normal(size=x0.shape)
        xt = np.stack([forward_diffuse(x0[i], betas, int(t_idx[i]), eps[i])
                       for i in range(len(x0))])
        inp = torch.as_tensor(np.column_stack([xt, t_idx / T]), dtype=torch.float32)
        pred = net(inp)
        loss = ((pred - torch.as_tensor(eps, dtype=torch.float32)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    samples = []
    for sample_idx in range(1000):
        x = rng.normal(size=2).astype(np.float64)
        if sample_idx < 10:
            sample_rows.append({"kind": "trajectory", "sample": sample_idx,
                                "step": T, "x": x[0], "y": x[1]})
        for t in range(T, 0, -1):
            inp = torch.as_tensor([[x[0], x[1], t / T]], dtype=torch.float32)
            with torch.no_grad():
                eps_pred = net(inp).numpy()[0]
            x = reverse_step(x, t, betas, eps_pred, rng=rng)
            if sample_idx < 10:
                sample_rows.append({"kind": "trajectory", "sample": sample_idx,
                                    "step": t - 1, "x": x[0], "y": x[1]})
        samples.append(x)
    samples = np.stack(samples)
    ddpm_cov = modes_covered(samples, centers)
    for kind, values in (("real", points), ("gan", gen), ("ddpm", samples)):
        for sample_idx, point in enumerate(values):
            sample_rows.append({"kind": kind, "sample": sample_idx, "step": 0,
                                "x": float(point[0]), "y": float(point[1])})

    report = {
        "gan": gan_cov, "ddpm": ddpm_cov,
        "updates": {"gan": gan_updates, "ddpm": ddpm_updates},
        "ddpm_final_alpha_bar": float(alpha_bars(betas)[-1]),
        "model_parameters": {"gan_generator": sum(p.numel() for p in G.parameters()),
                             "gan_discriminator": sum(p.numel() for p in D.parameters()),
                             "ddpm_epsilon_net": sum(p.numel() for p in net.parameters())},
        "network_calls_per_generation": {"gan": 1, "ddpm": T},
        "n_generated": 1000, "mode_radius": 0.3, "mode_min_points": 10,
    }
    out = RESULTS / "M7M8"
    out.mkdir(parents=True, exist_ok=True)
    (out / "gen2d_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    with open(out / "gen2d_samples.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["kind", "sample", "step", "x", "y"])
        writer.writeheader()
        writer.writerows(sample_rows)
    return report


def _m6_measure(seed=17):
    from m6_attention import (permutation_equivariance_check, mean_pool_invariance,
                              position_sensitivity, distill_kl, patchify)

    rng = np.random.default_rng(seed)
    err_perm, out1, out2 = permutation_equivariance_check(rng, T=16, d=32)
    err_mean = mean_pool_invariance(out1, out2)
    err_pos = position_sensitivity(rng, T=16, d=32)

    teacher = [4.0, 2.0, 1.0, 0.5]
    student = [3.0, 2.5, 1.0, 0.5]
    kl_t1 = distill_kl(teacher, student, T=1.0)
    kl_t4 = distill_kl(teacher, student, T=4.0)

    return {
        "permutation_equivariance_max_abs": err_perm,
        "mean_pool_invariance_max_abs": err_mean,
        "position_sensitivity_max_abs": err_pos,
        "patchify_tokens_64_patch8": int(patchify(np.zeros((64, 64, 3)), patch=8).shape[0]),
        "distill_teacher_logits": teacher,
        "distill_student_logits": student,
        "distill_kl": kl_t1,
        "distill_t2_kl_T4": kl_t4,
        "seed": seed,
        "note": ("эквивариантность и инвариантность среднего на случайных весах; "
                 "чувствительность к перестановке содержимого при фиксированных позициях; "
                 "дистилляция на четырёх логитах"),
    }


def stage_m6(seed=17):
    report = _m6_measure(seed)
    out = RESULTS / "M6"
    out.mkdir(parents=True, exist_ok=True)
    (out / "attention_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _eval_on_transform(model, x, y, ids, sources, kind, level, num_classes=4):
    import torch
    from m0_dataset import preprocess_image
    from m0_perturbations import apply as apply_pert
    from train_utils import balanced_accuracy

    xd = np.stack([preprocess_image(apply_pert(im, iid, kind, level))
                   for im, iid in zip(x, ids)]).astype(np.float32)
    model.eval()
    preds = []
    xt = torch.as_tensor(xd, dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, len(xt), 64):
            preds.append(model(xt[start:start + 64]).argmax(1).numpy())
    pred = np.concatenate(preds)
    return pred, balanced_accuracy(y, pred, num_classes)


def _macro_by_class(diffs, labels):
    per = {}
    for c in sorted(set(labels.tolist())):
        mask = labels == c
        per[int(c)] = float(diffs[mask].mean())
    return per, float(np.mean(list(per.values())))


def _series_assignments(candidates, source_ids):
    parent = {source_id: source_id for source_id in source_ids}

    def find(source_id):
        while parent[source_id] != source_id:
            parent[source_id] = parent[parent[source_id]]
            source_id = parent[source_id]
        return source_id

    for row in candidates:
        left, right = row["left_id"], row["right_id"]
        if left not in parent or right not in parent:
            continue
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)
    roots = {source_id: find(source_id) for source_id in source_ids}
    labels = {root: f"series-{index:03d}" for index, root in enumerate(sorted(set(roots.values())))}
    return {source_id: labels[roots[source_id]] for source_id in source_ids}


def _cluster_bootstrap(diffs, labels, groups, repeats=2000, seed=2026):
    import numpy as np
    d = np.asarray(diffs, float)
    y = np.asarray(labels)
    g = np.asarray(groups)
    uniq = sorted(set(g.tolist()))
    cluster_ids = np.array(uniq, dtype=object)
    cluster_diff = np.array([d[g == c].mean() for c in uniq])
    cluster_lab = np.array([y[g == c][0] for c in uniq])
    rng = np.random.default_rng(seed)
    sampled = np.zeros(repeats)
    for lab in sorted(set(cluster_lab.tolist())):
        idx = np.flatnonzero(cluster_lab == lab)
        if len(idx) < 2:
            return None
        draws = rng.choice(idx, size=(repeats, len(idx)), replace=True)
        sampled += cluster_diff[draws].mean(axis=1) / len(set(cluster_lab.tolist()))
    lo, hi = np.quantile(sampled, [0.025, 0.975])
    eff, _ = _macro_by_class(diffs, labels)
    return {"effect": eff, "ci95": [float(lo), float(hi)],
            "n_clusters": len(uniq), "repeats": repeats,
            "interpretation": "cluster bootstrap, conditional on trained models"}


def stage_m9(data_root, family="shift", seeds=(17, 29, 43), epochs=40):
    from protocol import paired_stratified_interval
    from m0_perturbations import level_eligible
    from train_utils import set_seed

    test_rows, originals, raw_masks, yte, te_ids, te_sources = _split_original(data_root, "test")
    levels = (1, 2)
    elig = np.array([[level_eligible(mask, image_id, family, level)
                      for level in levels] for mask, image_id in zip(raw_masks, te_ids)],
                    dtype=bool)
    common_eligible = elig.all(axis=1)
    main_indices = np.flatnonzero(common_eligible)
    main_sources = [te_sources[i] for i in main_indices]
    labels_main = yte[main_indices]
    duplicate_path = RESULTS / "M0" / "duplicate_candidates.csv"
    if not duplicate_path.exists():
        raise FileNotFoundError("сначала выполните M0: нужен duplicate_candidates.csv")
    with duplicate_path.open(newline="", encoding="utf-8") as handle:
        candidates = list(csv.DictReader(handle))
    class_by_source = dict(zip(te_sources, yte))
    candidates = [row for row in candidates
                  if row["left_id"] in class_by_source and row["right_id"] in class_by_source
                  and class_by_source[row["left_id"]] == class_by_source[row["right_id"]]]
    cluster_assignments = _series_assignments(candidates, main_sources)
    cluster_groups = np.array([cluster_assignments[source] for source in main_sources])
    has_clusters = len(set(cluster_groups)) < len(main_sources)
    predictions = []
    per_seed_dirty, per_seed_clean = [], []
    per_seed_dirty_full, per_seed_clean_full = [], []
    per_seed_training = []
    correctness = {}

    for seed in seeds:
        set_seed(seed)
        for cond, aug in (("A", 0.0), ("B", 0.05)):
            result = _train_classifier(data_root, epochs=epochs, augment_shift=aug, seed=seed)
            model = result["encoder"]
            per_seed_training.append({"seed": seed, "condition": cond,
                                      "updates": result["train_steps"],
                                      "train_seconds": result["train_seconds"]})
            clean_pred, _ = _eval_on_transform(
                model, originals, yte, te_ids, te_sources, family, 0)
            distorted = np.zeros((len(yte), len(levels)))
            predictions.extend(_prediction_rows(
                yte, clean_pred, te_ids, te_sources, f"M9-{cond}", f"M9-{cond}-{seed}",
                seed=seed, split="test", transform="clean", level=0,
                eligible=common_eligible, common_eligible=common_eligible))
            for level_idx, level in enumerate(levels):
                pred, _ = _eval_on_transform(
                    model, originals, yte, te_ids, te_sources, family, level)
                distorted[:, level_idx] = (pred == yte).astype(float)
                predictions.extend(_prediction_rows(
                    yte, pred, te_ids, te_sources, f"M9-{cond}", f"M9-{cond}-{seed}",
                    seed=seed, split="test", transform=family, level=level,
                    eligible=elig[:, level_idx], common_eligible=common_eligible))
            correctness[(seed, cond)] = {"clean": (clean_pred == yte).astype(float),
                                         "distorted": distorted}

        dirty = correctness[(seed, "B")]["distorted"].mean(axis=1) - \
            correctness[(seed, "A")]["distorted"].mean(axis=1)
        clean = correctness[(seed, "B")]["clean"] - correctness[(seed, "A")]["clean"]
        per_seed_dirty.append(_macro_by_class(dirty[main_indices], labels_main)[1])
        per_seed_clean.append(_macro_by_class(clean[main_indices], labels_main)[1])
        per_seed_dirty_full.append(_macro_by_class(dirty, yte)[1])
        per_seed_clean_full.append(_macro_by_class(clean, yte)[1])

    def collect(key, indices):
        values = []
        for i in indices:
            source_diffs = []
            for seed in seeds:
                if key == "distorted":
                    diff = correctness[(seed, "B")][key][i].mean() - \
                        correctness[(seed, "A")][key][i].mean()
                else:
                    diff = correctness[(seed, "B")][key][i] - correctness[(seed, "A")][key][i]
                source_diffs.append(diff)
            values.append(float(np.mean(source_diffs)))
        return np.array(values)

    diff_dirty = collect("distorted", main_indices)
    diff_clean = collect("clean", main_indices)
    diff_dirty_full = collect("distorted", np.arange(len(yte)))
    diff_clean_full = collect("clean", np.arange(len(yte)))

    def interval(diffs, labels, sources):
        if not all((labels == c).sum() >= 2 for c in range(4)):
            return None, "недостаточно данных: в классе < 2 независимых фото"
        return paired_stratified_interval(
            diffs, labels, sources, repeats=2000, seed=2026), None

    ci_dirty, err_dirty = interval(diff_dirty, labels_main, main_sources)
    ci_clean, err_clean = interval(diff_clean, labels_main, main_sources)
    ci_dirty_full, _ = interval(diff_dirty_full, yte, te_sources)
    ci_clean_full, _ = interval(diff_clean_full, yte, te_sources)
    if has_clusters and ci_dirty is not None and ci_clean is not None:
        ci_dirty = _cluster_bootstrap(diff_dirty, labels_main, cluster_groups)
        ci_clean = _cluster_bootstrap(diff_clean, labels_main, cluster_groups)
    macro_dirty, macro_dirty_eff = _macro_by_class(diff_dirty, labels_main)
    macro_clean, macro_clean_eff = _macro_by_class(diff_clean, labels_main)
    macro_dirty_full, macro_dirty_full_eff = _macro_by_class(diff_dirty_full, yte)
    macro_clean_full, macro_clean_full_eff = _macro_by_class(diff_clean_full, yte)
    report = {
        "family": family, "seeds": list(seeds), "epochs": epochs,
        "protocol_status": "post-test corrective/exploratory; original freeze is not independently evidenced",
        "primary_metric": "paired B-A, both levels averaged within photo on common eligible source set, macro over classes",
        "eligibility_rule": "source is eligible only when both levels preserve >=90% foreground",
        "excluded_level_fraction": float((~elig).mean()),
        "excluded_image_fraction": float((~common_eligible).mean()),
        "n_sources_main": len(main_sources),
        "n_sources_full": len(te_sources),
        "per_seed_effects_distorted": per_seed_dirty,
        "per_seed_effects_clean": per_seed_clean,
        "per_seed_effects_distorted_full": per_seed_dirty_full,
        "per_seed_effects_clean_full": per_seed_clean_full,
        "seed_effect_range_distorted": [min(per_seed_dirty), max(per_seed_dirty)],
        "sign_consistent_distorted": len(set(np.sign(per_seed_dirty).tolist())) == 1,
        "paired_interval_distorted": ci_dirty,
        "paired_interval_clean": ci_clean,
        "paired_interval_distorted_full": ci_dirty_full,
        "paired_interval_clean_full": ci_clean_full,
        "macro_effect_per_class_distorted": macro_dirty,
        "macro_effect_per_class_clean": macro_clean,
        "macro_effect_distorted": macro_dirty_eff,
        "macro_effect_clean": macro_clean_eff,
        "macro_effect_distorted_full": macro_dirty_full_eff,
        "macro_effect_clean_full": macro_clean_full_eff,
        "insufficient_data_note": err_dirty or err_clean,
        "cluster_bootstrap": ({"distorted": ci_dirty, "clean": ci_clean}
                              if has_clusters else None),
        "has_clusters": bool(has_clusters),
        "cluster_assignments": cluster_assignments,
        "independence_note": ("M0 aHash candidates form connected same-class groups; bootstrap samples whole groups"
                              if has_clusters else
                              "M0 found no near-duplicate candidates under the declared 16x16 aHash rule; "
                              "unrecognised series remain a limitation"),
        "n_sources": len(main_sources),
        "subset_hash": subset_hash(main_sources),
        "full_subset_hash": subset_hash(te_sources),
        "training": per_seed_training,
        "note": "основной эффект B-A на общем eligible source-наборе; *_full — чувствительность на полном test; п.п. = *100; интервал условен на трёх обученных парах",
    }
    out = RESULTS / "M9"
    out.mkdir(parents=True, exist_ok=True)
    (out / "final_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_predictions(predictions, out / "predictions.csv")
    return report


def stage_matrix(data_root, epochs=10, seed=17):
    import torch
    from m0_dataset import PetDataset
    from m0_perturbations import LEVELS, apply as apply_pert, level_eligible
    from train_utils import balanced_accuracy, set_seed

    set_seed(seed)
    res = _train_classifier(data_root, epochs=epochs, augment_shift=0.0, seed=seed)
    model = res["encoder"]
    val_rows, xva, mva, yva, xva_ids, val_sources = _split_original(data_root, "validation")
    rows = read_manifest(MANIFEST)
    sh = subset_hash(r["source_id"] for r in rows if r["split"] == "validation")

    def acc_at(kind, level):
        pred, _ = _eval_on_transform(model, xva, yva, xva_ids, val_sources, kind, level)
        elig = np.array([level_eligible(m, iid, kind, level)
                         for m, iid in zip(mva, xva_ids)])
        acc_full = balanced_accuracy(yva, pred, 4)
        if elig.all():
            acc_main, n_excl = acc_full, 0
        elif elig.sum() == 0 or not all(
                (yva[elig] == c).any() for c in range(4)):
            acc_main, n_excl = float("nan"), int((~elig).sum())
        else:
            acc_main = balanced_accuracy(yva[elig], pred[elig], 4)
            n_excl = int((~elig).sum())
        return acc_main, acc_full, n_excl, pred

    clean_acc = res["val_balanced_accuracy"]
    matrix = [{"transform": "clean", "level": 0, "balanced_accuracy": clean_acc,
               "balanced_accuracy_full": clean_acc, "n_excluded": 0}]
    atlas = [_atlas_row("cnn-supervised-head", clean_acc, len(yva), sh, transform="clean",
                        level=0, run_id="M1-cnn", seed=seed, notes="GAP-голова")]
    for kind in LEVELS:
        for level in (1, 2):
            acc, acc_full, n_excl, _ = acc_at(kind, level)
            matrix.append({"transform": kind, "level": level, "balanced_accuracy": acc,
                           "balanced_accuracy_full": acc_full, "n_excluded": n_excl,
                           "delta_pp": (acc - clean_acc) * 100})
            atlas.append(_atlas_row("cnn-supervised-head", acc, int(len(yva) - n_excl), sh,
                                    transform=kind, level=level, run_id="M1-cnn", seed=seed,
                                    notes=f"cropped_object excluded={n_excl}; "
                                          f"full={acc_full:.3f}"))
    out = RESULTS / "matrix"
    out.mkdir(parents=True, exist_ok=True)
    (out / "robustness_matrix.json").write_text(json.dumps(matrix, indent=2), encoding="utf-8")
    write_atlas(atlas, out / "atlas_cnn_matrix.csv")
    return {"clean": clean_acc, "matrix": matrix}


def stage_atlas(data_root, seed=17):
    from atlas import run_atlas
    return run_atlas(data_root, seed=seed)


def stage_clip(data_root, seed=17):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    from m4_contrastive import macro_precision_at_k
    from train_utils import balanced_accuracy

    model_id = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(model_id, local_files_only=True).eval()
    processor = CLIPProcessor.from_pretrained(model_id, local_files_only=True)
    rows = read_manifest(MANIFEST)
    breeds = ["Abyssinian", "Bengal", "beagle", "pug"]
    prompts = ["{b}", "a photo of a {b}", "a photo of a {b}, a type of pet"]

    def load_split(split):
        items = []
        for row in rows:
            if row["split"] != split:
                continue
            with Image.open(Path(data_root) / row["image_path"]) as image:
                items.append((np.asarray(image.convert("RGB")), int(row["class_id"]),
                              row["image_id"], row["source_id"]))
        return items

    def image_features(items, batch=16):
        features = []
        with torch.no_grad():
            for start in range(0, len(items), batch):
                images = [item[0] for item in items[start:start + batch]]
                inputs = processor(images=images, return_tensors="pt")
                vision = model.vision_model(pixel_values=inputs["pixel_values"])
                features.append(model.visual_projection(vision.pooler_output).cpu().numpy())
        result = np.concatenate(features)
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        return np.divide(result, norms, out=np.zeros_like(result), where=norms > 0)

    def text_features(template):
        texts = [template.format(b=breed) for breed in breeds]
        with torch.no_grad():
            inputs = processor(text=texts, return_tensors="pt", padding=True)
            text = model.text_model(input_ids=inputs["input_ids"],
                                    attention_mask=inputs["attention_mask"])
            result = model.text_projection(text.pooler_output).cpu().numpy()
        return result / np.linalg.norm(result, axis=1, keepdims=True)

    val = load_split("validation")
    fval = image_features(val)
    yval = np.array([item[1] for item in val])
    best = None
    prompt_acc = {}
    for template in prompts:
        text_matrix = text_features(template)
        accuracy = balanced_accuracy(yval, (fval @ text_matrix.T).argmax(axis=1), 4)
        prompt_acc[template] = accuracy
        if best is None or accuracy > best[1]:
            best = (template, accuracy, text_matrix)
    template, val_acc, text_matrix = best
    val_pred = (fval @ text_matrix.T).argmax(axis=1)

    test = load_split("test")
    fte = image_features(test)
    yte = np.array([item[1] for item in test])
    test_pred = (fte @ text_matrix.T).argmax(axis=1)
    test_acc = balanced_accuracy(yte, test_pred, 4)

    train = load_split("train")
    ftrain = image_features(train)
    train_y = np.array([item[1] for item in train])
    train_ids = [item[2] for item in train]
    retrieval = {}
    similarity_rows = []
    for split, items, features, labels in (("validation", val, fval, yval),
                                           ("test", test, fte, yte)):
        query_ids = [item[2] for item in items]
        retrieval[split] = macro_precision_at_k(
            features, labels, ftrain, train_y, query_ids, train_ids, k=5)
        for index, item in enumerate(items):
            similarities = ftrain.astype(np.float64) @ features[index].astype(np.float64)
            order = np.lexsort((np.asarray(train_ids), -similarities))
            picked = [int(j) for j in order if train_ids[j] != item[2]][:5]
            for rank, gallery_index in enumerate(picked, start=1):
                similarity_rows.append({
                    "split": split, "query_id": item[2], "query_class": int(item[1]),
                    "rank": rank, "gallery_id": train_ids[gallery_index],
                    "gallery_class": int(train_y[gallery_index]),
                    "similarity": float(similarities[gallery_index]),
                    "relevant": int(train_y[gallery_index] == item[1])})

    out = RESULTS / "M4"
    out.mkdir(parents=True, exist_ok=True)
    predictions = []
    for split, items, labels, pred in (("validation", val, yval, val_pred),
                                       ("test", test, yte, test_pred)):
        predictions.extend(_prediction_rows(
            labels, pred, [item[2] for item in items], [item[3] for item in items],
            "clip-zero-shot", "M4-clip", seed=seed, split=split))
    write_predictions(predictions, out / "clip_predictions.csv")
    with (out / "clip_retrieval_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["split", "query_id", "query_class", "rank", "gallery_id",
                  "gallery_class", "similarity", "relevant"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(similarity_rows)

    val_order = sorted(range(len(val)), key=lambda index: val[index][2])
    test_order = sorted(range(len(test)), key=lambda index: test[index][2])
    successful = [("validation", val, fval, yval, val_pred, index)
                  for index in val_order if val_pred[index] == yval[index]][:3]
    failed = [("validation", val, fval, yval, val_pred, index)
              for index in val_order if val_pred[index] != yval[index]]
    failed += [("test", test, fte, yte, test_pred, index)
               for index in test_order if test_pred[index] != yte[index]]
    failed = failed[:3]
    heatmap_rows = []
    for outcome, selected in (("successful", successful), ("failed", failed)):
        for split, items, features, labels, pred, index in selected:
            for class_id, breed in enumerate(breeds):
                heatmap_rows.append({"split": split, "query_id": items[index][2], "outcome": outcome,
                                     "true_class": int(labels[index]), "predicted_class": int(pred[index]),
                                     "text_class": class_id, "text": template.format(b=breed),
                                     "similarity": float((features[index] @ text_matrix.T)[class_id])})
    with (out / "clip_text_similarities.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["split", "query_id", "outcome", "true_class", "predicted_class",
                  "text_class", "text", "similarity"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(heatmap_rows)

    report = {
        "model": model_id, "chosen_prompt": template,
        "val_balanced_accuracy": val_acc, "test_balanced_accuracy": test_acc,
        "prompt_val_accuracies": prompt_acc, "n_val": len(val), "n_test": len(test),
        "val_macro_precision@5": retrieval["validation"],
        "test_macro_precision@5": retrieval["test"],
        "retrieval_gallery": "all train, clean; only queries are transformed in robustness experiments",
        "heatmap_query_rule": "3 successful validation by image_id; failed validation then test by image_id until 3; after prompt freeze",
        "n_heatmap_queries": len(successful) + len(failed),
    }
    (out / "clip_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    write_atlas([
        _atlas_row("clip-zero-shot", val_acc, len(val), subset_hash([item[3] for item in val]),
                   run_id="M4-clip", notes=f"prompt={template}"),
        _atlas_row("clip-zero-shot", test_acc, len(test), subset_hash([item[3] for item in test]),
                   split="test", run_id="M4-clip", notes=f"prompt={template}"),
        _atlas_row("clip-zero-shot", retrieval["validation"], len(val),
                   subset_hash([item[3] for item in val]), run_id="M4-clip-retrieval",
                   metric="macro_precision@5", notes="gallery=all train"),
        _atlas_row("clip-zero-shot", retrieval["test"], len(test),
                   subset_hash([item[3] for item in test]), split="test",
                   run_id="M4-clip-retrieval", metric="macro_precision@5", notes="gallery=all train"),
    ], out / "atlas_clip.csv")
    return report


def stage_interface_smoke(data_root, output=None):
    from interface import VisionLab

    rows = _rows_by_split(read_manifest(MANIFEST), "validation")
    if not rows:
        raise ValueError("interface smoke: в manifest нет validation-объектов")
    row = rows[0]
    image_path = Path(data_root) / row["image_path"]
    lab = VisionLab(data_root=data_root)
    localized = lab.localize(image_path)
    result = {
        "image_id": row["image_id"],
        "classify": lab.classify(image_path),
        "retrieve": lab.retrieve(image_path, k=5),
        "localize": {key: value for key, value in localized.items() if key != "mask"},
    }
    result["localize"]["foreground_pixels"] = int(np.asarray(localized["mask"]).sum())
    output = Path(output) if output is not None else RESULTS / "interface_smoke.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser(description="Драйвер этапов Vision Lab")
    sub = p.add_subparsers(dest="stage", required=True)
    for name in ("m0", "m1", "m2", "m4", "m5"):
        s = sub.add_parser(name)
        s.add_argument("--data-root", type=Path, required=True)
        if name == "m0":
            s.add_argument("--mode", default="compact", choices=("compact", "standard"))
        if name == "m1":
            s.add_argument("--epochs", type=int, default=10)
        if name == "m4":
            s.add_argument("--epochs", type=int, default=10)
            s.add_argument("--seeds", type=int, nargs="+",
                           default=[17, 29, 43, 53, 61, 71, 83])
        if name == "m5":
            s.add_argument("--per-class", type=int, default=None)
    g = sub.add_parser("gen2d")
    g.add_argument("--gan-updates", type=int, default=500)
    g.add_argument("--ddpm-updates", type=int, default=1000)
    m9 = sub.add_parser("m9")
    m9.add_argument("--data-root", type=Path, required=True)
    m9.add_argument("--family", default="shift",
                    choices=("shift", "rotate", "brightness", "blur", "noise"))
    m9.add_argument("--epochs", type=int, default=40)
    m3 = sub.add_parser("m3")
    m3.add_argument("--data-root", type=Path, required=True)
    m3.add_argument("--per-class", type=int, default=2)
    d = sub.add_parser("demo")
    d.add_argument("--mode", default="compact")
    mx = sub.add_parser("matrix")
    mx.add_argument("--data-root", type=Path, required=True)
    mx.add_argument("--epochs", type=int, default=10)
    cl = sub.add_parser("clip")
    cl.add_argument("--data-root", type=Path, required=True)
    at = sub.add_parser("atlas")
    at.add_argument("--data-root", type=Path, required=True)
    at.add_argument("--seed", type=int, default=17)
    smoke = sub.add_parser("smoke")
    smoke.add_argument("--data-root", type=Path, required=True)
    m6 = sub.add_parser("m6")
    m6.add_argument("--seed", type=int, default=17)
    args = p.parse_args()

    if args.stage == "gen2d":
        print(json.dumps(stage_gen2d(gan_updates=args.gan_updates,
                                     ddpm_updates=args.ddpm_updates), indent=2))
    elif args.stage == "m6":
        print(json.dumps(stage_m6(seed=args.seed), indent=2))
    elif args.stage == "m0":
        print(json.dumps(stage_m0(args.data_root, args.mode), indent=2))
    elif args.stage == "m1":
        print(json.dumps(stage_m1(args.data_root, epochs=args.epochs), indent=2))
    elif args.stage == "m2":
        print(json.dumps(stage_m2(args.data_root), indent=2))
    elif args.stage == "m3":
        print(json.dumps(stage_m3(args.data_root, args.per_class), indent=2))
    elif args.stage == "m4":
        print(json.dumps(stage_m4(args.data_root, epochs=args.epochs,
                                  seeds=tuple(args.seeds)), indent=2))
    elif args.stage == "m5":
        print(json.dumps(stage_m5(args.data_root, args.per_class), indent=2))
    elif args.stage == "m9":
        print(json.dumps(stage_m9(args.data_root, args.family,
                                  epochs=args.epochs), indent=2))
    elif args.stage == "demo":
        _run_demo(args.mode)
    elif args.stage == "matrix":
        print(json.dumps(stage_matrix(args.data_root, epochs=args.epochs), indent=2))
    elif args.stage == "clip":
        print(json.dumps(stage_clip(args.data_root), indent=2, ensure_ascii=False))
    elif args.stage == "atlas":
        print(json.dumps(stage_atlas(args.data_root, seed=args.seed),
                         indent=2, ensure_ascii=False))
    elif args.stage == "smoke":
        print(json.dumps(stage_interface_smoke(args.data_root), indent=2, ensure_ascii=False))


def _run_demo(mode):
    from synth_pet import build
    from make_manifest import build_manifest, write_manifest, CLASSES

    global MANIFEST, RESULTS
    demo_root = ROOT / "work" / "demo"
    (demo_root / "manifests").mkdir(parents=True, exist_ok=True)
    data_root = ROOT / "work" / "data" / "synthetic-pet"
    build(data_root, per_class=8)
    rows = build_manifest(data_root, counts=(5, 2, 1))

    real_manifest, real_results = MANIFEST, RESULTS
    MANIFEST = demo_root / "manifests" / "manifest.csv"
    RESULTS = demo_root / "results"
    try:
        write_manifest(rows, MANIFEST, {"mode": "synthetic", "seed": 2026,
                                        "classes": list(CLASSES), "excluded": []})
        print("manifest:", {s: len(_rows_by_split(rows, s))
                            for s in ("train", "validation", "test")})
        print("M0:", json.dumps(stage_m0(data_root, mode="compact")["sizes"]))
        print("M1:", json.dumps(stage_m1(data_root, epochs=3)))
        print("M2:", json.dumps(stage_m2(data_root)))
        print("M4:", json.dumps(stage_m4(data_root, epochs=3, seeds=(17,))))
        print("gen2d:", json.dumps(stage_gen2d(gan_updates=50, ddpm_updates=50)))
        print(f"(демо-артефакты в {demo_root}, настоящие результаты не тронуты)")
    finally:
        MANIFEST, RESULTS = real_manifest, real_results


if __name__ == "__main__":
    main()
