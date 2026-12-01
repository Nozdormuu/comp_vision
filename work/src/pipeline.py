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

from common import read_manifest, subset_hash, sha256_file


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
              "class_id", "transform", "level", "y_true", "y_pred", "correct", "eligible"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})


def stage_m0(data_root, mode="compact"):
    from m0_dataset import PetDataset, batch_shapes, verify_no_leakage, manifest_matches_sidecar
    rows = ensure_manifest(data_root, mode)
    verify_no_leakage(rows)
    ds = PetDataset(data_root, MANIFEST, split="train", verify_hash=False)
    shapes = batch_shapes(ds, 12)
    report = {
        "n_total": len(rows),
        "sizes": {s: len(_rows_by_split(rows, s)) for s in ("train", "validation", "test")},
        "batch_shapes": shapes,
        "manifest_sha256": sha256_file(MANIFEST),
        "sidecar_ok": manifest_matches_sidecar(MANIFEST),
        "subset_hash": subset_hash(r["source_id"] for r in rows),
    }
    (RESULTS / "M0").mkdir(parents=True, exist_ok=True)
    (RESULTS / "M0" / "dataset_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    return report


def _train_classifier(data_root, epochs=40, augment_shift=0.0, seed=17):
    import torch
    from m0_dataset import PetDataset
    from m1_conv import CnnClassifier, count_parameters
    from train_utils import make_loader, set_seed, balanced_accuracy
    from m4_contrastive import random_shift

    set_seed(seed)
    train = PetDataset(data_root, MANIFEST, "train")
    val = PetDataset(data_root, MANIFEST, "validation")
    xtr, _, ytr, _ = _load_arrays(train)
    xva, _, yva, _ = _load_arrays(val)

    model = CnnClassifier(num_classes=4)

    # Separate augmentation generator (§M1/§M9): a random shift per image that
    # must not perturb the data order created from ``seed`` above.
    aug_rng = np.random.default_rng(seed + 7919)

    def augment(batch):
        if augment_shift <= 0:
            return batch
        arr = batch.numpy()
        out = np.stack([random_shift(im, augment_shift, aug_rng) for im in arr])
        return torch.as_tensor(out.astype(np.float32))

    import torch.nn as nn
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    loader = list(make_loader(xtr, ytr, batch_size=32, seed=seed))
    history = []
    model.train()
    for ep in range(epochs):
        total = 0.0
        for xb, yb in loader:
            xb = augment(xb)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(yb)
        history.append(total / len(ytr))

    model.eval()
    preds = []
    xva_t = torch.as_tensor(xva, dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, len(xva_t), 64):
            preds.append(model(xva_t[start:start + 64]).argmax(1).numpy())
    pred = np.concatenate(preds)
    acc = balanced_accuracy(yva, pred, 4)
    return {"history": history, "val_balanced_accuracy": acc,
            "n_params": count_parameters(model), "encoder": model,
            "pred": pred, "yva": yva, "val_ids": [r["image_id"] for r in val.rows],
            "val_sources": [r["source_id"] for r in val.rows], "optimizer": opt}


def _prediction_rows(y_true, y_pred, image_ids, source_ids, method, run_id, seed=17,
                     split="validation", transform="clean", level=0):
    rows = []
    for t, p, iid, sid in zip(y_true, y_pred, image_ids, source_ids):
        rows.append({"run_id": run_id, "method": method, "seed": seed, "split": split,
                     "image_id": iid, "source_id": sid, "class_id": int(t),
                     "transform": transform, "level": level, "y_true": int(t),
                     "y_pred": int(p), "correct": int(int(t) == int(p)), "eligible": 1})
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


def stage_m1(data_root, epochs=40):
    rows = read_manifest(MANIFEST)
    sh = subset_hash(r["source_id"] for r in rows if r["split"] == "validation")
    aug_off = _train_classifier(data_root, epochs=epochs, augment_shift=0.0)
    aug_on = _train_classifier(data_root, epochs=epochs, augment_shift=0.05)
    report = {
        "no_augmentation": {"val_balanced_accuracy": aug_off["val_balanced_accuracy"],
                            "n_params": aug_off["n_params"],
                            "final_train_loss": aug_off["history"][-1]},
        "shift_augmentation": {"val_balanced_accuracy": aug_on["val_balanced_accuracy"],
                               "n_params": aug_on["n_params"],
                               "final_train_loss": aug_on["history"][-1]},
    }
    out = RESULTS / "M1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "cnn_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    preds = _prediction_rows(aug_off["yva"], aug_off["pred"], aug_off["val_ids"],
                             aug_off["val_sources"], "cnn-no-aug", "M1-A", seed=17)
    write_predictions(preds, out / "predictions.csv")
    atlas = [
        _atlas_row("cnn-no-aug", aug_off["val_balanced_accuracy"],
                   len(aug_off["val_ids"]), sh, run_id="M1-A", seed=17,
                   notes=f"params={aug_off['n_params']}"),
        _atlas_row("cnn-shift-aug", aug_on["val_balanced_accuracy"],
                   len(aug_on["val_ids"]), sh, run_id="M1-B", seed=17,
                   notes=f"params={aug_on['n_params']}"),
    ]
    write_atlas(atlas, out / "atlas_m1.csv")
    _save_checkpoint(aug_off, out.parents[1] / "checkpoints" / "M1_cnn.pt",
                     epochs=epochs, augment_shift=0.0, seed=17)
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

    ptr = xtr.reshape(len(xtr), -1)
    pva = xva.reshape(len(xva), -1)
    pix = fit_linear_probe(ptr, ytr, pva, yva)
    hog = fit_linear_probe(ftr, ytr, fva, yva)
    report = {
        "pixels": {"dim": int(ptr.shape[1]), "C": pix["C"],
                   "val_balanced_accuracy": pix["balanced_accuracy"]},
        "hog_lite": {"dim": int(ftr.shape[1]), "C": hog["C"],
                     "val_balanced_accuracy": hog["balanced_accuracy"],
                     "extract_seconds_total": t_hog,
                     "extract_seconds_per_image": t_hog / len(xtr)},
    }
    out = RESULTS / "M2"
    out.mkdir(parents=True, exist_ok=True)
    (out / "hog_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    hog_pred = hog["model"].predict(fva)
    write_predictions(_prediction_rows(yva, hog_pred, xva_ids, val_sources,
                                       "hog-lite", "M2-hog"), out / "predictions.csv")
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
    for _ in range(epochs):
        for xb, _ in loader:
            first, second = [], []
            for im in xb.numpy():
                a, b = positive_pair(im, rng)
                first.append(a); second.append(b)
            zv = torch.as_tensor(np.stack(first + second), dtype=torch.float32)
            loss = nt_xent_torch(proj(model.features(zv)), temperature=tau)
            opt.zero_grad(); loss.backward(); opt.step()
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


def stage_m4(data_root, epochs=200, seeds=(17, 29, 43, 53, 61, 71, 83)):
    from m0_dataset import PetDataset
    from m4_contrastive import macro_precision_at_k, embedding_diagnostics
    from m2_hog import fit_linear_probe
    batch, lr, tau = 32, 3e-3, 0.2
    train = PetDataset(data_root, MANIFEST, "train")
    val = PetDataset(data_root, MANIFEST, "validation")
    _, _, ytr, xtr_ids = _load_arrays(train)
    _, _, yva, xva_ids = _load_arrays(val)
    val_sources = [r["source_id"] for r in val.rows]

    probes, precs, diags, last, cv_last = [], [], [], None, None
    for seed in seeds:
        model, ftr, fva = _contrastive_once(data_root, epochs, batch, lr, tau, seed)
        probe = fit_linear_probe(ftr, ytr, fva, yva)
        prec = macro_precision_at_k(fva, yva, ftr, ytr, xva_ids, xtr_ids, k=5)
        probes.append(probe["balanced_accuracy"])
        precs.append(prec)
        diags.append(embedding_diagnostics(fva))
        last = (probe, fva, model)
        cv_last = probe

    probe, fva, model = last
    probe_stats = _summary(probes)
    prec_stats = _summary(precs)
    report = {
        "config": {"epochs": epochs, "batch": batch, "lr": lr, "tau": tau, "seeds": list(seeds),
                   "probe_C_selection": "clean-validation (§M4)",
                   "probe_C_grid": [0.1, 1.0, 10.0]},
        "probe_C": cv_last["C"],
        "probe_C_cv_scores": cv_last["cv_scores"],
        "probe_balanced_accuracy": probe_stats,
        "probe_balanced_accuracy_median": probe_stats["median"],
        "probe_balanced_accuracy_per_seed": probe_stats["values"],
        "retrieval_precision@5": prec_stats,
        "retrieval_precision@5_median": prec_stats["median"],
        "retrieval_precision@5_per_seed": prec_stats["values"],
        "embedding_mean_coord_var": float(np.median([d["mean_coord_var"] for d in diags])),
        "embedding_zero_fraction": float(np.median([d["zero_fraction"] for d in diags])),
    }
    out = RESULTS / "M4"
    out.mkdir(parents=True, exist_ok=True)
    (out / "contrastive_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    probe_pred = probe["model"].predict(fva)
    write_predictions(_prediction_rows(yva, probe_pred, xva_ids, val_sources,
                                       "cnn-contrastive-probe", "M4"),
                      out / "predictions.csv")
    rows = read_manifest(MANIFEST)
    sh = subset_hash(r["source_id"] for r in rows if r["split"] == "validation")
    write_atlas([
        _atlas_row("cnn-contrastive-probe", report["probe_balanced_accuracy_median"], len(yva), sh,
                   run_id="M4", notes=f"median of {len(seeds)} seeds, std={probe_stats['std']:.3f}"),
        _atlas_row("cnn-contrastive-search", report["retrieval_precision@5_median"], len(yva), sh,
                   run_id="M4", metric="macro_precision@5", notes=f"gallery=train, {len(seeds)} seeds"),
    ], out / "atlas_m4.csv")
    return report


def stage_m5(data_root, per_class=5):
    from PIL import Image
    from m5_localization import (load_segmenter, predict_animal_mask, animal_confidence,
                                 mask_to_box, foreground_iou, pixel_accuracy, average_precision_05)

    rows = read_manifest(MANIFEST)
    chosen, seen = [], {}
    for r in rows:
        if r["split"] != "validation":
            continue
        c = int(r["class_id"])
        if seen.get(c, 0) < per_class:
            seen[c] = seen.get(c, 0) + 1
            chosen.append(r)

    model, transform, cat_idx, dog_idx = load_segmenter()

    per_image = []
    predictions = []
    ground_truth = {}
    baseline_boxes = []
    for r in chosen:
        with Image.open(Path(data_root) / r["image_path"]) as im:
            img = np.asarray(im.convert("RGB"))
        with Image.open(Path(data_root) / r["mask_path"]) as mm:
            raw = np.asarray(mm, dtype=np.uint8)
        gt_bin = np.full(raw.shape, 255, dtype=np.uint8)
        gt_bin[raw == 1] = 1
        gt_bin[raw == 2] = 0

        fg, conf = predict_animal_mask(model, transform, img, cat_idx, dog_idx)
        iou = foreground_iou(fg.astype(np.uint8), gt_bin)
        pacc = pixel_accuracy(fg.astype(np.uint8), gt_bin)
        box = mask_to_box(fg)
        gt_box = mask_to_box(gt_bin == 1)
        box_conf = animal_confidence(fg, conf)

        per_image.append({"image_id": r["image_id"], "class_id": int(r["class_id"]),
                          "fg_iou": iou, "pixel_acc": pacc,
                          "pred_box": box, "gt_box": gt_box, "conf": box_conf})

        if box is not None:
            predictions.append({"image_id": r["image_id"], "confidence": float(box_conf),
                                "box": box})
        if gt_box is not None:
            ground_truth[r["image_id"]] = [gt_box]
        H, W = img.shape[:2]
        baseline_boxes.append({"image_id": r["image_id"], "confidence": 1.0,
                               "box": (0, 0, W, H)})

    ap = average_precision_05(predictions, ground_truth)
    ap_base = average_precision_05(baseline_boxes, ground_truth)

    valid_ious = [p["fg_iou"] for p in per_image if p["fg_iou"] == p["fg_iou"]]
    valid_pa = [p["pixel_acc"] for p in per_image if p["pixel_acc"] == p["pixel_acc"]]
    report = {
        "n_images": len(per_image),
        "mean_foreground_iou": float(np.mean(valid_ious)) if valid_ious else float("nan"),
        "mean_pixel_accuracy": float(np.mean(valid_pa)) if valid_pa else float("nan"),
        "ap50_pred": ap,
        "ap50_whole_frame_baseline": ap_base,
        "classes_used": "cat+dog -> animal (LR-ASPP COCO_WITH_VOC_LABELS_V1)",
        "note": "бинарная локализация вида, не четырёх пород; модель не U-Net",
    }
    out = RESULTS / "M5"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "localization.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["image_id", "class_id", "fg_iou", "pixel_acc", "conf"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for p in per_image:
            w.writerow({k: p[k] for k in fields})
    (out / "localization_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def stage_gen2d(seed=17, updates=500):
    import torch
    from protocol import eight_gaussians
    from m7_generative import build_gan, gan_step, modes_covered
    from m8_diffusion import (linear_betas, alpha_bars, forward_diffuse, reverse_step,
                              build_eps_net)
    from train_utils import set_seed
    set_seed(seed)

    points, centers = eight_gaussians(2048, seed=2026)
    real = torch.as_tensor(points, dtype=torch.float32)

    G, D = build_gan()
    opt_d = torch.optim.Adam(D.parameters(), lr=1e-3)
    opt_g = torch.optim.Adam(G.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)
    for _ in range(updates):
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
    for _ in range(updates):
        idx = rng.integers(0, len(real), 128)
        x0 = real[idx].numpy()
        t_idx = rng.integers(1, T + 1, 128)
        eps = rng.normal(size=x0.shape)
        xt = np.stack([forward_diffuse(x0[i], betas, int(t_idx[i]), eps[i])
                       for i in range(len(x0))])
        inp = torch.as_tensor(np.column_stack([xt, t_idx / T]), dtype=torch.float32)
        pred = net(inp)
        loss = ((pred - torch.as_tensor(eps, dtype=torch.float32)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()

    samples = []
    for _ in range(1000):
        x = rng.normal(size=2).astype(np.float64)
        for t in range(T, 0, -1):
            inp = torch.as_tensor([[x[0], x[1], t / T]], dtype=torch.float32)
            with torch.no_grad():
                eps_pred = net(inp).numpy()[0]
            x = reverse_step(x, t, betas, eps_pred)
        samples.append(x)
    ddpm_cov = modes_covered(np.stack(samples), centers)

    report = {"gan": gan_cov, "ddpm": ddpm_cov,
              "updates": updates, "ddpm_final_alpha_bar": float(alpha_bars(betas)[-1])}
    (RESULTS / "M7M8").mkdir(parents=True, exist_ok=True)
    (RESULTS / "M7M8" / "gen2d_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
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
    from m0_perturbations import apply as apply_pert
    from train_utils import balanced_accuracy

    xd = np.stack([apply_pert(im, iid, kind, level)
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


def stage_m9(data_root, family="shift", seeds=(17, 29, 43, 53, 61), epochs=40):
    from protocol import paired_stratified_interval
    from m0_dataset import PetDataset
    from m0_perturbations import level_eligible
    from train_utils import set_seed

    test = PetDataset(data_root, MANIFEST, "test")
    xte, mte, yte, te_ids = _load_arrays(test)
    te_sources = [r["source_id"] for r in test.rows]
    te_classes = np.array([int(r["class_id"]) for r in test.rows])

    subset = subset_hash(te_sources)
    levels = (1, 2)
    # Foreground-retention rule is model-independent: compute once per image/level.
    elig = np.ones((len(yte), len(levels)), dtype=bool)
    for li, level in enumerate(levels):
        for i in range(len(yte)):
            elig[i, li] = level_eligible(mte[i], te_ids[i], family, level)
    any_eligible = elig.any(axis=1)
    excluded_level_frac = float((~elig).mean())
    excluded_image_frac = float((~any_eligible).mean())

    per_seed_dirty, per_seed_clean = [], []
    per_seed_dirty_full, per_seed_clean_full = [], []
    dirty_by_src, clean_by_src = {}, {}
    dirty_full_by_src, clean_full_by_src = {}, {}
    for seed in seeds:
        set_seed(seed)
        corr_clean = {}
        corr_dirty_main = {}
        corr_dirty_full = {}
        for cond, aug in (("A", 0.0), ("B", 0.05)):
            res = _train_classifier(data_root, epochs=epochs, augment_shift=aug, seed=seed)
            model = res["encoder"]
            # clean: изображение без воздействия
            pc, _ = _eval_on_transform(model, xte, yte, te_ids, te_sources,
                                       family, 0)
            corr_clean[cond] = (pc == yte).astype(float)
            cd = np.zeros((len(yte), len(levels)))
            for li, level in enumerate(levels):
                pd, _ = _eval_on_transform(model, xte, yte, te_ids, te_sources,
                                           family, level)
                cd[:, li] = (pd == yte).astype(float)
            # main: среднее только по eligible уровням (§3.2 cropped_object)
            corr_dirty_main[cond] = np.nanmean(np.where(elig, cd, np.nan), axis=1)
            # sensitivity: среднее по обоим уровням, полный набор
            corr_dirty_full[cond] = cd.mean(axis=1)

        dd = corr_dirty_main["B"] - corr_dirty_main["A"]
        dc = corr_clean["B"] - corr_clean["A"]
        dd_full = corr_dirty_full["B"] - corr_dirty_full["A"]
        per_seed_dirty.append(float(np.nanmean(dd)))
        per_seed_clean.append(float(np.nanmean(dc)))
        per_seed_dirty_full.append(float(np.mean(dd_full)))
        per_seed_clean_full.append(float(np.mean(dc)))
        for sid, x, xf in zip(te_sources, dd, dd_full):
            dirty_by_src.setdefault(sid, []).append(x)
            dirty_full_by_src.setdefault(sid, []).append(xf)
        for sid, x in zip(te_sources, dc):
            clean_by_src.setdefault(sid, []).append(x)
            clean_full_by_src.setdefault(sid, []).append(x)

    src_to_label = {}
    for r in test.rows:
        src_to_label[r["source_id"]] = int(r["class_id"])

    def _collect(sources, dmap):
        diffs = np.array([float(np.nanmean(dmap[s])) for s in sources])
        labels = np.array([src_to_label[s] for s in sources])
        return diffs, labels

    main_sources = [s for s, ok in zip(te_sources, any_eligible) if ok]
    diff_dirty, labels_main = _collect(main_sources, dirty_by_src)
    diff_clean, _ = _collect(main_sources, clean_by_src)
    diff_dirty_full, labels_full = _collect(te_sources, dirty_full_by_src)
    diff_clean_full, _ = _collect(te_sources, clean_full_by_src)

    def interval(diffs, labels, sources):
        if not all((labels == c).sum() >= 2 for c in set(labels.tolist())):
            return None, "недостаточно данных: в классе < 2 независимых фото"
        ci = paired_stratified_interval(diffs, labels, sources, repeats=2000, seed=2026)
        return ci, None

    ci_dirty, err_dirty = interval(diff_dirty, labels_main, main_sources)
    ci_clean, err_clean = interval(diff_clean, labels_main, main_sources)
    ci_dirty_full, _ = interval(diff_dirty_full, labels_full, te_sources)
    ci_clean_full, _ = interval(diff_clean_full, labels_full, te_sources)

    # cluster bootstrap по source_id (у нас source_id==image_id, поэтому кластеров нет —
    # проверяем и фиксируем это честно, оставляя стратифицированный интервал основным).
    groups = main_sources
    n_clusters = len(set(groups))
    cluster = _cluster_bootstrap(diff_dirty, labels_main, groups, seed=2026) \
        if n_clusters < len(main_sources) else None

    macro_dirty, macro_dirty_eff = _macro_by_class(diff_dirty, labels_main)
    macro_clean, macro_clean_eff = _macro_by_class(diff_clean, labels_main)
    macro_dirty_full, macro_dirty_full_eff = _macro_by_class(diff_dirty_full, labels_full)

    report = {
        "family": family, "seeds": list(seeds), "epochs": epochs,
        "primary_metric": "paired B-A on distorted (eligible levels averaged within photo), macro over classes",
        "eligibility_rule": "cropped_object: exclude a level if <90% of foreground area is preserved",
        "excluded_level_fraction": excluded_level_frac,
        "excluded_image_fraction": excluded_image_frac,
        "n_sources_main": len(main_sources),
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
        "insufficient_data_note": err_dirty or err_clean,
        "cluster_bootstrap": cluster,
        "has_clusters": bool(n_clusters < len(main_sources)),
        "n_sources": len(main_sources),
        "subset_hash": subset,
        "note": "основной эффект B-A на eligible-наборе; *_full — чувствительность на полном test; "
                "п.п. = *100. Интервал условен на обученных моделях.",
    }
    out = RESULTS / "M9"
    out.mkdir(parents=True, exist_ok=True)
    (out / "final_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def stage_matrix(data_root, epochs=40, seed=17):
    import torch
    from m0_dataset import PetDataset
    from m0_perturbations import LEVELS, apply as apply_pert, level_eligible
    from train_utils import balanced_accuracy, set_seed

    set_seed(seed)
    res = _train_classifier(data_root, epochs=epochs, augment_shift=0.0, seed=seed)
    model = res["encoder"]
    val = PetDataset(data_root, MANIFEST, "validation")
    xva, mva, yva, xva_ids = _load_arrays(val)
    val_sources = [r["source_id"] for r in val.rows]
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
    atlas = [_atlas_row("cnn-supervised", clean_acc, len(yva), sh, transform="clean",
                        level=0, run_id="M1-cnn", seed=seed, notes="GAP-голова")]
    for kind in LEVELS:
        for level in (1, 2):
            acc, acc_full, n_excl, _ = acc_at(kind, level)
            matrix.append({"transform": kind, "level": level, "balanced_accuracy": acc,
                           "balanced_accuracy_full": acc_full, "n_excluded": n_excl,
                           "delta_pp": (acc - clean_acc) * 100})
            atlas.append(_atlas_row("cnn-supervised", acc, int(len(yva) - n_excl), sh,
                                    transform=kind, level=level, run_id="M1-cnn", seed=seed,
                                    notes=f"cropped_object excluded={n_excl}; "
                                          f"full={acc_full:.3f}"))
    out = RESULTS / "matrix"
    out.mkdir(parents=True, exist_ok=True)
    (out / "robustness_matrix.json").write_text(json.dumps(matrix, indent=2), encoding="utf-8")
    write_atlas(atlas, out / "atlas_cnn_matrix.csv")
    return {"clean": clean_acc, "matrix": matrix}


def _rep_predictors(data_root, seed=17):
    from m0_dataset import PetDataset
    from m2_hog import hog_lite, fit_linear_probe
    from train_utils import balanced_accuracy

    train = PetDataset(data_root, MANIFEST, "train")
    val = PetDataset(data_root, MANIFEST, "validation")
    xtr, _, ytr, _ = _load_arrays(train)
    xva, _, yva, xva_ids = _load_arrays(val)
    val_sources = [r["source_id"] for r in val.rows]

    def pix(imgs):
        return np.stack([np.asarray(im).reshape(-1) for im in imgs])

    def hog(imgs):
        return np.stack([hog_lite(im) for im in imgs])

    pix_model = fit_linear_probe(pix(xtr), ytr, pix(xva), yva)["model"]
    hog_model = fit_linear_probe(hog(xtr), ytr, hog(xva), yva)["model"]

    sup = _train_classifier(data_root, epochs=40, augment_shift=0.0, seed=seed)
    import torch
    sup_model = sup["encoder"]

    from m4_contrastive import macro_precision_at_k
    con_model, ftr, fva = _contrastive_once(data_root, 200, 32, 3e-3, 0.2, seed)
    con_probe = fit_linear_probe(ftr, ytr, fva, yva)["model"]

    def cnn_forward(model, imgs):
        model.eval()
        xt = torch.as_tensor(np.stack([np.asarray(im, dtype=np.float32) for im in imgs]))
        with torch.no_grad():
            return model(xt).argmax(1).numpy()

    def con_forward(model, probe, imgs):
        model.eval()
        xt = torch.as_tensor(np.stack([np.asarray(im, dtype=np.float32) for im in imgs]))
        with torch.no_grad():
            feats = model.features(xt).numpy()
        return probe.predict(feats)

    def make_pix(imgs):
        return pix_model.predict(pix(imgs))

    def make_hog(imgs):
        return hog_model.predict(hog(imgs))

    def make_sup(imgs):
        return cnn_forward(sup_model, imgs)

    def make_con(imgs):
        return con_forward(con_model, con_probe, imgs)

    return {
        "xva": xva, "yva": yva, "xva_ids": xva_ids, "val_sources": val_sources,
        "predictors": {
            "pixels64-logreg": make_pix,
            "hog-lite": make_hog,
            "cnn-supervised": make_sup,
            "cnn-contrastive-probe": make_con,
        },
        "con_precision": macro_precision_at_k(fva, yva, ftr, ytr, xva_ids,
                                              [r["image_id"] for r in train.rows], k=5),
    }


def _clip_subset_matrix(data_root, per_class=5):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    from m0_perturbations import LEVELS, apply as apply_pert
    from train_utils import balanced_accuracy

    model_id = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(model_id, local_files_only=True).eval()
    processor = CLIPProcessor.from_pretrained(model_id, local_files_only=True)
    breeds = ["Abyssinian", "Bengal", "beagle", "pug"]
    template = "a photo of a {b}"
    with torch.no_grad():
        texts = [template.format(b=b) for b in breeds]
        ti = processor(text=texts, return_tensors="pt", padding=True)
        txt = model.text_model(input_ids=ti["input_ids"],
                               attention_mask=ti["attention_mask"])
        tmat = model.text_projection(txt.pooler_output).cpu().numpy()
    tmat = tmat / np.linalg.norm(tmat, axis=1, keepdims=True)

    rows = read_manifest(MANIFEST)
    chosen, seen = [], {}
    for r in rows:
        if r["split"] != "validation":
            continue
        c = int(r["class_id"])
        if seen.get(c, 0) < per_class:
            seen[c] = seen.get(c, 0) + 1
            chosen.append(r)
    imgs, y, ids = [], [], []
    for r in chosen:
        with Image.open(Path(data_root) / r["image_path"]) as im:
            hwc = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
        imgs.append(np.transpose(hwc, (2, 0, 1)))
        y.append(int(r["class_id"]))
        ids.append(r["image_id"])
    y = np.array(y)

    def to_uint8(batch):
        return [(np.clip(np.transpose(im, (1, 2, 0)), 0.0, 1.0) * 255).round().astype(np.uint8)
                for im in batch]

    def embed(batch):
        with torch.no_grad():
            inputs = processor(images=to_uint8(batch), return_tensors="pt")
            vis = model.vision_model(pixel_values=inputs["pixel_values"])
            f = model.visual_projection(vis.pooler_output).cpu().numpy()
        return f / np.linalg.norm(f, axis=1, keepdims=True)

    def predict(distorted):
        feats = embed(distorted)
        return (feats @ tmat.T).argmax(axis=1)

    def acc(distorted):
        return balanced_accuracy(y, predict(distorted), 4)

    matrix = {"clean": acc(imgs)}
    for kind in LEVELS:
        for level in (1, 2):
            dist = [apply_pert(im, iid, kind, level) for im, iid in zip(imgs, ids)]
            matrix[f"{kind}_L{level}"] = acc(dist)
    return {"n": len(imgs), "matrix": matrix, "ids": ids, "y": y}


def stage_atlas(data_root, seed=17, clip_per_class=5):
    from m0_perturbations import LEVELS, apply as apply_pert
    from train_utils import balanced_accuracy

    reps = _rep_predictors(data_root, seed=seed)
    xva, yva = reps["xva"], reps["yva"]
    ids = reps["xva_ids"]
    rows = read_manifest(MANIFEST)
    sh = subset_hash(r["source_id"] for r in rows if r["split"] == "validation")

    long_rows = []
    wide = {}
    for name, predict in reps["predictors"].items():
        clean_acc = balanced_accuracy(yva, predict(xva), 4)
        wide[name] = {"clean": clean_acc}
        long_rows.append(_atlas_row(name, clean_acc, len(yva), sh, transform="clean",
                                    level=0, run_id="atlas", seed=seed))
        for kind in LEVELS:
            for level in (1, 2):
                dist = np.stack([apply_pert(im, iid, kind, level)
                                 for im, iid in zip(xva, ids)]).astype(np.float32)
                acc = balanced_accuracy(yva, predict(dist), 4)
                wide[name][f"{kind}_L{level}"] = acc
                long_rows.append(_atlas_row(name, acc, len(yva), sh, transform=kind,
                                            level=level, run_id="atlas", seed=seed,
                                            notes=f"delta_pp={(acc - clean_acc) * 100:.2f}"))

    clip = _clip_subset_matrix(data_root, per_class=clip_per_class)
    wide["clip-zero-shot"] = clip["matrix"]
    clip_sh = subset_hash(clip["ids"])
    long_rows.append(_atlas_row("clip-zero-shot", clip["matrix"]["clean"], clip["n"],
                                clip_sh, transform="clean", level=0,
                                run_id="atlas-clip", seed=seed, notes="subset 5/class"))
    for kind in LEVELS:
        for level in (1, 2):
            acc = clip["matrix"][f"{kind}_L{level}"]
            long_rows.append(_atlas_row("clip-zero-shot", acc, clip["n"], clip_sh,
                                        transform=kind, level=level, run_id="atlas-clip",
                                        seed=seed,
                                        notes=f"subset 5/class, delta_pp={(acc - clip['matrix']['clean']) * 100:.2f}"))

    out = RESULTS / "matrix"
    out.mkdir(parents=True, exist_ok=True)
    (out / "atlas_robustness.json").write_text(json.dumps(wide, indent=2), encoding="utf-8")
    write_atlas(long_rows, out / "atlas_representations.csv")
    return {"seed": seed, "matrix": wide, "con_precision": reps["con_precision"]}


def stage_clip(data_root, seed=17):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    from train_utils import balanced_accuracy

    model_id = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(model_id, local_files_only=True).eval()
    processor = CLIPProcessor.from_pretrained(model_id, local_files_only=True)

    rows = read_manifest(MANIFEST)
    breeds = ["Abyssinian", "Bengal", "beagle", "pug"]
    prompts = ["{b}", "a photo of a {b}", "a photo of a {b}, a type of pet"]

    def load_split(split):
        items = []
        for r in rows:
            if r["split"] != split:
                continue
            with Image.open(Path(data_root) / r["image_path"]) as im:
                items.append((np.asarray(im.convert("RGB")), int(r["class_id"]),
                              r["image_id"]))
        return items

    def _project(feats):
        return None

    def image_features(items, batch=16):
        feats = []
        with torch.no_grad():
            for i in range(0, len(items), batch):
                imgs = [it[0] for it in items[i:i + batch]]
                inputs = processor(images=imgs, return_tensors="pt")
                vis = model.vision_model(pixel_values=inputs["pixel_values"])
                f = model.visual_projection(vis.pooler_output).cpu().numpy()
                feats.append(f)
        f = np.concatenate(feats)
        return f / np.linalg.norm(f, axis=1, keepdims=True)

    def text_features(template):
        texts = [template.format(b=br) for br in breeds]
        with torch.no_grad():
            inputs = processor(text=texts, return_tensors="pt", padding=True)
            txt = model.text_model(input_ids=inputs["input_ids"],
                                   attention_mask=inputs["attention_mask"])
            t = model.text_projection(txt.pooler_output).cpu().numpy()
        return t / np.linalg.norm(t, axis=1, keepdims=True)

    def classify(img_feats, text_mat):
        sims = img_feats @ text_mat.T
        return sims.argmax(axis=1)

    val = load_split("validation")
    fval = image_features(val)
    yval = np.array([it[1] for it in val])
    best = None
    prompt_acc = {}
    for tmpl in prompts:
        tmat = text_features(tmpl)
        acc = balanced_accuracy(yval, classify(fval, tmat), 4)
        prompt_acc[tmpl] = acc
        if best is None or acc > best[1]:
            best = (tmpl, acc, tmat)

    tmpl, val_acc, tmat = best
    test = load_split("test")
    fte = image_features(test)
    yte = np.array([it[1] for it in test])
    test_acc = balanced_accuracy(yte, classify(fte, tmat), 4)

    report = {
        "model": model_id,
        "chosen_prompt": tmpl,
        "val_balanced_accuracy": val_acc,
        "test_balanced_accuracy": test_acc,
        "prompt_val_accuracies": prompt_acc,
        "n_val": len(val), "n_test": len(test),
    }

    out = RESULTS / "M4"
    out.mkdir(parents=True, exist_ok=True)
    (out / "clip_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    sh = subset_hash([it[2] for it in test])
    write_atlas([
        _atlas_row("clip-zero-shot", val_acc, len(val),
                   subset_hash([it[2] for it in val]), run_id="M4-clip",
                   notes=f"prompt={tmpl}"),
        _atlas_row("clip-zero-shot", test_acc, len(test), sh, split="test",
                   run_id="M4-clip", notes=f"prompt={tmpl}"),
    ], out / "atlas_clip.csv")
    return report


def main():
    p = argparse.ArgumentParser(description="Драйвер этапов Vision Lab")
    sub = p.add_subparsers(dest="stage", required=True)
    for name in ("m0", "m1", "m2", "m4", "m5"):
        s = sub.add_parser(name)
        s.add_argument("--data-root", type=Path, required=True)
        if name == "m0":
            s.add_argument("--mode", default="compact", choices=("compact", "standard"))
        if name == "m1":
            s.add_argument("--epochs", type=int, default=40)
        if name == "m4":
            s.add_argument("--epochs", type=int, default=200)
            s.add_argument("--seeds", type=int, nargs="+",
                           default=[17, 29, 43, 53, 61, 71, 83])
        if name == "m5":
            s.add_argument("--per-class", type=int, default=5)
    g = sub.add_parser("gen2d")
    g.add_argument("--updates", type=int, default=500)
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
    mx.add_argument("--epochs", type=int, default=40)
    cl = sub.add_parser("clip")
    cl.add_argument("--data-root", type=Path, required=True)
    at = sub.add_parser("atlas")
    at.add_argument("--data-root", type=Path, required=True)
    at.add_argument("--seed", type=int, default=17)
    at.add_argument("--clip-per-class", type=int, default=5)
    m6 = sub.add_parser("m6")
    m6.add_argument("--seed", type=int, default=17)
    args = p.parse_args()

    if args.stage == "gen2d":
        print(json.dumps(stage_gen2d(updates=args.updates), indent=2))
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
        print(json.dumps(stage_atlas(args.data_root, seed=args.seed,
                                     clip_per_class=args.clip_per_class),
                         indent=2, ensure_ascii=False))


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
        print("gen2d:", json.dumps(stage_gen2d(updates=50)))
        print(f"(демо-артефакты в {demo_root}, настоящие результаты не тронуты)")
    finally:
        MANIFEST, RESULTS = real_manifest, real_results


if __name__ == "__main__":
    main()
