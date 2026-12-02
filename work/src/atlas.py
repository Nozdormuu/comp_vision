import csv
import json
import pickle
import time
from pathlib import Path

import numpy as np

from common import read_manifest, sha256_file, sha256_manifest, subset_hash

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "work" / "results"
MANIFEST = ROOT / "work" / "manifests" / "manifest.csv"
CLASS_NAMES = ("Abyssinian", "Bengal", "beagle", "pug")

FIELDS = ["run_id", "method", "seed", "split", "subset_hash", "manifest_sha256",
          "transform", "level", "metric", "value", "clean_value", "delta_pp",
          "n_sources", "n_excluded", "train_steps", "train_examples", "train_seconds",
          "inference_ms", "n_params", "checkpoint_bytes", "notes"]
PREDICTION_FIELDS = ["run_id", "method", "seed", "split", "image_id", "source_id",
                     "class_id", "transform", "level", "y_true", "y_pred", "correct",
                     "eligible", "common_eligible"]


def _write_csv(rows, path, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def _balanced(labels, predictions):
    from train_utils import balanced_accuracy
    labels = np.asarray(labels)
    if not len(labels) or not all(np.any(labels == class_id) for class_id in range(4)):
        return float("nan")
    return balanced_accuracy(labels, predictions, 4)


def _normalize(features):
    array = np.asarray(features, dtype=np.float64)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return np.divide(array, norms, out=np.zeros_like(array), where=norms > 0)


def _diagnostics(embed, images, ids, masks, task_quality):
    from m0_perturbations import LEVELS, apply, level_eligible

    base = np.asarray(embed(images), dtype=np.float64)
    base_norm = _normalize(base)
    norms = np.linalg.norm(base, axis=1)
    if len(base) > 1:
        similarities = base_norm @ base_norm.T
        different = float(similarities[np.triu_indices(len(base), 1)].mean())
    else:
        different = float("nan")
    result = {"clean_task_balanced_accuracy": task_quality,
              "clean_mean_coord_var": float(base.var(axis=0).mean()),
              "clean_zero_fraction": float((norms == 0).mean()),
              "mean_cosine_different_sources": different,
              "conditions": {}}
    for kind in LEVELS:
        for level in (1, 2):
            changed = [apply(image, image_id, kind, level)
                       for image, image_id in zip(images, ids)]
            features = np.asarray(embed(changed), dtype=np.float64)
            changed_norm = _normalize(features)
            nonzero = (norms > 0) & (np.linalg.norm(features, axis=1) > 0)
            eligible = np.array([level_eligible(mask, image_id, kind, level)
                                 for mask, image_id in zip(masks, ids)], dtype=bool)
            use = nonzero & eligible
            cosine = float(np.sum(base_norm[use] * changed_norm[use], axis=1).mean()) \
                if use.any() else float("nan")
            result["conditions"][f"{kind}_L{level}"] = {
                "mean_cosine_clean_distorted": cosine,
                "n_nonzero_eligible": int(use.sum()),
                "zero_fraction": float((np.linalg.norm(features, axis=1) == 0).mean()),
                "mean_coord_var": float(features.var(axis=0).mean()),
            }
    return result


def _measure(predict, image, warmup=5, repeats=20):
    for _ in range(warmup):
        predict([image])
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        predict([image])
        times.append((time.perf_counter() - started) * 1000)
    return float(np.median(times))


def _save_pickle(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(value, handle)
    return path.stat().st_size


def _clip_system():
    import torch
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from transformers import CLIPModel, CLIPProcessor

    model_id = "openai/clip-vit-base-patch32"
    report_path = RESULTS / "M4" / "clip_report.json"
    prompt = json.loads(report_path.read_text(encoding="utf-8"))["chosen_prompt"]
    model = CLIPModel.from_pretrained(model_id, local_files_only=True).eval()
    processor = CLIPProcessor.from_pretrained(model_id, local_files_only=True)
    with torch.no_grad():
        texts = [prompt.format(b=breed) for breed in CLASS_NAMES]
        inputs = processor(text=texts, return_tensors="pt", padding=True)
        text = model.text_model(input_ids=inputs["input_ids"],
                                attention_mask=inputs["attention_mask"])
        text_features = model.text_projection(text.pooler_output).cpu().numpy()
    text_features = _normalize(text_features)

    def embed(images):
        pil = []
        for image in images:
            hwc = np.clip(np.transpose(np.asarray(image), (1, 2, 0)), 0, 1)
            pil.append((hwc * 255).round().astype(np.uint8))
        with torch.no_grad():
            inputs = processor(images=pil, return_tensors="pt")
            vision = model.vision_model(pixel_values=inputs["pixel_values"])
            features = model.visual_projection(vision.pooler_output).cpu().numpy()
        return _normalize(features)

    def predict(images):
        return (embed(images) @ text_features.T).argmax(axis=1)

    weights = []
    for filename in ("model.safetensors", "pytorch_model.bin"):
        try:
            weights.append(Path(hf_hub_download(model_id, filename=filename, local_files_only=True)))
            break
        except LocalEntryNotFoundError:
            continue
    if not weights:
        raise FileNotFoundError(f"в локальном кэше {model_id} нет весов")
    cost = {
        "train_steps": 0, "train_examples": 0, "train_seconds": 0.0,
        "n_params": 0, "total_params": int(sum(p.numel() for p in model.parameters())),
        "checkpoint_bytes": int(sum(path.stat().st_size for path in weights)),
        "checkpoint_reference": model_id,
        "weight_files": [path.name for path in weights],
    }
    return embed, predict, cost


def _condition_metrics(predict, images, labels, ids, masks, levels, apply, level_eligible):
    clean_pred = np.asarray(predict(images))
    result = {"clean": _balanced(labels, clean_pred)}
    for kind in levels:
        for level in (1, 2):
            changed = [apply(image, image_id, kind, level) for image, image_id in zip(images, ids)]
            pred = np.asarray(predict(changed))
            eligible = np.array([level_eligible(mask, image_id, kind, level)
                                 for mask, image_id in zip(masks, ids)])
            result[f"{kind}_L{level}"] = _balanced(labels[eligible], pred[eligible])
    return result


def run_atlas(data_root, seed=17):
    import torch
    from pipeline import (_contrastive_once, _prediction_rows, _split_original,
                          _train_classifier)
    from m0_dataset import PetDataset, load_original_image, preprocess_image
    from m1_conv import CnnClassifier
    from m2_hog import fit_linear_probe, hog_lite
    from m0_perturbations import LEVELS, apply, level_eligible
    from train_utils import set_seed

    manifest_rows = read_manifest(MANIFEST)
    mode = json.loads(MANIFEST.with_suffix(".json").read_text(encoding="utf-8"))["mode"]
    clip_per_class = {"compact": 5, "standard": 10}[mode]
    manifest_hash = sha256_manifest(MANIFEST)
    train = PetDataset(data_root, MANIFEST, "train", verify_hash=True)
    validation = PetDataset(data_root, MANIFEST, "validation")
    xtr = np.stack([train[index]["image"] for index in range(len(train))])
    ytr = np.array([train[index]["class_id"] for index in range(len(train))])
    xva = np.stack([validation[index]["image"] for index in range(len(validation))])
    yva = np.array([validation[index]["class_id"] for index in range(len(validation))])
    train_original = [load_original_image(Path(data_root) / row["image_path"]) for row in train.rows]
    val_original = [load_original_image(Path(data_root) / row["image_path"]) for row in validation.rows]

    def pixels(images):
        return np.stack([preprocess_image(image).reshape(-1) for image in images])

    def hog(images):
        return np.stack([hog_lite(preprocess_image(image)) for image in images])

    started = time.perf_counter()
    pix_model = fit_linear_probe(pixels(train_original), ytr, pixels(val_original), yva)["model"]
    pix_seconds = time.perf_counter() - started
    started = time.perf_counter()
    hog_model = fit_linear_probe(hog(train_original), ytr, hog(val_original), yva)["model"]
    hog_seconds = time.perf_counter() - started
    supervised = _train_classifier(data_root, epochs=10, augment_shift=0.0, seed=seed)

    def cnn_features(model, arrays):
        model.eval()
        with torch.no_grad():
            return model.features(torch.as_tensor(arrays, dtype=torch.float32)).numpy()

    started = time.perf_counter()
    contrastive, _, _ = _contrastive_once(data_root, 10, 32, 3e-3, 0.2, seed)
    probe_started = time.perf_counter()
    con_probe = fit_linear_probe(
        cnn_features(contrastive, xtr), ytr, cnn_features(contrastive, xva), yva)["model"]
    contrastive_seconds = contrastive.train_seconds + time.perf_counter() - probe_started
    set_seed(seed)
    random_model = CnnClassifier(num_classes=4)
    random_probe = fit_linear_probe(
        cnn_features(random_model, xtr), ytr, cnn_features(random_model, xva), yva)["model"]
    random_quality = _balanced(yva, random_probe.predict(cnn_features(random_model, xva)))

    def cnn_embed(model, images):
        arrays = np.stack([preprocess_image(image) for image in images])
        return cnn_features(model, arrays)

    def cnn_logits(model, images):
        arrays = np.stack([preprocess_image(image) for image in images])
        model.eval()
        with torch.no_grad():
            return model(torch.as_tensor(arrays, dtype=torch.float32)).numpy()

    predictors = {
        "pixels64-logreg": lambda images: pix_model.predict(pixels(images)),
        "hog-lite": lambda images: hog_model.predict(hog(images)),
        "cnn-supervised-head": lambda images: np.argmax(cnn_logits(supervised["encoder"], images), axis=1),
        "cnn-contrastive-probe": lambda images: con_probe.predict(cnn_embed(contrastive, images)),
    }
    embedders = {
        "pixels64-logreg": pixels,
        "hog-lite": hog,
        "cnn-supervised-head": lambda images: cnn_embed(supervised["encoder"], images),
        "cnn-contrastive-probe": lambda images: cnn_embed(contrastive, images),
        "cnn-random-probe": lambda images: cnn_embed(random_model, images),
        "constant": lambda images: np.ones((len(images), 32), dtype=np.float64),
    }
    clip_embed, clip_predict, clip_cost = _clip_system()
    checkpoint_dir = ROOT / "work" / "checkpoints" / "atlas"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    pix_bytes = _save_pickle(pix_model, checkpoint_dir / "pixels64_probe.pkl")
    hog_bytes = _save_pickle(hog_model, checkpoint_dir / "hog_lite_probe.pkl")
    con_probe_bytes = _save_pickle(con_probe, checkpoint_dir / "contrastive_probe.pkl")
    supervised_path = checkpoint_dir / "supervised_cnn.pt"
    contrastive_path = checkpoint_dir / "contrastive_encoder.pt"
    torch.save({"encoder_state": supervised["encoder"].encoder.state_dict(),
                "head_state": supervised["encoder"].head.state_dict(),
                "config": {"epochs": 10, "seed": seed, "augment_shift": 0.0}}, supervised_path)
    torch.save({"encoder_state": contrastive.encoder.state_dict(),
                "config": {"epochs": 10, "seed": seed, "lr": 0.003, "tau": 0.2}}, contrastive_path)
    encoder_params = sum(parameter.numel() for parameter in contrastive.encoder.parameters())
    probe_params = int(con_probe[-1].coef_.size + con_probe[-1].intercept_.size)
    costs = {
        "pixels64-logreg": {
            "train_steps": int(pix_model[-1].n_iter_[0]), "train_examples": len(ytr),
            "train_seconds": float(pix_seconds),
            "n_params": int(pix_model[-1].coef_.size + pix_model[-1].intercept_.size),
            "scaler_state_values": int(pix_model[0].mean_.size + pix_model[0].var_.size),
            "checkpoint_bytes": int(pix_bytes)},
        "hog-lite": {
            "train_steps": int(hog_model[-1].n_iter_[0]), "train_examples": len(ytr),
            "train_seconds": float(hog_seconds),
            "n_params": int(hog_model[-1].coef_.size + hog_model[-1].intercept_.size),
            "scaler_state_values": int(hog_model[0].mean_.size + hog_model[0].var_.size),
            "checkpoint_bytes": int(hog_bytes)},
        "cnn-supervised-head": {
            "train_steps": supervised["train_steps"], "train_examples": len(ytr),
            "train_seconds": supervised["train_seconds"], "n_params": supervised["n_params"],
            "checkpoint_bytes": supervised_path.stat().st_size},
        "cnn-contrastive-probe": {
            "train_steps": contrastive.train_steps, "train_examples": len(ytr),
            "train_seconds": float(contrastive_seconds), "n_params": encoder_params + probe_params,
            "checkpoint_bytes": contrastive_path.stat().st_size + con_probe_bytes,
            "probe_steps": int(con_probe[-1].n_iter_[0])},
        "clip-zero-shot": clip_cost,
    }

    all_rows, all_predictions = [], []
    summaries, diagnostics, inference = {}, {}, {}
    for split in ("validation", "test"):
        _, originals, masks, labels, ids, sources = _split_original(data_root, split)
        chosen_idx, seen = [], {}
        for index, label in enumerate(labels):
            if seen.get(int(label), 0) < clip_per_class:
                chosen_idx.append(index)
                seen[int(label)] = seen.get(int(label), 0) + 1
        chosen_idx = np.array(chosen_idx, dtype=int)
        clip_images = [originals[index] for index in chosen_idx]
        clip_labels = labels[chosen_idx]
        clip_ids = [ids[index] for index in chosen_idx]
        clip_masks = [masks[index] for index in chosen_idx]
        clip_sources = [sources[index] for index in chosen_idx]
        systems = {name: (predict, originals, labels, ids, masks, sources)
                   for name, predict in predictors.items()}
        systems["clip-zero-shot"] = (clip_predict, clip_images, clip_labels, clip_ids,
                                     clip_masks, clip_sources)
        wide, details, split_rows = {}, [], []
        for name, (predict, images, y, image_ids, image_masks, image_sources) in systems.items():
            clean_pred = np.asarray(predict(images))
            clean_acc = _balanced(y, clean_pred)
            wide[name] = {"clean": clean_acc}
            source_hash = subset_hash(image_sources)
            if name not in inference:
                inference[name] = _measure(predict, images[0])
            conditions = [("clean", 0)] + [(kind, level) for kind in LEVELS for level in (1, 2)]
            for kind, level in conditions:
                if kind == "clean":
                    pred, eligible = clean_pred, np.ones(len(y), dtype=bool)
                else:
                    changed = [apply(image, image_id, kind, level)
                               for image, image_id in zip(images, image_ids)]
                    pred = np.asarray(predict(changed))
                    eligible = np.array([level_eligible(mask, image_id, kind, level)
                                         for mask, image_id in zip(image_masks, image_ids)])
                value = _balanced(y[eligible], pred[eligible])
                clean_reference = _balanced(y[eligible], clean_pred[eligible])
                full_value = _balanced(y, pred)
                key = "clean" if kind == "clean" else f"{kind}_L{level}"
                wide[name][key] = value
                split_rows.append({
                    "run_id": f"atlas-{split}", "method": name, "seed": seed,
                    "split": split, "subset_hash": source_hash,
                    "manifest_sha256": manifest_hash, "transform": kind, "level": level,
                    "metric": "balanced_accuracy", "value": value,
                    "clean_value": clean_reference, "delta_pp": (value - clean_reference) * 100,
                    "n_sources": int(eligible.sum()), "n_excluded": int((~eligible).sum()),
                    "inference_ms": inference[name],
                    "notes": f"full={full_value}; eligible={int(eligible.sum())}/{len(y)}",
                    **{key: value for key, value in costs[name].items() if key in FIELDS},
                })
                details.append({"method": name, "split": split, "transform": kind,
                                "level": level, "balanced_accuracy": value,
                                "clean_balanced_accuracy_same_sources": clean_reference,
                                "balanced_accuracy_full": full_value,
                                "n_sources": int(eligible.sum()),
                                "n_excluded": int((~eligible).sum()),
                                "subset_hash": source_hash})
                all_predictions.extend(_prediction_rows(
                    y, pred, image_ids, image_sources, name, f"atlas-{split}", seed=seed,
                    split=split, transform=kind, level=level, eligible=eligible))
        matched_wide = {
            name: _condition_metrics(predict, clip_images, clip_labels, clip_ids, clip_masks,
                                     LEVELS, apply, level_eligible)
            for name, predict in predictors.items()
        }
        matched_wide["clip-zero-shot"] = _condition_metrics(
            clip_predict, clip_images, clip_labels, clip_ids, clip_masks, LEVELS, apply, level_eligible)
        summaries[split] = {"full_or_clip_subset": wide, "clip_matched": matched_wide,
                            "details": details, "clip_ids": clip_ids,
                            "clip_subset_hash": subset_hash(clip_sources)}
        all_rows.extend(split_rows)
        if split == "validation":
            for name, embed in embedders.items():
                quality = {"cnn-random-probe": random_quality, "constant": 0.25}.get(
                    name, wide.get(name, {}).get("clean"))
                diagnostics[name] = _diagnostics(embed, originals, ids, masks, quality)
                diagnostics[name].update(n_sources=len(ids), subset_hash=subset_hash(sources),
                                         selection="full validation")
            diagnostics["clip-zero-shot"] = _diagnostics(
                clip_embed, clip_images, clip_ids, clip_masks, wide["clip-zero-shot"]["clean"])
            diagnostics["clip-zero-shot"].update(
                n_sources=len(clip_ids), subset_hash=subset_hash(clip_sources),
                selection=f"first {clip_per_class} per class in manifest order")

    out = RESULTS / "matrix"
    out.mkdir(parents=True, exist_ok=True)
    for split in ("validation", "test"):
        suffix = "" if split == "validation" else "_test"
        (out / f"atlas_robustness{suffix}.json").write_text(
            json.dumps(summaries[split]["full_or_clip_subset"], indent=2), encoding="utf-8")
        (out / f"atlas_clip_matched{suffix}.json").write_text(
            json.dumps(summaries[split]["clip_matched"], indent=2), encoding="utf-8")
        (out / f"atlas_details{suffix}.json").write_text(
            json.dumps(summaries[split]["details"], indent=2), encoding="utf-8")
        rows = [row for row in all_rows if row["split"] == split]
        _write_csv(rows, out / f"atlas_representations{suffix}.csv", FIELDS)
        predictions = [row for row in all_predictions if row["split"] == split]
        _write_csv(predictions, out / f"predictions{suffix}.csv", PREDICTION_FIELDS)
    (out / "representation_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8")
    (out / "atlas_costs.json").write_text(json.dumps(costs, indent=2), encoding="utf-8")
    _write_csv(all_rows, RESULTS / "atlas.csv", FIELDS)
    return {"seed": seed, "protocol_status": "post-test exploratory",
            "splits": summaries, "inference_ms": inference,
            "costs": costs, "diagnostics": diagnostics}
