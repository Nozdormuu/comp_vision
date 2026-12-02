import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "work" / "results"
sys.path.insert(0, str(ROOT / "starter"))

from common import sha256_manifest


def _flag(value):
    return str(value).strip().lower() in {"1", "true", "yes"}


def _close(left, right, tolerance=1e-9):
    left_array = np.asarray(left, dtype=float)
    right_array = np.asarray(right, dtype=float)
    return (left_array.shape == right_array.shape
            and bool(np.isfinite(left_array).all())
            and bool(np.all(np.abs(left_array - right_array) <= tolerance)))


def check_prediction_metric(rows, expected, context):
    used = [row for row in rows if _flag(row.get("eligible", 1))]
    if not used:
        return [f"{context}: нет eligible-предсказаний"]
    labels = {int(row["y_true"]) for row in used}
    if labels != {0, 1, 2, 3}:
        return [f"{context}: eligible-набор должен содержать все классы 0..3, найдено {sorted(labels)}"]
    recalls = []
    for class_id in range(4):
        group = [row for row in used if int(row["y_true"]) == class_id]
        recalls.append(sum(int(row["y_true"]) == int(row["y_pred"]) for row in group) / len(group))
    actual = float(np.mean(recalls))
    if not _close(actual, expected):
        return [f"{context}: balanced accuracy из predictions={actual:.6f}, в отчёте={float(expected):.6f}"]
    return []


def check_retrieval_metric(rows, expected, context):
    errors = []
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["query_id"]].append(row)
    if not grouped:
        return [f"{context}: нет retrieval-строк"]
    per_class = defaultdict(list)
    for query_id, group in grouped.items():
        group.sort(key=lambda row: int(row["rank"]))
        if [int(row["rank"]) for row in group] != [1, 2, 3, 4, 5]:
            errors.append(f"{context}/{query_id}: нужны ровно ранги 1..5")
            continue
        query_class = int(group[0]["query_class"])
        if any(int(row["query_class"]) != query_class for row in group):
            errors.append(f"{context}/{query_id}: меняется query_class")
        if any(row["gallery_id"] == query_id for row in group):
            errors.append(f"{context}/{query_id}: self не исключён")
        ordered = sorted(group, key=lambda row: (-float(row["similarity"]), row["gallery_id"]))
        if [row["gallery_id"] for row in group] != [row["gallery_id"] for row in ordered]:
            errors.append(f"{context}/{query_id}: нарушен порядок similarity/image_id")
        hits = []
        for row in group:
            relevant = int(row["relevant"])
            if relevant != int(int(row["gallery_class"]) == query_class):
                errors.append(f"{context}/{query_id}: relevant не соответствует классам")
            hits.append(0 if _flag(row.get("refusal", 0)) else relevant)
        per_class[query_class].append(float(np.mean(hits)))
    if set(per_class) != {0, 1, 2, 3}:
        errors.append(f"{context}: запросы должны покрывать классы 0..3")
    else:
        actual = float(np.mean([np.mean(per_class[class_id]) for class_id in range(4)]))
        if not _close(actual, expected):
            errors.append(f"{context}: macro precision@5={actual:.6f}, в отчёте={float(expected):.6f}")
    return errors


def _source_differences(rows, seeds, levels):
    selected = [row for row in rows if _flag(row.get("common_eligible", 1))
                and int(row["level"]) in levels and int(row["seed"]) in seeds]
    order = list(dict.fromkeys(row["source_id"] for row in selected))
    values = {}
    for source_id in order:
        seed_effects = []
        for seed in seeds:
            condition_values = {}
            for condition in ("A", "B"):
                level_values = []
                for level in levels:
                    matches = [row for row in selected if row["source_id"] == source_id
                               and int(row["seed"]) == seed and int(row["level"]) == level
                               and row["method"] == f"M9-{condition}"]
                    if len(matches) != 1:
                        raise ValueError(
                            f"{source_id}/seed={seed}/{condition}/level={level}: "
                            f"ожидалась одна строка, найдено {len(matches)}")
                    row = matches[0]
                    level_values.append(float(int(row["y_true"]) == int(row["y_pred"])))
                condition_values[condition] = float(np.mean(level_values))
            seed_effects.append(condition_values["B"] - condition_values["A"])
        values[source_id] = float(np.mean(seed_effects))
    if not values:
        raise ValueError("нет общих eligible source_id")
    return values


def paired_source_differences(rows, seeds):
    return _source_differences(rows, seeds, (1, 2))


def _macro_effect(differences, labels_by_source):
    by_class = defaultdict(list)
    for source_id, value in differences.items():
        by_class[labels_by_source[source_id]].append(value)
    if set(by_class) != {0, 1, 2, 3}:
        raise ValueError(f"в общем наборе должны быть классы 0..3, найдено {sorted(by_class)}")
    return float(np.mean([np.mean(by_class[class_id]) for class_id in range(4)]))


def check_m9(report, rows):
    errors = []
    seeds = [int(seed) for seed in report.get("seeds", [])]
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        errors.append("M9: нужны минимум три различных seed")
    training = {(int(row["seed"]), row["condition"]): int(row["updates"])
                for row in report.get("training", [])}
    for seed in seeds:
        if training.get((seed, "A")) is None or training.get((seed, "B")) is None:
            errors.append(f"M9: нет updates для пары seed={seed}")
        elif training[(seed, "A")] != training[(seed, "B")]:
            errors.append(f"M9: updates A/B различаются для seed={seed}")
    expected_runs = {f"M9-{condition}-{seed}" for seed in seeds for condition in ("A", "B")}
    actual_runs = {row["run_id"] for row in rows}
    if actual_runs != expected_runs:
        errors.append(f"M9: runs не совпадают: ожидалось {sorted(expected_runs)}, найдено {sorted(actual_runs)}")
    common = [row for row in rows if _flag(row.get("common_eligible", 0))]
    sources = list(dict.fromkeys(row["source_id"] for row in common))
    labels_by_source = {}
    for row in common:
        source_id = row["source_id"]
        label = int(row["y_true"])
        if source_id in labels_by_source and labels_by_source[source_id] != label:
            errors.append(f"M9: у {source_id} меняется класс")
        labels_by_source[source_id] = label
        if int(row["class_id"]) != label:
            errors.append(f"M9: class_id != y_true у {source_id}")
    if report.get("n_sources_main") != len(sources):
        errors.append(f"M9: n_sources_main={report.get('n_sources_main')}, predictions дают {len(sources)}")
    try:
        distorted = paired_source_differences(common, seeds)
        clean = _source_differences(common, seeds, (0,))
        from protocol import paired_stratified_interval
        labels = np.array([labels_by_source[source_id] for source_id in sources])
        for key, differences in (("distorted", distorted), ("clean", clean)):
            values = np.array([differences[source_id] for source_id in sources])
            if report.get("has_clusters"):
                from pipeline import _cluster_bootstrap
                assignments = report.get("cluster_assignments", {})
                groups = np.array([assignments[source_id] for source_id in sources])
                expected = _cluster_bootstrap(values, labels, groups, repeats=2000, seed=2026)
            else:
                expected = paired_stratified_interval(values, labels, sources, repeats=2000, seed=2026)
            actual = report.get(f"paired_interval_{key}")
            if not actual:
                errors.append(f"M9: нет paired_interval_{key}")
            else:
                for field in ("effect", "ci95"):
                    if not _close(actual[field], expected[field]):
                        errors.append(f"M9: paired_interval_{key}.{field} не пересчитывается из predictions")
            per_seed = []
            for seed in seeds:
                one_seed = _source_differences(common, [seed], (1, 2) if key == "distorted" else (0,))
                per_seed.append(_macro_effect(one_seed, labels_by_source))
            reported = report.get(f"per_seed_effects_{key}", [])
            if len(reported) != len(seeds) or any(not _close(a, b) for a, b in zip(reported, per_seed)):
                errors.append(f"M9: per_seed_effects_{key} не пересчитываются из predictions")
    except (ValueError, KeyError, TypeError) as exc:
        errors.append(f"M9: нельзя пересчитать эффект: {exc}")
    return errors


def check_atlas_rows(rows):
    errors = []
    methods = {"pixels64-logreg", "hog-lite", "cnn-supervised-head",
               "cnn-contrastive-probe", "clip-zero-shot"}
    conditions = {("clean", 0)} | {(kind, level) for kind in
                                  ("shift", "rotate", "brightness", "blur", "noise")
                                  for level in (1, 2)}
    for split in ("validation", "test"):
        split_rows = [row for row in rows if row["split"] == split]
        actual = {(row["method"], row["transform"], int(row["level"])) for row in split_rows}
        expected = {(method, transform, level) for method in methods
                    for transform, level in conditions}
        if actual != expected:
            errors.append(f"atlas/{split}: неполный или лишний набор метод×условие")
        if len(split_rows) != len(expected):
            errors.append(f"atlas/{split}: дубли строк")
    for index, row in enumerate(rows):
        context = f"atlas строка {index + 2} ({row.get('method')}/{row.get('split')})"
        for field in ("subset_hash", "manifest_sha256"):
            if not row.get(field):
                errors.append(f"{context}: пустой {field}")
        try:
            value = float(row["value"])
            clean = float(row["clean_value"])
            delta = float(row["delta_pp"])
            if not math.isfinite(value) or not _close(delta, (value - clean) * 100):
                errors.append(f"{context}: value/delta_pp не согласованы")
            if int(row["n_sources"]) <= 0 or float(row["inference_ms"]) <= 0:
                errors.append(f"{context}: некорректные n_sources/inference_ms")
            if float(row["train_seconds"]) < 0 or int(row["train_examples"]) < 0:
                errors.append(f"{context}: некорректная стоимость обучения")
            is_clip = row["method"] == "clip-zero-shot"
            if int(row["n_params"]) < 0 or (not is_clip and int(row["n_params"]) == 0):
                errors.append(f"{context}: n_params должен быть trainable; для frozen CLIP = 0")
            if int(row["checkpoint_bytes"]) <= 0:
                errors.append(f"{context}: checkpoint/reference bytes должны быть > 0")
            if is_clip and (int(row["train_steps"]) != 0 or int(row["train_examples"]) != 0):
                errors.append(f"{context}: zero-shot CLIP не должен иметь обучение")
            if not is_clip and int(row["train_steps"]) <= 0:
                errors.append(f"{context}: нет train_steps")
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"{context}: некорректное числовое поле: {exc}")
    return errors


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def check_all(root=ROOT):
    root = Path(root)
    results = root / "work" / "results"
    errors = []
    required = [
        "M0/dataset_report.json", "M1/cnn_report.json", "M2/hog_report.json",
        "M3/geometry_report.json", "M4/contrastive_report.json", "M4/clip_report.json",
        "M4/query_examples.csv", "M4/retrieval_predictions.csv", "M4/clip_predictions.csv",
        "M4/clip_retrieval_predictions.csv", "M4/clip_text_similarities.csv",
        "M5/localization_report.json", "M6/attention_report.json",
        "M7M8/vae_pca_report.json", "M7M8/gen2d_report.json",
        "M7M8/m8_spectra_report.json", "M9/final_report.json", "M9/predictions.csv",
        "matrix/atlas_representations.csv", "matrix/atlas_representations_test.csv",
        "matrix/predictions.csv", "matrix/predictions_test.csv", "interface_smoke.json",
        "figures/m0_dataset_grid.png", "figures/m1_curves.png", "figures/m2_sobel_canny.png",
        "figures/m3_matches.png", "figures/m4_clip_heatmap.png", "figures/m5_panels.png",
        "figures/m5_equivariance.png", "figures/m6_stft.png", "figures/m7_reconstruction.png",
        "figures/m7_interpolations.png", "figures/m7_prior_samples.png",
        "figures/m7m8_gen2d_scatter.png", "figures/m8_ddpm_trajectories.png",
        "figures/m8_spectra.png", "figures/atlas_matrix.png", "figures/m9_effects.png",
    ]
    for relative in required:
        if not (results / relative).is_file():
            errors.append(f"нет обязательного артефакта work/results/{relative}")
    if errors:
        return errors

    manifest = root / "work" / "manifests" / "manifest.csv"
    sidecar = _read_json(manifest.with_suffix(".json"))
    if sidecar.get("manifest_sha256") != sha256_manifest(manifest):
        errors.append("manifest: sidecar hash не совпадает")
    m0 = _read_json(results / "M0" / "dataset_report.json")
    if not m0.get("sidecar_ok") or not m0.get("image_hash_verified"):
        errors.append("M0: проверка хешей не подтверждена")

    m1 = _read_json(results / "M1" / "cnn_report.json")
    m1_config = _read_json(root / "work" / "configs" / "M1.json")
    if m1["config"]["epochs"] != m1_config["train"]["epochs"]:
        errors.append("M1: epochs в config и report различаются")
    m1_predictions = _read_csv(results / "M1" / "predictions.csv")
    for report_key, method in (("no_augmentation", "cnn-no-aug"),
                               ("shift_augmentation", "cnn-shift-aug")):
        rows = [row for row in m1_predictions if row["method"] == method]
        errors.extend(check_prediction_metric(rows, m1[report_key]["val_balanced_accuracy"],
                                              f"M1/{method}"))

    m2 = _read_json(results / "M2" / "hog_report.json")
    m2_predictions = _read_csv(results / "M2" / "predictions.csv")
    for report_key, method in (("pixels", "pixels64-logreg"), ("hog_lite", "hog-lite")):
        rows = [row for row in m2_predictions if row["method"] == method]
        errors.extend(check_prediction_metric(rows, m2[report_key]["val_balanced_accuracy"],
                                              f"M2/{method}"))

    m4 = _read_json(results / "M4" / "contrastive_report.json")
    m4_config = _read_json(root / "work" / "configs" / "M4.json")
    for field in ("epochs", "batch", "lr", "tau"):
        config_field = "temperature" if field == "tau" else field
        if not _close(m4["config"][field], m4_config["contrastive"][config_field]):
            errors.append(f"M4: {field} в config и report различается")
    if list(m4["config"]["seeds"]) != list(m4_config["seeds"]):
        errors.append("M4: seeds в config и report различаются")
    m4_predictions = _read_csv(results / "M4" / "predictions.csv")
    for method, summary in m4["methods"].items():
        for entry in summary["per_seed"]:
            for split in ("validation", "test"):
                split_key = "val" if split == "validation" else "test"
                rows = [row for row in m4_predictions if row["method"] == method
                        and int(row["seed"]) == entry["seed"] and row["split"] == split]
                errors.extend(check_prediction_metric(
                    rows, entry[f"{split_key}_balanced_accuracy"],
                    f"M4/{method}/seed={entry['seed']}/{split}"))

    retrieval_predictions = _read_csv(results / "M4" / "retrieval_predictions.csv")
    for method, summary in m4["methods"].items():
        for entry in summary["per_seed"]:
            for split in ("validation", "test"):
                split_key = "val" if split == "validation" else "test"
                rows = [row for row in retrieval_predictions if row["method"] == method
                        and int(row["seed"]) == entry["seed"] and row["split"] == split]
                errors.extend(check_retrieval_metric(
                    rows, entry[f"{split_key}_macro_precision@5"],
                    f"M4/{method}/seed={entry['seed']}/{split}"))

    clip = _read_json(results / "M4" / "clip_report.json")
    clip_predictions = _read_csv(results / "M4" / "clip_predictions.csv")
    for split, key in (("validation", "val_balanced_accuracy"),
                       ("test", "test_balanced_accuracy")):
        rows = [row for row in clip_predictions if row["split"] == split]
        errors.extend(check_prediction_metric(rows, clip[key], f"CLIP/{split}"))

    clip_retrieval = _read_csv(results / "M4" / "clip_retrieval_predictions.csv")
    for split, key in (("validation", "val_macro_precision@5"),
                       ("test", "test_macro_precision@5")):
        rows = [row for row in clip_retrieval if row["split"] == split]
        errors.extend(check_retrieval_metric(rows, clip[key], f"CLIP retrieval/{split}"))
    heatmap = _read_csv(results / "M4" / "clip_text_similarities.csv")
    heatmap_ids = {row["query_id"] for row in heatmap}
    outcomes = {outcome: len({row["query_id"] for row in heatmap if row["outcome"] == outcome})
                for outcome in ("successful", "failed")}
    if clip.get("n_heatmap_queries") != 6 or len(heatmap_ids) != 6 or outcomes != {
            "successful": 3, "failed": 3} or len(heatmap) != 24:
        errors.append("CLIP heatmap: нужны 3 successful + 3 failed query и 4 text similarity на каждый")

    m5 = _read_json(results / "M5" / "localization_report.json")
    localization = _read_csv(results / "M5" / "localization.csv")
    for split, summary in m5["splits"].items():
        ious = [float(row["fg_iou"]) for row in localization if row["split"] == split]
        if len(ious) != summary["n_images"] or not _close(np.mean(ious), summary["mean_foreground_iou"]):
            errors.append(f"M5/{split}: localization.csv не даёт mean_foreground_iou")

    m9 = _read_json(results / "M9" / "final_report.json")
    m9_config = _read_json(root / "work" / "configs" / "M9.json")
    if list(m9["seeds"]) != list(m9_config["seeds"]) or m9["epochs"] != m9_config["budget"]["epochs"]:
        errors.append("M9: seeds/epochs в config и report различаются")
    errors.extend(check_m9(m9, _read_csv(results / "M9" / "predictions.csv")))

    atlas_rows = _read_csv(results / "matrix" / "atlas_representations.csv") + \
        _read_csv(results / "matrix" / "atlas_representations_test.csv")
    errors.extend(check_atlas_rows(atlas_rows))
    atlas_predictions = _read_csv(results / "matrix" / "predictions.csv") + \
        _read_csv(results / "matrix" / "predictions_test.csv")
    clip_per_class = {"compact": 5, "standard": 10}.get(sidecar.get("mode"))
    for split in ("validation", "test"):
        clip_clean = [row for row in atlas_predictions if row["split"] == split
                      and row["method"] == "clip-zero-shot" and row["transform"] == "clean"]
        counts = {class_id: len({row["image_id"] for row in clip_clean
                                 if int(row["class_id"]) == class_id}) for class_id in range(4)}
        if any(count != clip_per_class for count in counts.values()):
            errors.append(f"atlas/{split}: CLIP subset по классам {counts}, ожидалось {clip_per_class}")
    for row in atlas_rows:
        selected = [prediction for prediction in atlas_predictions
                    if prediction["split"] == row["split"]
                    and prediction["method"] == row["method"]
                    and prediction["transform"] == row["transform"]
                    and int(prediction["level"]) == int(row["level"])]
        errors.extend(check_prediction_metric(
            selected, row["value"],
            f"atlas/{row['split']}/{row['method']}/{row['transform']}L{row['level']}"))

    vae = _read_json(results / "M7M8" / "vae_pca_report.json")
    m7_config = _read_json(root / "work" / "configs" / "M7.json")
    if vae["config"]["epochs"] != m7_config["vae"]["epochs"] or not _close(
            vae["config"]["lr"], m7_config["vae"]["lr"]):
        errors.append("M7: VAE epochs/lr в config и report различаются")
    gen2d = _read_json(results / "M7M8" / "gen2d_report.json")
    if gen2d["updates"]["gan"] != m7_config["gan"]["updates"] or \
            gen2d["updates"]["ddpm"] != _read_json(root / "work" / "configs" / "M8.json")["diffusion"]["updates"]:
        errors.append("M7/M8: updates в config и gen2d report различаются")
    return errors


def main():
    parser = argparse.ArgumentParser(description="Проверка внутренней согласованности результатов")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    errors = check_all(args.root)
    report = {"ok": not errors, "errors": errors}
    output = Path(args.root) / "work" / "results" / "artifact_check.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if errors:
        print("\n".join(f"ERROR: {error}" for error in errors))
        return 1
    print("OK: метрики, predictions, конфиги, затраты и протокол M9 согласованы")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
