import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from check_artifacts import (check_atlas_rows, check_m9, check_prediction_metric,
                             check_retrieval_metric, paired_source_differences)


def prediction(image_id, class_id, y_pred, seed=17, condition="A", level=1,
               eligible=1, common_eligible=1):
    return {"image_id": image_id, "source_id": image_id, "class_id": class_id,
            "y_true": class_id, "y_pred": y_pred, "seed": seed,
            "method": f"M9-{condition}", "run_id": f"M9-{condition}-{seed}",
            "transform": "shift", "level": level, "eligible": eligible,
            "common_eligible": common_eligible, "split": "test"}


class ArtifactTests(unittest.TestCase):
    def test_manifest_sidecar_accepts_crlf(self):
        from m0_dataset import manifest_matches_sidecar
        with TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.csv"
            manifest.write_bytes(b"image_id,split\ncat_1,train\n")
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            manifest.with_suffix(".json").write_text(
                json.dumps({"manifest_sha256": digest}), encoding="utf-8")
            manifest.write_bytes(manifest.read_bytes().replace(b"\n", b"\r\n"))
            self.assertTrue(manifest_matches_sidecar(manifest))

    def test_prediction_metric_is_balanced_and_eligible_only(self):
        rows = [prediction(f"{class_id}-{index}", class_id,
                           class_id if index == 0 else (class_id + 1) % 4)
                for class_id in range(4) for index in range(2)]
        rows.append(prediction("excluded", 0, 1, eligible=0))
        errors = check_prediction_metric(rows, 0.5, "fixture")
        self.assertEqual(errors, [])
        errors = check_prediction_metric(rows, 0.75, "fixture")
        self.assertTrue(any("0.500000" in error for error in errors))

    def test_prediction_metric_rejects_missing_class(self):
        rows = [prediction("a", 0, 0), prediction("b", 1, 1, eligible=0)]
        errors = check_prediction_metric(rows, 1.0, "fixture")
        self.assertTrue(any("класс" in error for error in errors))

    def test_retrieval_metric_recomputed_from_top5(self):
        rows = []
        for class_id in range(4):
            for rank in range(1, 6):
                relevant = int(not (class_id == 0 and rank == 1))
                rows.append({"query_id": f"q{class_id}", "query_class": class_id,
                             "gallery_id": f"g{class_id}-{rank}", "gallery_class": class_id if relevant else 1,
                             "rank": rank, "similarity": 1.0 - rank / 10,
                             "relevant": relevant})
        self.assertEqual(check_retrieval_metric(rows, 0.95, "fixture"), [])
        self.assertTrue(check_retrieval_metric(rows[:-1], 0.95, "fixture"))

    def test_paired_differences_average_levels_then_seeds(self):
        rows = []
        for seed in (17, 29):
            for cond in ("A", "B"):
                for level in (1, 2):
                    rows.append(prediction("a", 0, 0 if cond == "A" or level == 2 else 1,
                                           seed, cond, level))
                    rows.append(prediction("b", 1, 1, seed, cond, level))
                    rows.append(prediction("c", 1, 1 if cond == "A" else 0,
                                           seed, cond, level))
        values = paired_source_differences(rows, [17, 29])
        self.assertAlmostEqual(values["a"], -0.5)
        self.assertAlmostEqual(values["b"], 0.0)
        self.assertAlmostEqual(values["c"], -1.0)

    def test_m9_requires_common_subset_and_all_runs(self):
        rows = []
        for seed in (17, 29, 43):
            for cond in ("A", "B"):
                for level in (0, 1, 2):
                    for class_id in range(4):
                        for index in range(3):
                            image_id = f"{class_id}-{index}"
                            rows.append(prediction(image_id, class_id, class_id, seed, cond,
                                                   level, common_eligible=int(index < 2)))
        report = {"seeds": [17, 29, 43], "family": "shift", "n_sources_main": 8,
                  "paired_interval_distorted": {"effect": 0.0, "ci95": [0.0, 0.0]},
                  "paired_interval_clean": {"effect": 0.0, "ci95": [0.0, 0.0]},
                  "per_seed_effects_distorted": [0.0, 0.0, 0.0],
                  "per_seed_effects_clean": [0.0, 0.0, 0.0],
                  "training": [{"seed": seed, "condition": condition, "updates": 160}
                               for seed in (17, 29, 43) for condition in ("A", "B")]}
        self.assertEqual(check_m9(report, rows), [])
        self.assertTrue(check_m9(report, rows[1:]))
        mismatched = dict(report)
        mismatched["training"] = [dict(row) for row in report["training"]]
        mismatched["training"][1]["updates"] = 159
        self.assertTrue(any("updates" in error for error in check_m9(mismatched, rows)))

    def test_interface_retrieval_breaks_ties_by_image_id(self):
        from interface import VisionLab
        lab = VisionLab()
        lab._gallery = (np.array([[1.0, 0.0], [1.0, 0.0]]), ["b", "a"],
                        np.array([0, 0]))
        lab._image_embedding = lambda images: np.array([[1.0, 0.0]])
        result = lab.retrieve(np.zeros((2, 2, 3)), k=2)
        self.assertEqual([hit["image_id"] for hit in result["results"]], ["a", "b"])

    def test_interface_retrieval_excludes_path_self(self):
        from interface import VisionLab
        lab = VisionLab()
        lab._gallery = (np.array([[1.0, 0.0], [0.9, 0.1]]), ["a", "b"], np.array([0, 0]))
        lab._image_embedding = lambda images: np.array([[1.0, 0.0]])
        result = lab.retrieve("a.jpg", k=2)
        self.assertEqual([hit["image_id"] for hit in result["results"]], ["b"])

    def test_series_candidates_form_connected_groups(self):
        from pipeline import _series_assignments
        groups = _series_assignments(
            [{"left_id": "a", "right_id": "b"},
             {"left_id": "b", "right_id": "c"},
             {"left_id": "outside", "right_id": "a"}], ["a", "b", "c", "x"])
        self.assertEqual(groups["a"], groups["b"])
        self.assertEqual(groups["b"], groups["c"])
        self.assertNotEqual(groups["a"], groups["x"])

    def test_atlas_requires_costs_and_common_split_coverage(self):
        base = {"run_id": "atlas-validation", "method": "hog-lite", "seed": 17,
                "split": "validation", "subset_hash": "abc", "manifest_sha256": "def",
                "transform": "clean", "level": 0, "metric": "balanced_accuracy",
                "value": 0.5, "clean_value": 0.5, "delta_pp": 0.0, "n_sources": 40,
                "n_excluded": 0, "train_steps": 1, "train_examples": 120,
                "train_seconds": 1.0, "inference_ms": 1.0, "n_params": 100,
                "checkpoint_bytes": 100, "notes": ""}
        rows = []
        for split in ("validation", "test"):
            for method in ("pixels64-logreg", "hog-lite", "cnn-supervised-head",
                           "cnn-contrastive-probe", "clip-zero-shot"):
                for transform in ("clean", "shift", "rotate", "brightness", "blur", "noise"):
                    for level in ((0,) if transform == "clean" else (1, 2)):
                        row = dict(base, split=split, run_id=f"atlas-{split}", method=method,
                                   transform=transform, level=level)
                        if method == "clip-zero-shot":
                            row.update(train_steps=0, train_examples=0, train_seconds=0.0,
                                       n_params=0)
                        rows.append(row)
        self.assertEqual(check_atlas_rows(rows), [])
        broken = [dict(row) for row in rows]
        broken[0]["checkpoint_bytes"] = 0
        self.assertTrue(any("checkpoint" in error for error in check_atlas_rows(broken)))

    def test_interface_smoke_serializes_all_public_methods(self):
        from pipeline import stage_interface_smoke
        row = {"split": "validation", "image_id": "cat_1", "image_path": "images/cat_1.jpg"}
        lab = mock.Mock()
        lab.classify.return_value = {"label": "Abyssinian", "method": "CLIP"}
        lab.retrieve.return_value = {"results": [], "method": "CLIP"}
        lab.localize.return_value = {"box": [1, 2, 3, 4], "mask": np.array([[0, 1], [1, 0]])}
        with TemporaryDirectory() as tmp, \
                mock.patch("pipeline.read_manifest", return_value=[row]), \
                mock.patch("interface.VisionLab", return_value=lab):
            output = Path(tmp) / "interface_smoke.json"
            result = stage_interface_smoke(Path(tmp), output=output)
            self.assertEqual(output.read_text(encoding="utf-8"),
                             __import__("json").dumps(result, indent=2, ensure_ascii=False))
        self.assertEqual(result["image_id"], "cat_1")
        self.assertEqual(result["localize"]["foreground_pixels"], 2)
        self.assertNotIn("mask", result["localize"])
        lab.classify.assert_called_once()
        lab.retrieve.assert_called_once()
        lab.localize.assert_called_once()


if __name__ == "__main__":
    unittest.main()
