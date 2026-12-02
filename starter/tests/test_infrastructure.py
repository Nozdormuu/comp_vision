import csv
import json
from contextlib import ExitStack
from pathlib import Path
import pickle
import tempfile
import types
import unittest
from unittest import mock
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import reproduce
import numpy as np
from make_manifest import build_manifest, write_manifest
from baseline import run
from protocol import paired_stratified_interval, stable_seed
from smoke import synthetic_pet


class ProtocolTests(unittest.TestCase):
    def test_rejects_pseudoreplication(self):
        with self.assertRaisesRegex(ValueError, "source_id"):
            paired_stratified_interval([0, 1, 0, 1], [0, 0, 1, 1], ["a", "a", "b", "c"])

    def test_macro_not_micro_average(self):
        result = paired_stratified_interval([1, 1, 0, 0, 0, 0], [0, 0, 1, 1, 1, 1], range(6))
        self.assertEqual(result["effect"], 0.5)
        self.assertEqual(result["ci95"], [0.5, 0.5])

    def test_pair_reversal(self):
        d = np.array([0, 1, -1, 1, 0, -1, 1, 0])
        y = np.repeat(range(4), 2)
        a = paired_stratified_interval(d, y, range(8))
        b = paired_stratified_interval(-d, y, range(8))
        self.assertAlmostEqual(a["effect"], -b["effect"])
        np.testing.assert_allclose(a["ci95"], [-b["ci95"][1], -b["ci95"][0]])

    def test_seed_namespaces(self):
        self.assertEqual(stable_seed("a", 1), stable_seed("a", 1))
        self.assertNotEqual(stable_seed("a|b", "c"), stable_seed("a", "b|c"))


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "pets"
        synthetic_pet(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_deterministic_disjoint_splits(self):
        rows = build_manifest(self.root, counts=(5, 3, 4))
        self.assertEqual(rows, build_manifest(self.root, counts=(5, 3, 4)))
        parts = {s: {r["source_id"] for r in rows if r["split"] == s}
                 for s in ("train", "validation", "test")}
        self.assertFalse(parts["train"] & parts["test"])
        self.assertFalse(parts["train"] & parts["validation"])
        self.assertEqual([len(parts[s]) for s in parts], [20, 12, 16])
        path = self.root / "manifest.csv"
        meta = write_manifest(rows, path, {"synthetic": True})
        self.assertEqual(meta["n"], 48)
        with path.open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 48)

    def test_rejects_duplicate_image_bytes(self):
        src = self.root / "images/Abyssinian_1.jpg"
        dst = self.root / "images/Bengal_12.jpg"
        dst.write_bytes(src.read_bytes())
        with self.assertRaisesRegex(ValueError, "Exact duplicate"):
            build_manifest(self.root, counts=(5, 3, 4))

    def test_rejects_official_overlap(self):
        path = self.root / "annotations/test.txt"
        path.write_text(path.read_text() + "\nAbyssinian_1 1 1 1")
        with self.assertRaisesRegex(ValueError, "overlap"):
            build_manifest(self.root, counts=(5, 3, 4))

    def test_rejects_empty_manifest_and_conflicting_sidecar_path(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            write_manifest([], self.root / "empty.csv", {})
        rows = build_manifest(self.root, counts=(5, 3, 4))
        with self.assertRaisesRegex(ValueError, ".csv"):
            write_manifest(rows, self.root / "manifest.json", {})


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "pets"
        synthetic_pet(self.root)
        self.rows = build_manifest(self.root, counts=(5, 3, 4))
        self.manifest = self.root / "manifest.csv"
        self.out = self.root / "results"
        write_manifest(self.rows, self.manifest, {"synthetic": True})

    def tearDown(self):
        self.tmp.cleanup()

    def overwrite_without_sidecar(self):
        self.manifest.with_suffix(".json").unlink()
        with self.manifest.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)

    def test_rejects_manifest_changed_after_freeze(self):
        with self.manifest.open("a", encoding="utf-8") as f:
            f.write("\n")
        with self.assertRaisesRegex(ValueError, "Manifest hash mismatch"):
            run(self.root, self.manifest, self.out)

    def test_crlf_checkout_matches_lf_sidecar(self):
        data = self.manifest.read_bytes().replace(b"\r\n", b"\n")
        self.manifest.write_bytes(data.replace(b"\n", b"\r\n"))
        summary = run(self.root, self.manifest, self.out)
        metadata = json.loads(self.manifest.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(summary["manifest_sha256"], metadata["manifest_sha256"])

    def test_rejects_renamed_duplicate_image(self):
        first = self.rows[0]
        other = next(r for r in self.rows if r["split"] == "validation")
        other["image_sha256"] = first["image_sha256"]
        other["image_path"] = first["image_path"]
        self.overwrite_without_sidecar()
        with self.assertRaisesRegex(ValueError, "Exact duplicate"):
            run(self.root, self.manifest, self.out)

    def test_rejects_leakage_between_validation_and_test(self):
        validation = next(r for r in self.rows if r["split"] == "validation")
        test = next(r for r in self.rows if r["split"] == "test")
        test["source_id"] = validation["source_id"]
        self.overwrite_without_sidecar()
        with self.assertRaisesRegex(ValueError, "Source leakage"):
            run(self.root, self.manifest, self.out)

    def test_rejects_changed_image(self):
        path = self.root / self.rows[0]["image_path"]
        path.write_bytes(path.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "Image hash mismatch"):
            run(self.root, self.manifest, self.out)

    def test_saved_model_and_predictions_restore_without_test_images(self):
        # A validation run must not load the held-out test images.
        for row in self.rows:
            if row["split"] == "test":
                (self.root / row["image_path"]).unlink()
        summary = run(self.root, self.manifest, self.out)
        self.assertEqual(summary["split"], "validation")
        self.assertEqual(summary["n_eval"], 12)
        with (self.out / "model.pkl").open("rb") as f:
            model = pickle.load(f)  # This test has just created the trusted file.
        with (self.out / "predictions.csv").open(newline="", encoding="utf-8") as f:
            predictions = list(csv.DictReader(f))
        from PIL import Image
        restored = []
        for row in self.rows:
            if row["split"] == "validation":
                with Image.open(self.root / row["image_path"]) as im:
                    pixels = np.asarray(im.convert("RGB").resize(
                        (16, 16), Image.Resampling.BILINEAR), dtype=np.float32)
                restored.append(pixels.reshape(-1) / 255)
        np.testing.assert_array_equal(model.predict(np.stack(restored)),
                                      [int(r["y_pred"]) for r in predictions])
        self.assertEqual(json.loads((self.out / "summary.json").read_text()), summary)


class ReproduceFlowTests(unittest.TestCase):
    """Regression tests for reproduce.py orchestration (mocks + temp dirs only,
    no dataset downloads and no model weights)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fake_root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _run_main(self, argv, run_all_return):
        ref_dir = self.fake_root / "work" / "reports"
        ref_dir.mkdir(parents=True)
        (ref_dir / "reference_results.json").write_text("{}", encoding="utf-8")
        patches = [
            mock.patch.object(reproduce, "ROOT", self.fake_root),
            mock.patch.object(reproduce, "check_deps", return_value=True),
            mock.patch.object(reproduce, "ensure_data", return_value=True),
            mock.patch.object(reproduce, "build_manifest", return_value=True),
            mock.patch.object(reproduce, "run_all", return_value=run_all_return),
            mock.patch.object(reproduce, "compare",
                              return_value=[{"metric": "m2_hog", "ok": True}]),
            mock.patch.object(reproduce, "print_table", return_value=True),
            mock.patch.object(sys, "argv", ["reproduce.py"] + argv),
        ]
        with ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            return reproduce.main()

    def _read_report(self):
        path = self.fake_root / "work" / "results" / "reproduction_report.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def test_clip_stage_failure_fails_full_run(self):
        def fake_run(cmd, label):
            return label != "clip"

        with mock.patch.object(reproduce, "run", side_effect=fake_run), \
                mock.patch.object(reproduce, "_ensure_clip", return_value=True):
            done, ok = reproduce.run_all(self.fake_root, "compact", None)
        self.assertFalse(ok)
        self.assertNotIn("clip", done)
        self.assertIn("figures", done)  # поздние обязательные этапы всё равно доходят

    def test_missing_clip_weights_fail_run_without_launching_clip(self):
        launched = []
        with mock.patch.object(
                reproduce, "run",
                side_effect=lambda cmd, label: launched.append(label) or True), \
                mock.patch.object(reproduce, "_ensure_clip", return_value=False):
            done, ok = reproduce.run_all(self.fake_root, "compact", None)
        self.assertFalse(ok)
        self.assertNotIn("clip", launched)
        self.assertNotIn("clip", done)

    def test_ensure_clip_reports_download_failure(self):
        import inspect
        self.assertNotIn("skip_run_ok",
                         inspect.signature(reproduce._ensure_clip).parameters)
        fake_hub = types.ModuleType("huggingface_hub")
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
            self.assertFalse(reproduce._ensure_clip())  # нет snapshot_download
            fake_hub.snapshot_download = lambda *a, **k: "/cache/clip"
            self.assertTrue(reproduce._ensure_clip())
            def boom(*a, **k):
                raise RuntimeError("offline")
            fake_hub.snapshot_download = boom
            self.assertFalse(reproduce._ensure_clip())

    def test_interface_smoke_runs_before_artifact_check(self):
        launched = []
        with mock.patch.object(
                reproduce, "run",
                side_effect=lambda cmd, label: launched.append(label) or True), \
                mock.patch.object(reproduce, "_ensure_clip", return_value=True):
            done, ok = reproduce.run_all(self.fake_root, "compact", None)
        self.assertTrue(ok)
        self.assertEqual(launched[-2:], ["smoke", "check"])
        self.assertEqual(done[-2:], ["smoke", "check"])

    def test_other_stage_failure_still_aborts_run(self):
        def fake_run(cmd, label):
            return label != "m2"

        with mock.patch.object(reproduce, "run", side_effect=fake_run), \
                mock.patch.object(reproduce, "_ensure_clip", return_value=True):
            done, ok = reproduce.run_all(self.fake_root, "compact", None)
        self.assertFalse(ok)
        self.assertNotIn("figures", done)

    def test_strict_returns_1_when_stage_failed_but_compare_passed(self):
        code = self._run_main(["--strict", "--skip-data"], (["m2"], False))
        self.assertEqual(code, 1)
        self.assertFalse(self._read_report()["all_ok"])

    def test_all_ok_false_without_strict_keeps_exit_code_0(self):
        code = self._run_main(["--skip-data"], (["m2"], False))
        self.assertEqual(code, 0)
        self.assertFalse(self._read_report()["all_ok"])

    def test_all_ok_true_only_when_run_and_compare_pass(self):
        code = self._run_main(["--strict", "--skip-data"], (["m2"], True))
        self.assertEqual(code, 0)
        self.assertTrue(self._read_report()["all_ok"])

    def test_partial_compare_reads_only_selected_stage_files(self):
        results = self.fake_root / "work" / "results"
        m2 = results / "M2"
        m2.mkdir(parents=True)
        (m2 / "hog_report.json").write_text(json.dumps({
            "hog_lite": {"val_balanced_accuracy": 0.50},
            "pixels": {"val_balanced_accuracy": 0.40},
        }), encoding="utf-8")
        # Файлы НЕвыбранных стадий битые/отсутствуют: любое чтение = провал теста.
        baseline = results / "baseline"
        baseline.mkdir(parents=True)
        (baseline / "summary.json").write_text("not json", encoding="utf-8")
        ref_path = self.fake_root / "ref.json"
        ref_path.write_text(json.dumps({"m2_hog": 0.50, "m2_pixels": 0.40}),
                            encoding="utf-8")
        with mock.patch.object(reproduce, "ROOT", self.fake_root):
            rows = reproduce.compare(ref_path, {"m2"})
        self.assertEqual([r["metric"] for r in rows], ["m2_hog", "m2_pixels"])
        self.assertTrue(all(r["ok"] for r in rows))

    def test_full_compare_keeps_all_metric_rows(self):
        results = self.fake_root / "work" / "results"
        files = {
            "baseline/summary.json": {"balanced_accuracy": 0.5},
            "M1/cnn_report.json": {
                "no_augmentation": {"val_balanced_accuracy": 0.5},
                "shift_augmentation": {"val_balanced_accuracy": 0.6}},
            "M2/hog_report.json": {
                "hog_lite": {"val_balanced_accuracy": 0.5},
                "pixels": {"val_balanced_accuracy": 0.4}},
            "M3/geometry_report.json": {
                "validation_eval": [{"method": "ratio", "mean_inlier_frac": 0.5}]},
            "M4/contrastive_report.json": {
                "probe_balanced_accuracy_median": 0.5,
                "retrieval_precision@5_median": 0.5},
            "M4/clip_report.json": {
                "val_balanced_accuracy": 0.5, "test_balanced_accuracy": 0.5},
            "M5/localization_report.json": {
                "mean_foreground_iou": 0.5, "ap50_pred": 0.5},
            "M6/attention_report.json": {
                "distill_kl": 0.1, "permutation_equivariance_max_abs": 0.0},
            "matrix/atlas_robustness.json": {
                "hog-lite": {"clean": 0.5},
                "clip-zero-shot": {"clean": 0.5, "blur_L2": 0.5}},
            "M9/final_report.json": {"paired_interval_distorted": {"effect": 0.5}},
            "M7M8/gen2d_report.json": {
                "gan": {"modes_covered": 7}, "ddpm": {"modes_covered": 7}},
        }
        for rel, payload in files.items():
            path = results / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload), encoding="utf-8")
        manifests = self.fake_root / "work" / "manifests"
        manifests.mkdir(parents=True)
        (manifests / "manifest.json").write_text(
            json.dumps({"manifest_sha256": "abc123", "n": 48}), encoding="utf-8")
        ref = {
            "manifest_sha256": "abc123", "manifest_n": 48,
            "baseline_balanced_accuracy": 0.5,
            "m1_noaug": 0.5, "m1_shiftaug": 0.6,
            "m2_hog": 0.5, "m2_pixels": 0.4,
            "m3_ratio_inliers": 0.5,
            "m4_probe": 0.5, "m4_search": 0.5,
            "clip_val": 0.5, "clip_test": 0.5,
            "m5_iou": 0.5, "m5_ap50": 0.5,
            "m6_distill_kl": 0.1, "m6_perm_equivariance": 0.0,
            "atlas_hog_clean": 0.5, "atlas_clip_clean": 0.5,
            "atlas_clip_blur_L2": 0.5,
            "m9_effect_pp": 50.0,
            "gen2d_gan_modes": 7, "gen2d_ddpm_modes": 7,
        }
        ref_path = self.fake_root / "ref.json"
        ref_path.write_text(json.dumps(ref), encoding="utf-8")
        with mock.patch.object(reproduce, "ROOT", self.fake_root):
            rows = reproduce.compare(ref_path)
        self.assertEqual(len(rows), 22)
        self.assertTrue(all(r["ok"] for r in rows))


if __name__ == "__main__":
    unittest.main()
