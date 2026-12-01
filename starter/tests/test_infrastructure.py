import csv
import json
from pathlib import Path
import pickle
import tempfile
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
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


if __name__ == "__main__":
    unittest.main()
