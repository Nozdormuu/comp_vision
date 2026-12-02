import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from m1_conv import (correlate2d, shift_image, check_translation_equivariance,
                     impulse_response, build_cnn, count_parameters)
from m2_hog import sobel, sobel_magnitude_angle, hog_lite
from m3_geometry import (rotation_scale_matrix, make_pair, apply_homography,
                         resize_to_major, reprojection_errors, match_ratio_test,
                         estimate_homography)
from m4_contrastive import (nt_xent_loss, random_shift, random_brightness,
                            positive_pair, macro_precision_at_k)
from m5_localization import (iou, nms, average_precision_05, mask_to_box,
                            foreground_iou, pixel_accuracy)
from m6_attention import attention, patchify, permutation_equivariance_check, \
    mean_pool_invariance, position_sensitivity
from m7_generative import kl_divergence_standard_normal, vae_loss, modes_covered
from m8_diffusion import (linear_betas, alpha_bars, forward_diffuse, oracle_x0,
                          direct_moments, radial_power_spectrum, reverse_step)
from m0_perturbations import (apply as apply_pert, seed_for, shift,
                              gaussian_noise, brightness, gaussian_blur,
                              replace_background, erase_animal,
                              foreground_preserved, is_cropped, level_eligible)


class ConvTests(unittest.TestCase):
    def test_identity_kernel(self):
        img = np.arange(25).reshape(5, 5).astype(float)
        k = np.zeros((3, 3)); k[1, 1] = 1
        np.testing.assert_array_equal(correlate2d(img, k, mode="same"), img)

    def test_constant_image_gives_constant(self):
        img = np.full((8, 8), 2.0)
        k = np.ones((3, 3))
        out = correlate2d(img, k, mode="valid")
        np.testing.assert_allclose(out, 18.0)

    def test_impulse_flips_kernel(self):
        k = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=float)
        out = impulse_response(k, size=7)
        c = 3
        np.testing.assert_array_equal(out[c - 1:c + 2, c - 1:c + 2], np.flipud(np.fliplr(k)))

    def test_shape_valid_same(self):
        img = np.zeros((6, 7))
        k = np.ones((3, 3))
        self.assertEqual(correlate2d(img, k, "valid").shape, (4, 5))
        self.assertEqual(correlate2d(img, k, "same").shape, (6, 7))

    def test_even_kernel_rejected(self):
        with self.assertRaises(ValueError):
            correlate2d(np.zeros((6, 6)), np.ones((2, 2)))

    def test_equivariance_interior_exact(self):
        rng = np.random.default_rng(1)
        img = rng.normal(size=(16, 16))
        k = rng.normal(size=(3, 3))
        r = check_translation_equivariance(img, k)
        self.assertLess(r["interior_max_abs_diff"], 1e-9)
        self.assertGreater(r["border_max_abs_diff"], 0.0)

    def test_cnn_parameter_count_reasonable(self):
        model = build_cnn()
        self.assertGreater(count_parameters(model), 0)

    def test_maxpool_control_is_actual_counterexample(self):
        from pipeline import _spatial_controls
        result = _spatial_controls()
        self.assertGreater(result["maxpool_shift1_output_difference"], 0.0)
        self.assertLess(result["stride2_shift2_interior_max_abs"], 1e-9)
        self.assertGreater(result["stride2_shift1_vs_integer_shift_max_abs"], 0.0)


class HogTests(unittest.TestCase):
    def test_constant_zero_gradient_interior(self):
        img = np.full((16, 16), 0.5)
        gx, gy = sobel(img)
        mag, _ = sobel_magnitude_angle(img)
        self.assertLess(mag[2:-2, 2:-2].max(), 1e-12)

    def test_ramp_direction(self):
        ramp = np.tile(np.linspace(0, 1, 16), (16, 1))
        gx, gy = sobel(ramp)
        inner_x = gx[2:-2, 2:-2].mean()
        inner_y = gy[2:-2, 2:-2].mean()
        self.assertGreater(inner_x, 0)
        self.assertAlmostEqual(inner_y, 0, places=6)

    def test_hog_finite_and_normalized(self):
        rng = np.random.default_rng(2)
        img = rng.random((64, 64))
        feat = hog_lite(img)
        self.assertTrue(np.all(np.isfinite(feat)))
        self.assertAlmostEqual(np.linalg.norm(feat[:36]), 1.0, places=5)

    def test_hog_zero_block_no_nan(self):
        feat = hog_lite(np.zeros((64, 64)))
        self.assertTrue(np.all(np.isfinite(feat)))
        self.assertTrue(np.allclose(feat, 0.0))


class GeometryTests(unittest.TestCase):
    def test_identity_homography_zero_error(self):
        rng = np.random.default_rng(3)
        pts = rng.uniform(0, 50, size=(10, 2))
        H = np.eye(3)
        err = reprojection_errors(H, pts, pts)
        self.assertLess(err.max(), 1e-9)

    def test_rotation_matrix_preserves_center(self):
        H = rotation_scale_matrix(30, 1.0, (20, 20))
        p = np.array([20, 20, 1.0])
        out = H @ p
        np.testing.assert_allclose(out[:2] / out[2], [20, 20], atol=1e-9)

    def test_scale_matrix_scales_distance(self):
        H = rotation_scale_matrix(0, 2.0, (0, 0))
        p = np.array([3, 0, 1.0])
        out = H @ p
        np.testing.assert_allclose(out[:2] / out[2], [6, 0], atol=1e-9)

    def test_resize_to_major(self):
        img = np.zeros((100, 50, 3))
        out, scale = resize_to_major(img, 256)
        self.assertEqual(max(out.shape[:2]), 256)
        self.assertAlmostEqual(scale, 2.56)

    def test_make_pair_returns_valid_homography(self):
        img = np.random.default_rng(4).random((40, 40))
        transformed, H = make_pair(img, 10, 0.9, 0.05)
        self.assertEqual(transformed.shape, img.shape)
        self.assertEqual(H.shape, (3, 3))
        self.assertTrue(np.all(np.isfinite(H)))

    def test_ratio_rejects_ambiguous_zero_second_distance(self):
        src = np.zeros((1, 4))
        dst = np.zeros((2, 4))  # both neighbours at distance 0 -> ambiguous
        self.assertEqual(len(match_ratio_test(src, dst, 0.75)), 0)

    def test_ratio_needs_two_candidates(self):
        src = np.zeros((1, 4))
        dst = np.zeros((1, 4))
        self.assertEqual(len(match_ratio_test(src, dst, 0.75)), 0)

    def test_homography_needs_four_points(self):
        H, mask = estimate_homography(np.zeros((3, 2)), np.zeros((3, 2)))
        self.assertIsNone(H)
        self.assertIsNone(mask)


class ContrastiveTests(unittest.TestCase):
    def test_identical_features_positive_pair(self):
        z = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]]), (4, 1))
        loss = nt_xent_loss(z, temperature=0.2)
        self.assertTrue(np.isfinite(loss))

    def test_odd_rows_rejected(self):
        with self.assertRaises(ValueError):
            nt_xent_loss(np.zeros((3, 4)))

    def test_random_shift_shape(self):
        img = np.random.default_rng(5).random((3, 16, 16))
        out = random_shift(img, 0.05, np.random.default_rng(5))
        self.assertEqual(out.shape, img.shape)

    def test_positive_pair_one_shift_one_brightness_per_view(self):
        import m4_contrastive as m4
        img = np.full((3, 16, 16), 0.5)
        with mock.patch.object(m4, "random_shift",
                               side_effect=lambda im, f, rng: im) as m_shift, \
             mock.patch.object(m4, "random_brightness",
                               side_effect=lambda im, lo, hi, rng: im) as m_bright:
            v1, v2 = m4.positive_pair(img, np.random.default_rng(0))
        self.assertEqual(m_shift.call_count, 2)
        self.assertEqual(m_bright.call_count, 2)
        self.assertEqual(v1.shape, img.shape)
        self.assertEqual(v2.shape, img.shape)

    def test_precision_zero_for_zero_query(self):
        q = np.zeros((1, 4))
        g = np.random.default_rng(6).random((10, 4))
        p = macro_precision_at_k(q, [0], g, [0] * 10, ["q"], [str(i) for i in range(10)])
        self.assertEqual(p, 0.0)

    def test_precision_perfect(self):
        rng = np.random.default_rng(7)
        g = np.vstack([np.tile([1.0, 0.0], (5, 1)), np.tile([0.0, 1.0], (5, 1))])
        g_labels = [0] * 5 + [1] * 5
        q = np.array([[1.0, 0.0], [0.0, 1.0]])
        p = macro_precision_at_k(q, [0, 1], g, g_labels, ["qa", "qb"],
                                 [f"g{i}" for i in range(10)], k=5)
        self.assertEqual(p, 1.0)

    def test_precision_ties_break_by_image_id(self):
        q = np.array([[1.0, 0.0]])
        g = np.tile([1.0, 0.0], (4, 1))  # все similarity одинаковые
        g_ids = ["g3", "g2", "g1", "g0"]  # id в обратном порядке индексам
        g_labels = [1, 1, 0, 0]  # релевантны g0 и g1
        p = macro_precision_at_k(q, [0], g, g_labels, ["q"], g_ids, k=2)
        self.assertEqual(p, 1.0)

    def test_precision_self_excluded_before_k(self):
        q = np.array([[1.0, 0.0]])
        g = np.array([[1.0, 0.0], [0.0, 1.0]])
        p = macro_precision_at_k(q, [0], g, [0, 0], ["g0"], ["g0", "g1"], k=1)
        self.assertEqual(p, 1.0)  # единственный кандидат g1, self "g0" пропущен


class LocalizationTests(unittest.TestCase):
    def test_iou_identical(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)

    def test_iou_disjoint(self):
        self.assertEqual(iou((0, 0, 5, 5), (10, 10, 15, 15)), 0.0)

    def test_iou_degenerate_zero_union(self):
        self.assertEqual(iou((5, 5, 5, 5), (5, 5, 5, 5)), 0.0)

    def test_iou_invalid_box(self):
        with self.assertRaises(ValueError):
            iou((10, 0, 0, 10), (0, 0, 5, 5))

    def test_iou_half(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (5, 0, 15, 10)), 1.0 / 3.0)

    def test_nms_suppresses_overlap(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]])
        scores = np.array([0.9, 0.8, 0.7])
        keep = nms(boxes, scores, 0.5)
        self.assertEqual(list(keep), [0, 2])

    def test_nms_empty(self):
        self.assertEqual(len(nms(np.zeros((0, 4)), np.array([]))), 0)

    def test_nms_tie_broken_by_index(self):
        boxes = np.array([[0, 0, 10, 10], [20, 20, 30, 30]])
        scores = np.array([0.5, 0.5])
        keep = nms(boxes, scores)
        self.assertEqual(list(keep), [0, 1])

    def test_ap_manual_example(self):
        gt = {"a": [(0, 0, 10, 10), (20, 20, 30, 30)]}
        preds = [
            {"image_id": "a", "confidence": 0.9, "box": (0, 0, 10, 10)},
            {"image_id": "a", "confidence": 0.8, "box": (100, 100, 110, 110)},
            {"image_id": "a", "confidence": 0.7, "box": (20, 20, 30, 30)},
        ]
        ap = average_precision_05(preds, gt)
        self.assertAlmostEqual(ap, 0.5 + 0.5 * (2.0 / 3.0), places=6)

    def test_ap_duplicate_is_fp(self):
        gt = {"a": [(0, 0, 10, 10)]}
        preds = [
            {"image_id": "a", "confidence": 0.9, "box": (0, 0, 10, 10)},
            {"image_id": "a", "confidence": 0.8, "box": (0, 0, 10, 10)},
        ]
        ap = average_precision_05(preds, gt)
        self.assertAlmostEqual(ap, 1.0)

    def test_mask_to_box_half_open(self):
        mask = np.zeros((10, 10))
        mask[2:5, 3:7] = 1
        self.assertEqual(mask_to_box(mask), (3, 2, 7, 5))

    def test_foreground_iou_ignore(self):
        gt = np.array([[1, 1], [0, 255]])
        pred = np.array([[1, 0], [0, 1]])
        self.assertAlmostEqual(foreground_iou(pred, gt), 0.5)

    def test_pixel_accuracy(self):
        gt = np.array([[1, 0, 255]])
        pred = np.array([[1, 1, 0]])
        self.assertAlmostEqual(pixel_accuracy(pred, gt), 0.5)


class AttentionTests(unittest.TestCase):
    def test_permutation_equivariance(self):
        rng = np.random.default_rng(8)
        err, out1, out2 = permutation_equivariance_check(rng, T=10, d=8)
        self.assertLess(err, 1e-9)

    def test_mean_pool_invariant(self):
        rng = np.random.default_rng(9)
        err, out1, out2 = permutation_equivariance_check(rng, T=10, d=8)
        self.assertLess(mean_pool_invariance(out1, out2), 1e-9)

    def test_position_changes_result(self):
        rng = np.random.default_rng(10)
        self.assertGreater(position_sensitivity(rng, T=10, d=8), 1e-6)

    def test_patchify_count(self):
        tokens = patchify(np.zeros((64, 64, 3)), patch=8)
        self.assertEqual(tokens.shape, (64, 8 * 8 * 3))

    def test_patchify_bad_divisor(self):
        with self.assertRaises(ValueError):
            patchify(np.zeros((60, 60)), patch=8)

    def test_attention_shapes(self):
        Q = np.ones((5, 4)); K = np.ones((7, 4)); V = np.ones((7, 3))
        out, w = attention(Q, K, V)
        self.assertEqual(out.shape, (5, 3))
        self.assertEqual(w.shape, (5, 7))
        np.testing.assert_allclose(w.sum(axis=1), 1.0)

    def test_causal_mask_future_zero(self):
        rng = np.random.default_rng(11)
        Q = rng.normal(size=(4, 4)); K = rng.normal(size=(4, 4)); V = rng.normal(size=(4, 4))
        _, w = attention(Q, K, V, causal=True)
        upper = np.triu(np.ones((4, 4), bool), k=1)
        self.assertLess(w[upper].max(), 1e-12)


class GenerativeTests(unittest.TestCase):
    def test_kl_zero(self):
        self.assertAlmostEqual(kl_divergence_standard_normal(np.zeros(3), np.zeros(3)), 0.0)

    def test_kl_positive(self):
        self.assertGreater(kl_divergence_standard_normal(np.ones(2), np.zeros(2)), 0.0)

    def test_vae_loss_finite(self):
        rng = np.random.default_rng(12)
        x = rng.random((4, 16))
        loss = vae_loss(x, x, np.zeros((4, 8)), np.zeros((4, 8)), beta=1.0)
        self.assertAlmostEqual(loss, 0.0, places=6)

    def test_modes_covered_perfect(self):
        centers = np.array([[2.0, 0.0], [-2.0, 0.0]])
        samples = np.vstack([np.tile([2.0, 0.0], (50, 1)), np.tile([-2.0, 0.0], (50, 1))])
        r = modes_covered(samples, centers)
        self.assertEqual(r["modes_covered"], 2)
        self.assertEqual(r["outside_fraction"], 0.0)

    def test_modes_covered_requires_points_within_radius(self):
        centers = np.array([[0.0, 0.0], [5.0, 0.0]])
        near = np.tile([0.05, 0.0], (12, 1))  # внутри radius у центра 0
        far = np.tile([6.0, 0.0], (12, 1))  # ближе к центру 1, но на 1.0 > radius
        r = modes_covered(np.vstack([near, far]), centers, radius=0.3, min_points=10)
        self.assertEqual(r["modes_covered"], 1)
        self.assertAlmostEqual(r["outside_fraction"], 0.5)


class DiffusionTests(unittest.TestCase):
    def test_alpha_bar_decreasing(self):
        ab = alpha_bars(linear_betas(100))
        self.assertTrue(np.all(np.diff(ab) < 0))
        self.assertEqual(ab.shape, (100,))

    def test_t0_is_clean(self):
        betas = linear_betas(10)
        x0 = np.array([1.0, 2.0])
        np.testing.assert_array_equal(forward_diffuse(x0, betas, 0, np.zeros(2)), x0)

    def test_oracle_recovers_x0(self):
        betas = linear_betas(100)
        x0 = np.array([0.3, -0.7])
        noise = np.array([1.0, -1.0])
        xt = forward_diffuse(x0, betas, 50, noise)
        recovered = oracle_x0(xt, 50, betas, noise)
        np.testing.assert_allclose(recovered, x0, atol=1e-9)

    def test_direct_moments(self):
        betas = linear_betas(100)
        m = direct_moments(betas, 50)
        self.assertLess(abs(m["mean"]), 0.05)
        self.assertAlmostEqual(m["var"], m["expected_var"], delta=0.02)

    def test_radial_spectrum_shape(self):
        img = np.random.default_rng(13).random((64, 64))
        spec = radial_power_spectrum(img)
        self.assertEqual(len(spec), 46)
        self.assertTrue(np.all(spec >= 0))

    def test_reverse_step_seeded_rng_deterministic(self):
        betas = linear_betas(20)
        x_t = np.array([0.4, -0.2])
        eps = np.array([0.1, 0.3])
        a = reverse_step(x_t, 10, betas, eps, rng=np.random.default_rng(42))
        b = reverse_step(x_t, 10, betas, eps, rng=np.random.default_rng(42))
        np.testing.assert_array_equal(a, b)
        c = reverse_step(x_t, 10, betas, eps, rng=np.random.default_rng(7))
        self.assertFalse(np.array_equal(a, c))

    def test_reverse_step_last_step_noiseless(self):
        betas = linear_betas(20)
        x_t = np.array([0.4, -0.2])
        eps = np.array([0.1, 0.3])
        a = reverse_step(x_t, 1, betas, eps, rng=np.random.default_rng(1))
        b = reverse_step(x_t, 1, betas, eps, rng=np.random.default_rng(2))
        np.testing.assert_array_equal(a, b)


class PerturbationTests(unittest.TestCase):
    def test_clean_is_identity(self):
        img = np.random.default_rng(20).random((3, 64, 64))
        out = apply_pert(img, "Abyssinian_1", "shift", 0)
        np.testing.assert_array_equal(out, img)

    def test_shift_moves_right_with_gray(self):
        img = np.ones((3, 64, 64)) * 0.2
        out = shift(img, 0.1)
        dx = int(round(0.1 * 64))
        np.testing.assert_allclose(out[:, :, :dx], 0.5)
        np.testing.assert_allclose(out[:, :, dx:], 0.2)

    def test_noise_is_deterministic(self):
        img = np.full((3, 64, 64), 0.5)
        a = apply_pert(img, "Bengal_5", "noise", 2)
        b = apply_pert(img, "Bengal_5", "noise", 2)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(seed_for("Bengal_5", "noise", 2), seed_for("Bengal_5", "noise", 2))

    def test_different_ids_different_noise(self):
        img = np.full((3, 64, 64), 0.5)
        a = apply_pert(img, "Bengal_5", "noise", 1)
        b = apply_pert(img, "beagle_5", "noise", 1)
        self.assertFalse(np.array_equal(a, b))

    def test_brightness_clips(self):
        img = np.full((3, 16, 16), 0.9)
        out = brightness(img, 1.3)
        self.assertLessEqual(out.max(), 1.0)
        self.assertGreaterEqual(out.min(), 0.0)

    def test_blur_constant_unchanged(self):
        img = np.full((3, 64, 64), 0.3)
        out = gaussian_blur(img, 1.0)
        np.testing.assert_allclose(out, 0.3, atol=1e-9)

    def test_foreground_preserved_and_cropped(self):
        before = np.zeros((64, 64), np.uint8); before[10:50, 10:50] = 1
        after = before.copy()
        self.assertAlmostEqual(foreground_preserved(before, after), 1.0)
        after[10:50, 10:20] = 0
        frac = foreground_preserved(before, after)
        self.assertTrue(is_cropped(frac)) if frac < 0.9 else None

    def test_replace_background_only_bg(self):
        img = np.zeros((3, 8, 8))
        mask = np.full((8, 8), 1); mask[0, 0] = 2; mask[1, 1] = 3
        out = replace_background(img, mask)
        self.assertEqual(out[0, 0, 0], 0.5)
        self.assertEqual(out[0, 0, 1], 0.0)
        self.assertEqual(out[1, 1, 1], 0.0)

    def test_erase_animal_keeps_background(self):
        img = np.zeros((3, 8, 8))
        mask = np.full((8, 8), 1); mask[0, 0] = 2
        out = erase_animal(img, mask)
        self.assertEqual(out[0, 0, 0], 0.0)
        self.assertEqual(out[0, 3, 3], 0.5)

    def test_level_eligible_non_geometric_always_true(self):
        mask = np.zeros((64, 64), np.uint8); mask[0:2, 0:2] = 1
        for kind in ("brightness", "blur", "noise"):
            for level in (1, 2):
                self.assertTrue(level_eligible(mask, "x", kind, level))

    def test_level_eligible_clean_always_true(self):
        mask = np.zeros((64, 64), np.uint8); mask[30:34, 30:34] = 1
        self.assertTrue(level_eligible(mask, "x", "shift", 0))

    def test_level_eligible_centered_foreground_survives(self):
        mask = np.zeros((64, 64), np.uint8); mask[28:36, 28:36] = 1
        self.assertTrue(level_eligible(mask, "x", "shift", 2))

    def test_level_eligible_cropped_foreground_excluded(self):
        mask = np.zeros((64, 64), np.uint8); mask[28:36, 58:64] = 1
        self.assertFalse(level_eligible(mask, "x", "shift", 2))


if __name__ == "__main__":
    unittest.main()
