import numpy as np


def rotation_scale_matrix(angle_deg, scale, center):
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    cx, cy = center
    to_origin = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
    rot = np.array([[scale * c, -scale * s, 0],
                    [scale * s, scale * c, 0],
                    [0, 0, 1]], dtype=np.float64)
    back = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=np.float64)
    return back @ rot @ to_origin


def apply_homography(image, H, out_shape=None, fill=128):
    img = np.asarray(image, dtype=np.float64)
    if img.ndim == 2:
        img = img[..., None]
    h, w = img.shape[:2]
    oh, ow = out_shape or (h, w)
    inv = np.linalg.inv(H)

    ys, xs = np.mgrid[0:oh, 0:ow]
    ones = np.ones_like(xs)
    dst = np.stack([xs, ys, ones], axis=-1).reshape(-1, 3).T
    src = inv @ dst
    src /= src[2:3]
    sx, sy = src[0], src[1]

    out = np.full((oh, ow, img.shape[2]), float(fill), dtype=np.float64)
    x0 = np.floor(sx).astype(int)
    y0 = np.floor(sy).astype(int)
    fx = sx - x0
    fy = sy - y0
    valid = (x0 >= 0) & (y0 >= 0) & (x0 < w - 1) & (y0 < h - 1)
    x0 = np.clip(x0, 0, w - 2)
    y0 = np.clip(y0, 0, h - 2)
    for ch in range(img.shape[2]):
        plane = img[..., ch]
        top = plane[y0, x0] * (1 - fx) + plane[y0, x0 + 1] * fx
        bot = plane[y0 + 1, x0] * (1 - fx) + plane[y0 + 1, x0 + 1] * fx
        vals = top * (1 - fy) + bot * fy
        flat = out[..., ch].reshape(-1)
        flat[valid] = vals[valid]
        out[..., ch] = flat.reshape(oh, ow)
    return out[..., 0] if out.shape[2] == 1 else out


def resize_to_major(image, major=256):
    img = np.asarray(image)
    h, w = img.shape[:2]
    scale = major / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    ys = (np.arange(nh) / scale).astype(int).clip(0, h - 1)
    xs = (np.arange(nw) / scale).astype(int).clip(0, w - 1)
    return img[ys][:, xs], scale


def make_pair(image, angle_deg, scale, dx_frac):
    img = np.asarray(image)
    h, w = img.shape[:2]
    center = (w / 2.0 - 0.5, h / 2.0 - 0.5)
    rs = rotation_scale_matrix(angle_deg, scale, center)
    shift = np.array([[1, 0, dx_frac * w], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    H = shift @ rs
    transformed = apply_homography(img, H, out_shape=(h, w), fill=128)
    return transformed, H


def _to_gray_uint8(image):
    img = np.asarray(image)
    if img.ndim == 3:
        img = img.mean(axis=2)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8) if img.max() > 1 else (img * 255).astype(np.uint8)
    return img


def extract_sift(image):
    import cv2
    gray = _to_gray_uint8(image)
    sift = cv2.SIFT_create()
    kps, desc = sift.detectAndCompute(gray, None)
    pts = np.array([kp.pt for kp in kps], dtype=np.float64) if kps else np.zeros((0, 2))
    if desc is None:
        desc = np.zeros((0, 128), dtype=np.float32)
    return pts, desc


def pairwise_distances(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return np.zeros((len(a), len(b)))
    diff = a[:, None, :] - b[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=2))


def match_nearest(desc_src, desc_dst):
    if len(desc_src) == 0 or len(desc_dst) == 0:
        return np.zeros((0, 2), dtype=int)
    D = pairwise_distances(desc_src, desc_dst)
    j = D.argmin(axis=1)
    return np.column_stack([np.arange(len(desc_src)), j]).astype(int)


def match_ratio_test(desc_src, desc_dst, ratio=0.75):
    if len(desc_src) < 1 or len(desc_dst) < 2:
        return np.zeros((0, 2), dtype=int)
    D = pairwise_distances(desc_src, desc_dst)
    order = np.argsort(D, axis=1)[:, :2]
    rows = np.arange(len(desc_src))
    j1, j2 = order[:, 0], order[:, 1]
    d1 = D[rows, j1]
    d2 = D[rows, j2]
    keep = np.zeros(len(desc_src), dtype=bool)
    nz = d2 > 0
    keep[nz] = d1[nz] < ratio * d2[nz]
    return np.column_stack([rows[keep], j1[keep]]).astype(int)


def _points(matches, pts_src, pts_dst):
    m = np.asarray(matches, dtype=int)
    if len(m) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2))
    return pts_src[m[:, 0]], pts_dst[m[:, 1]]


def estimate_homography(pts_src, pts_dst):
    import cv2
    if len(pts_src) < 4:
        return None, None
    H, mask = cv2.findHomography(pts_src.astype(np.float64),
                                 pts_dst.astype(np.float64),
                                 cv2.RANSAC, 3.0)
    if H is None or not np.all(np.isfinite(H)):
        return None, None
    return H, (mask.ravel().astype(bool) if mask is not None else None)


def reprojection_errors(H, pts_src, pts_dst):
    p = np.column_stack([pts_src, np.ones(len(pts_src))])
    proj = (H @ p.T).T
    proj = proj[:, :2] / proj[:, 2:3]
    return np.sqrt(((proj - pts_dst) ** 2).sum(axis=1))


def inlier_fraction_by_gt(H_gt, pts_src, pts_dst, tol=3.0):
    if len(pts_src) == 0:
        return float("nan")
    err = reprojection_errors(H_gt, pts_src, pts_dst)
    return float((err <= tol).mean()), err


def evaluate_pair(image, angle_deg, scale, dx_frac, ratio=0.75):
    img = np.asarray(image)
    work, _ = resize_to_major(img, 256)
    transformed, H_gt = make_pair(work, angle_deg, scale, dx_frac)

    pts_a, desc_a = extract_sift(work)
    pts_b, desc_b = extract_sift(transformed)
    matches = match_ratio_test(desc_a, desc_b, ratio)
    ps, pd = _points(matches, pts_a, pts_b)

    H, ransac_mask = estimate_homography(ps, pd)
    result = {"n_matches": int(len(matches)), "failed": H is None,
              "n_sift_src": int(len(pts_a)), "n_sift_dst": int(len(pts_b))}
    if H is None or len(ps) == 0:
        result.update({"inlier_frac_gt": float("nan"), "median_err": float("nan")})
        return result
    frac, err = inlier_fraction_by_gt(H_gt, ps, pd)
    result["inlier_frac_gt"] = frac
    result["median_err"] = float(np.median(err))
    if ransac_mask is not None:
        result["ransac_inliers"] = int(ransac_mask.sum())
    return result


def _score_matches(H_gt, ps, pd, failed):
    if failed or len(ps) == 0:
        return {"inlier_frac_gt": float("nan"), "median_err": float("nan"),
                "failed": bool(failed)}
    frac, err = inlier_fraction_by_gt(H_gt, ps, pd)
    return {"inlier_frac_gt": frac, "median_err": float(np.median(err)),
            "failed": False}


def evaluate_pair_methods(image, angle_deg, scale, dx_frac, ratio=0.75):
    img = np.asarray(image)
    work, _ = resize_to_major(img, 256)
    transformed, H_gt = make_pair(work, angle_deg, scale, dx_frac)
    pts_a, desc_a = extract_sift(work)
    pts_b, desc_b = extract_sift(transformed)

    out = {}
    m = match_nearest(desc_a, desc_b)
    ps, pd = _points(m, pts_a, pts_b)
    out["nearest"] = _score_matches(H_gt, ps, pd, failed=False)
    out["nearest"]["n_matches"] = int(len(m))

    m = match_ratio_test(desc_a, desc_b, ratio)
    ps, pd = _points(m, pts_a, pts_b)
    out["ratio"] = _score_matches(H_gt, ps, pd, failed=False)
    out["ratio"]["n_matches"] = int(len(m))

    H, mask = estimate_homography(ps, pd)
    if H is None:
        out["ratio_ransac"] = {"inlier_frac_gt": float("nan"),
                               "median_err": float("nan"), "failed": True,
                               "n_matches": int(len(m))}
    else:
        scored = _score_matches(H_gt, ps[mask], pd[mask], failed=False)
        out["ratio_ransac"] = {"inlier_frac_gt": scored["inlier_frac_gt"],
                               "median_err": scored["median_err"], "failed": False,
                               "n_matches": int(mask.sum())}
    return out
