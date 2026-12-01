import numpy as np

SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)


def to_gray(image):
    x = np.asarray(image, dtype=np.float64)
    if x.ndim == 2:
        return x
    if x.shape[0] == 3:
        r, g, b = x[0], x[1], x[2]
    elif x.shape[-1] == 3:
        r, g, b = x[..., 0], x[..., 1], x[..., 2]
    else:
        raise ValueError("не нашёл три канала")
    return 0.299 * r + 0.587 * g + 0.114 * b


def sobel(gray):
    from m1_conv import correlate2d
    gx = correlate2d(gray, SOBEL_X, mode="same")
    gy = correlate2d(gray, SOBEL_Y, mode="same")
    return gx, gy


def sobel_magnitude_angle(gray):
    gx, gy = sobel(gray)
    mag = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx)
    return mag, ang


def _signed_to_unsigned(ang):
    a = np.mod(ang, np.pi)
    return a


def hog_lite(image, cells=8, bins=9):
    gray = to_gray(image)
    h, w = gray.shape
    if h % cells or w % cells:
        raise ValueError("размер должен делиться на размер ячейки")
    mag, ang = sobel_magnitude_angle(gray)
    ang = _signed_to_unsigned(ang)
    pos = ang / (np.pi / bins)
    lo = np.floor(pos).astype(int) % bins
    hi = (lo + 1) % bins
    weight_hi = pos - np.floor(pos)
    weight_lo = 1.0 - weight_hi

    nh, nw = h // cells, w // cells
    hist = np.zeros((nh, nw, bins), dtype=np.float64)
    for cy in range(nh):
        for cx in range(nw):
            ys = slice(cy * cells, (cy + 1) * cells)
            xs = slice(cx * cells, (cx + 1) * cells)
            m = mag[ys, xs].ravel()
            l = lo[ys, xs].ravel()
            hp = hi[ys, xs].ravel()
            wl = weight_lo[ys, xs].ravel()
            wh = weight_hi[ys, xs].ravel()
            for b in range(bins):
                contrib = np.where(l == b, m * wl, 0.0) + np.where(hp == b, m * wh, 0.0)
                hist[cy, cx, b] = contrib.sum()

    blocks = []
    eps = 1e-6
    for by in range(nh - 1):
        for bx in range(nw - 1):
            block = hist[by:by + 2, bx:bx + 2, :].ravel()
            norm = np.sqrt((block ** 2).sum() + eps ** 2)
            blocks.append(block / norm if norm > 0 else block)
    return np.concatenate(blocks)


def fit_linear_probe(features_train, y_train, features_eval, y_eval,
                     C_values=(0.1, 1.0, 10.0)):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # Per §M2/§M4 the regularisation grid is chosen on clean-validation, and the
    # same grid is shared by both linear models; the distorted conditions are then
    # evaluated with the frozen C (never used for selection).
    best = None
    cv_scores = {}
    for C in C_values:
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(C=C, max_iter=2000, random_state=17))
        model.fit(features_train, y_train)
        acc = balanced_accuracy_score(y_eval, model.predict(features_eval))
        cv_scores[C] = float(acc)
        if best is None or acc > best[1]:
            best = (C, acc, model)
    return {"C": best[0], "balanced_accuracy": best[1], "model": best[2],
            "cv_scores": cv_scores, "selection": "clean-validation"}


def canny_reference(gray_uint8, low, high):
    import cv2
    blurred = cv2.GaussianBlur(gray_uint8, (5, 5), 1.0)
    return cv2.Canny(blurred, low, high, apertureSize=3, L2gradient=True)
