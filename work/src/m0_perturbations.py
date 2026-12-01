import numpy as np

from common import sha256_text
from m3_geometry import rotation_scale_matrix, apply_homography

LEVELS = {
    "shift": (0.05, 0.10),
    "rotate": (10.0, 20.0),
    "brightness": (0.7, 1.3),
    "blur": (0.5, 1.0),
    "noise": (0.03, 0.08),
}

GEOMETRIC = ("shift", "rotate")

FILL = 0.5


def seed_for(image_id, kind, level):
    return int(sha256_text(f"{image_id}|{kind}|{level}")[:16], 16)


def _rng(image_id, kind, level):
    return np.random.default_rng(seed_for(image_id, kind, level))


def shift(image, frac, fill=FILL):
    x = np.asarray(image, dtype=np.float64)
    out = np.full_like(x, fill)
    dx = int(round(frac * x.shape[-1]))
    if dx <= 0:
        return out.copy()
    out[..., :, dx:] = x[..., :, :-dx]
    return out


def rotate(image, angle_deg, fill=FILL):
    x = np.asarray(image)
    h, w = x.shape[-2:]
    if x.ndim == 3 and x.shape[0] in (3,):
        xh = np.transpose(x, (1, 2, 0))
        H = rotation_scale_matrix(angle_deg, 1.0, (w / 2 - 0.5, h / 2 - 0.5))
        warped = apply_homography(xh, H, (h, w), fill=fill)
        return np.transpose(warped, (2, 0, 1))
    H = rotation_scale_matrix(angle_deg, 1.0, (w / 2 - 0.5, h / 2 - 0.5))
    return apply_homography(x, H, (h, w), fill=fill)


def brightness(image, factor):
    return np.clip(np.asarray(image, dtype=np.float64) * factor, 0.0, 1.0)


def _gaussian_kernel(sigma):
    radius = max(1, int(round(3 * sigma)))
    ax = np.arange(-radius, radius + 1)
    k = np.exp(-(ax ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def _blur_axis(x, kernel, axis):
    pad = len(kernel) // 2
    pad_width = [(0, 0)] * x.ndim
    pad_width[axis] = (pad, pad)
    padded = np.pad(x, pad_width, mode="edge")
    out = np.zeros_like(x)
    n = x.shape[axis]
    for i, wgt in enumerate(kernel):
        sl = [slice(None)] * x.ndim
        sl[axis] = slice(i, i + n)
        out += wgt * padded[tuple(sl)]
    return out


def gaussian_blur(image, sigma, ref=64):
    x = np.asarray(image, dtype=np.float64)
    h, w = x.shape[-2:]
    sigma = sigma * min(h, w) / ref
    if sigma <= 0:
        return x.copy()
    k = _gaussian_kernel(sigma)
    out = _blur_axis(x, k, axis=-2)
    out = _blur_axis(out, k, axis=-1)
    return out


def gaussian_noise(image, sigma, rng):
    noise = rng.normal(0.0, sigma, np.shape(image))
    return np.clip(np.asarray(image, dtype=np.float64) + noise, 0.0, 1.0)


def apply(image, image_id, kind, level):
    if level == 0:
        return np.array(image, dtype=np.float64, copy=True)
    if kind not in LEVELS:
        raise ValueError(f"неизвестное воздействие: {kind}")
    value = LEVELS[kind][level - 1]
    rng = _rng(image_id, kind, level)
    if kind == "shift":
        return shift(image, value)
    if kind == "rotate":
        return rotate(image, value)
    if kind == "brightness":
        return brightness(image, value)
    if kind == "blur":
        return gaussian_blur(image, value)
    if kind == "noise":
        return gaussian_noise(image, value, rng)
    raise AssertionError(kind)


def foreground_preserved(mask_before, mask_after):
    before = np.asarray(mask_before) == 1
    after = np.asarray(mask_after) == 1
    if before.sum() == 0:
        return float("nan")
    return float(after.sum() / before.sum())


def is_cropped(preserved, tol=0.10):
    return bool(preserved < (1.0 - tol))


def level_eligible(mask, image_id, kind, level, tol=0.10):
    """Foreground-retention rule for geometric transforms (§3.2).

    A shift/rotate can push part of the animal behind the frame border; if more
    than ``tol`` of the foreground area is lost the sample is flagged
    ``cropped_object`` and dropped from the label-preserving geometry metric.
    Colour/blur/noise never move the object, so they are always eligible.
    """
    if kind not in GEOMETRIC or level == 0:
        return True
    before = np.asarray(mask) == 1
    if kind == "shift":
        after = shift(before.astype(np.float64),
                      LEVELS[kind][level - 1], fill=0.0) > 0.5
    else:
        after = rotate(before.astype(np.float64),
                       LEVELS[kind][level - 1], fill=0.0) > 0.5
    preserved = foreground_preserved(before, after.astype(np.uint8))
    return not is_cropped(preserved, tol=tol)


def replace_background(image, mask, fill=FILL):
    x = np.array(image, dtype=np.float64, copy=True)
    bg = np.asarray(mask) == 2
    if x.ndim == 3 and x.shape[0] == 3:
        x[:, bg] = fill
    elif x.ndim == 3:
        x[bg, :] = fill
    else:
        x[bg] = fill
    return x


def erase_animal(image, mask, fill=FILL):
    x = np.array(image, dtype=np.float64, copy=True)
    animal = (np.asarray(mask) == 1) | (np.asarray(mask) == 3)
    if x.ndim == 3 and x.shape[0] == 3:
        x[:, animal] = fill
    elif x.ndim == 3:
        x[animal, :] = fill
    else:
        x[animal] = fill
    return x


def build_transform_grid(image, image_id, kinds=None):
    kinds = kinds or list(LEVELS)
    rows = [("clean", 0, np.asarray(image, dtype=np.float64))]
    for kind in kinds:
        for level in (1, 2):
            rows.append((kind, level, apply(image, image_id, kind, level)))
    return rows
