import numpy as np


def linear_betas(T=100, start=1e-4, end=0.1):
    return np.linspace(start, end, T)


def alpha_bars(betas):
    alphas = 1.0 - np.asarray(betas, dtype=np.float64)
    return np.cumprod(alphas)


def forward_diffuse(x0, betas, t, noise):
    ab = alpha_bars(betas)
    if t == 0:
        return np.asarray(x0, dtype=np.float64)
    abt = ab[t - 1]
    return np.sqrt(abt) * np.asarray(x0, dtype=np.float64) + np.sqrt(1 - abt) * noise


def reverse_step(x_t, t, betas, eps_pred, rng=None):
    rng = rng or np.random.default_rng()
    betas = np.asarray(betas, dtype=np.float64)
    ab = alpha_bars(betas)
    beta_t = betas[t - 1]
    alpha_t = 1.0 - beta_t
    ab_t = ab[t - 1]
    ab_prev = ab[t - 2] if t - 1 > 0 else 1.0

    x0_pred = (x_t - np.sqrt(1 - ab_t) * eps_pred) / np.sqrt(ab_t)
    mean = (np.sqrt(ab_prev) * beta_t * x0_pred + np.sqrt(alpha_t) * (1 - ab_prev) * x_t) / (1 - ab_t)
    var = beta_t * (1 - ab_prev) / (1 - ab_t)
    if t - 1 == 0:
        return mean
    return mean + np.sqrt(var) * rng.normal(size=np.shape(x_t))


def oracle_x0(x_t, t, betas, noise):
    ab = alpha_bars(betas)
    abt = ab[t - 1]
    return (x_t - np.sqrt(1 - abt) * noise) / np.sqrt(abt)


def direct_moments(betas, t):
    abt = alpha_bars(betas)[t - 1]
    rng = np.random.default_rng(0)
    eps = rng.normal(size=(20000, 1))
    xt = np.sqrt(1 - abt) * eps
    return {"mean": float(xt.mean()), "var": float(xt.var()), "expected_var": float(1 - abt)}


def build_eps_net(in_dim=3, hidden=64):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, 2))


def radial_power_spectrum(image):
    img = np.asarray(image, dtype=np.float64)
    if img.ndim == 3:
        img = img.mean(axis=-1)
    f = np.fft.fftshift(np.fft.fft2(img))
    power = np.abs(f) ** 2 / img.size
    h, w = img.shape
    cy, cx = h // 2, w // 2
    ys, xs = np.mgrid[0:h, 0:w]
    r = np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2).astype(int)
    rmax = r.max()
    radial = np.zeros(rmax + 1)
    counts = np.zeros(rmax + 1)
    np.add.at(radial, r.ravel(), power.ravel())
    np.add.at(counts, r.ravel(), 1)
    counts[counts == 0] = 1
    return radial / counts


def add_white_noise(image, sigma=0.08, rng=None):
    rng = rng or np.random.default_rng()
    return np.asarray(image, dtype=np.float64) + rng.normal(0, sigma, np.shape(image))
