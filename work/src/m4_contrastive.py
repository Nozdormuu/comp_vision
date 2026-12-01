import numpy as np


def nt_xent_loss(z, temperature=0.2, return_matrix=False):
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] % 2 != 0:
        raise ValueError("нужно [2N, d] с чётным числом строк")
    n2 = z.shape[0]
    n = n2 // 2
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    z = z / norms

    sim = (z @ z.T) / temperature
    sim = sim - sim.max(axis=1, keepdims=True)
    np.fill_diagonal(sim, -np.inf)
    pos = (np.arange(n2) + n) % n2

    exp_sim = np.exp(sim - sim.max(axis=1, keepdims=True))
    np.fill_diagonal(exp_sim, 0.0)
    denom = exp_sim.sum(axis=1)
    numer = np.exp(sim[np.arange(n2), pos])
    loss = -np.log(numer / denom)
    if return_matrix:
        return float(loss.mean()), sim
    return float(loss.mean())


def nt_xent_torch(z, temperature=0.2):
    import torch
    import torch.nn.functional as F

    z = F.normalize(z, dim=1)
    n2 = z.shape[0]
    n = n2 // 2
    sim = z @ z.t() / temperature
    mask = torch.eye(n2, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask, -1e9)
    pos = (torch.arange(n2, device=z.device) + n) % n2
    return F.cross_entropy(sim, pos)


class ProjectionHead:

    def __init__(self, in_dim=32, hidden=32, out_dim=16):
        try:
            import torch.nn as nn
            self.module = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))
        except ImportError:
            self.module = None


def random_shift(image, max_frac=0.05, rng=None):
    rng = rng or np.random.default_rng()
    h, w = image.shape[-2:]
    dy = int(rng.integers(-int(max_frac * h), int(max_frac * h) + 1))
    dx = int(rng.integers(-int(max_frac * w), int(max_frac * w) + 1))
    out = np.full_like(image, 0.5, dtype=np.float64)
    ys, ye = max(0, dy), min(h, h + dy)
    xs, xe = max(0, dx), min(w, w + dx)
    out[..., ys:ye, xs:xe] = image[..., ys - dy:ye - dy, xs - dx:xe - dx]
    return out


def random_brightness(image, low=0.8, high=1.2, rng=None):
    rng = rng or np.random.default_rng()
    factor = rng.uniform(low, high)
    return np.clip(np.asarray(image, dtype=np.float64) * factor, 0.0, 1.0)


def positive_pair(image, rng):
    def one_view(img):
        v = random_shift(img, 0.05, rng)
        v = random_shift(v, 0.05, rng)
        return random_brightness(v, 0.8, 1.2, rng)
    return one_view(image), one_view(image)


def macro_precision_at_k(query_emb, query_labels, gallery_emb, gallery_labels,
                         query_ids, gallery_ids, k=5):
    q = np.asarray(query_emb, dtype=np.float64)
    g = np.asarray(gallery_emb, dtype=np.float64)
    q_labels = np.asarray(query_labels)
    g_labels = np.asarray(gallery_labels)
    per_class = {}
    for i in range(len(q)):
        rel_hits = 0
        qn = np.linalg.norm(q[i])
        if qn == 0:
            prec = 0.0
        else:
            sims = (g @ q[i]) / (np.linalg.norm(g, axis=1) * qn + 1e-12)
            order = np.argsort(-sims)
            picked = []
            for j in order:
                if gallery_ids[j] == query_ids[i]:
                    continue
                picked.append(j)
                if len(picked) == k:
                    break
            rel_hits = sum(g_labels[j] == q_labels[i] for j in picked)
            prec = rel_hits / k
        per_class.setdefault(q_labels[i], []).append(prec)
    macro = float(np.mean([np.mean(v) for v in per_class.values()]))
    return macro


def embedding_diagnostics(emb):
    e = np.asarray(emb, dtype=np.float64)
    norms = np.linalg.norm(e, axis=1)
    return {"mean_coord_var": float(e.var(axis=0).mean()),
            "zero_fraction": float((norms == 0).mean())}
