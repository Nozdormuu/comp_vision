import numpy as np


def softmax(x, axis=-1):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def attention(Q, K, V, causal=False, dropout_mask=None):
    Q = np.asarray(Q, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    dk = K.shape[-1]
    scores = Q @ K.T / np.sqrt(dk)
    if causal:
        T, S = scores.shape
        mask = np.triu(np.ones((T, S), dtype=bool), k=1)
        scores = np.where(mask, -np.inf, scores)
    weights = softmax(scores, axis=-1)
    if dropout_mask is not None:
        weights = weights * np.asarray(dropout_mask)
    out = weights @ V
    return out, weights


def patchify(image, patch=8):
    img = np.asarray(image, dtype=np.float64)
    if img.ndim == 2:
        img = img[..., None]
    H, W, C = img.shape
    if H % patch or W % patch:
        raise ValueError("H и W должны делиться на размер патча")
    gh, gw = H // patch, W // patch
    tokens = []
    for i in range(gh):
        for j in range(gw):
            block = img[i * patch:(i + 1) * patch, j * patch:(j + 1) * patch, :]
            tokens.append(block.reshape(-1))
    return np.stack(tokens)


def permutation_equivariance_check(rng, T=16, d=32, perm=None):
    Q = rng.normal(size=(T, d))
    K = rng.normal(size=(T, d))
    V = rng.normal(size=(T, d))
    if perm is None:
        perm = rng.permutation(T)
    perm = np.asarray(perm)
    out1, _ = attention(Q, K, V)
    out2, _ = attention(Q[perm], K[perm], V[perm])
    err = float(np.max(np.abs(out1[perm] - out2)))
    return err, out1, out2


def position_sensitivity(rng, T=16, d=32):
    Q = rng.normal(size=(T, d))
    K = rng.normal(size=(T, d))
    V = rng.normal(size=(T, d))
    pos = rng.normal(size=(T, d)) * 0.1
    perm = rng.permutation(T)
    base, _ = attention(Q + pos, K + pos, V + pos)
    shuffled, _ = attention(Q[perm] + pos, K[perm] + pos, V[perm] + pos)
    return float(np.max(np.abs(base - shuffled)))


def mean_pool_invariance(out1, out2):
    return float(np.max(np.abs(out1.mean(axis=0) - out2.mean(axis=0))))


def distill_kl(logits_teacher, logits_student, T=1.0):
    pt = softmax(np.asarray(logits_teacher, dtype=np.float64) / T)
    ps = softmax(np.asarray(logits_student, dtype=np.float64) / T)
    kl = np.sum(pt * (np.log(pt) - np.log(ps)))
    return float(T * T * kl)


def stft_spectrogram(signal, fs, window=256, hop=128):
    x = np.asarray(signal, dtype=np.float64)
    win = np.hanning(window)
    frames = []
    for start in range(0, len(x) - window + 1, hop):
        seg = x[start:start + window] * win
        frames.append(np.abs(np.fft.rfft(seg)))
    spec = np.array(frames).T
    freqs = np.fft.rfftfreq(window, d=1.0 / fs)
    return spec, freqs
