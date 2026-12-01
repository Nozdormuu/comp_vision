import time

import numpy as np


def set_seed(seed):
    import random
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loader(arrays, labels, batch_size=32, shuffle=True, seed=17):
    import torch

    x = torch.as_tensor(np.asarray(arrays), dtype=torch.float32)
    y = torch.as_tensor(np.asarray(labels), dtype=torch.long)
    n = len(x)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n) if shuffle else np.arange(n)
    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        yield x[idx], y[idx]


def balanced_accuracy(y_true, y_pred, num_classes=4):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    recalls = []
    for c in range(num_classes):
        mask = y_true == c
        if mask.sum() == 0:
            continue
        recalls.append((y_pred[mask] == c).mean())
    return float(np.mean(recalls)) if recalls else float("nan")


def confusion(y_true, y_pred, num_classes=4):
    m = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[int(t), int(p)] += 1
    return m


def time_inference(model, sample_batch, warmup=5, repeats=20, device="cpu"):
    import torch

    model.eval()
    x = sample_batch[:1].to(device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            model(x)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(times))


def to_numpy_embeddings(model, arrays, batch_size=64, device="cpu", head=None):
    import torch

    model.eval()
    xs = torch.as_tensor(np.asarray(arrays), dtype=torch.float32)
    out = []
    with torch.no_grad():
        for start in range(0, len(xs), batch_size):
            batch = xs[start:start + batch_size].to(device)
            emb = model(batch) if head is None else head(model(batch))
            out.append(emb.cpu().numpy())
    return np.concatenate(out, axis=0)
