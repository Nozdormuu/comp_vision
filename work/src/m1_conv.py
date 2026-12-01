import numpy as np


def _check_kernel(kernel):
    k = np.asarray(kernel, dtype=np.float64)
    if k.ndim != 2 or k.shape[0] != k.shape[1] or k.shape[0] % 2 == 0:
        raise ValueError("нужно нечётное квадратное ядро")
    return k


def correlate2d(image, kernel, mode="valid", pad=0):
    x = np.asarray(image, dtype=np.float64)
    k = _check_kernel(kernel)
    if x.ndim != 2:
        raise ValueError("ожидается одно изображение (2D)")
    kh = k.shape[0]
    if mode == "same":
        pad = kh // 2
    elif mode != "valid":
        raise ValueError("mode должен быть 'valid' или 'same'")
    if pad:
        x = np.pad(x, pad, mode="constant", constant_values=0)

    oh = x.shape[0] - kh + 1
    ow = x.shape[1] - kh + 1
    if oh <= 0 or ow <= 0:
        raise ValueError("ядро больше изображения с учётом padding")

    windows = np.lib.stride_tricks.sliding_window_view(x, (kh, kh))
    out = np.einsum("ijkl,kl->ij", windows, k)
    assert out.shape == (oh, ow)
    return out


def shift_image(image, dx, dy):
    x = np.asarray(image, dtype=np.float64)
    out = np.zeros_like(x)
    h, w = x.shape
    ys, ye = max(0, dy), min(h, h + dy)
    xs, xe = max(0, dx), min(w, w + dx)
    out[ys:ye, xs:xe] = x[ys - dy:ye - dy, xs - dx:xe - dx]
    return out


def interior_slices(shape, margin):
    h, w = shape
    return (slice(margin, h - margin), slice(margin, w - margin))


def check_translation_equivariance(image, kernel):
    k = _check_kernel(kernel)
    r = k.shape[0] // 2
    dx, dy = 2, 1
    left = correlate2d(shift_image(image, dx, dy), k, mode="same")
    right = shift_image(correlate2d(image, k, mode="same"), dx, dy)

    margin = r + max(abs(dx), abs(dy)) + 1
    inner = interior_slices(left.shape, margin)
    inner_err = float(np.max(np.abs(left[inner] - right[inner])))

    diff = np.abs(left - right)
    border = diff.copy()
    border[inner] = 0.0
    border_err = float(border.max())
    return {"interior_max_abs_diff": inner_err,
            "border_max_abs_diff": border_err}


def impulse_response(kernel, size=9):
    k = _check_kernel(kernel)
    img = np.zeros((size, size), dtype=np.float64)
    c = size // 2
    img[c, c] = 1.0
    return correlate2d(img, k, mode="same")


def build_cnn(num_classes=4, in_channels=3):
    import torch.nn as nn

    def block(cin, cout):
        return [nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]

    layers = []
    layers += block(in_channels, 8)
    layers += block(8, 16)
    layers += block(16, 32)
    backbone = nn.Sequential(*layers,
                             nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                             nn.Linear(32, num_classes))
    return backbone


def build_encoder_and_head(num_classes=4, in_channels=3):
    import torch.nn as nn

    def block(cin, cout):
        return [nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]

    layers = []
    layers += block(in_channels, 8)
    layers += block(8, 16)
    layers += block(16, 32)
    encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
    head = nn.Linear(32, num_classes)
    return encoder, head


class CnnClassifier:

    def __init__(self, num_classes=4):
        import torch.nn as nn
        self.encoder, self.head = build_encoder_and_head(num_classes)
        self._module = nn.ModuleList([self.encoder, self.head])

    def parameters(self):
        return list(self.encoder.parameters()) + list(self.head.parameters())

    def train(self):
        self.encoder.train(); self.head.train()

    def eval(self):
        self.encoder.eval(); self.head.eval()

    def to(self, device):
        self.encoder.to(device); self.head.to(device)
        return self

    def __call__(self, x):
        return self.head(self.encoder(x))

    def features(self, x):
        return self.encoder(x)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_cnn(model, loader, epochs=10, lr=1e-3, seed=17, device="cpu",
              augment=None, log=None):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    model.to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(epochs):
        total, seen = 0.0, 0
        for images, labels in loader:
            images = images.to(device).float()
            labels = labels.to(device).long()
            if augment is not None:
                images = augment(images)
            opt.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(labels)
            seen += len(labels)
        avg = total / max(seen, 1)
        history.append(avg)
        if log:
            log(f"epoch {epoch + 1}: loss={avg:.4f}")
    return history


def evaluate_cnn(model, loader, device="cpu"):
    import torch

    model.to(device)
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device).float())
            pred = logits.argmax(dim=1).cpu()
            correct += int((pred == labels).sum())
            total += len(labels)
    return correct / max(total, 1)
