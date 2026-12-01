import argparse
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(ROOT / "starter"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image
from common import read_manifest

MANIFEST = ROOT / "work" / "manifests" / "manifest.csv"
FIGS = ROOT / "work" / "results" / "figures"
CKPT = ROOT / "work" / "checkpoints"


def _rows():
    return read_manifest(MANIFEST)


def _first_per_class(rows, split):
    chosen, seen = [], set()
    for r in rows:
        if r["split"] != split:
            continue
        c = int(r["class_id"])
        if c not in seen:
            seen.add(c)
            chosen.append(r)
        if len(seen) == 4:
            break
    return chosen


def m1_curves(data_root, epochs=40, seed=17):
    import torch
    from m0_dataset import PetDataset
    from m1_conv import CnnClassifier
    from train_utils import make_loader, set_seed, balanced_accuracy
    from m0_perturbations import shift as shift_fn, LEVELS, apply as apply_pert

    x0 = _load(data_root, "train")
    xv = _load(data_root, "validation")
    xtr, ytr = x0
    xva, yva = xv

    histories = {}
    for cond, aug in (("без аугментации", 0.0), ("со сдвигом", 0.05)):
        set_seed(seed)
        model = CnnClassifier()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        lf = torch.nn.CrossEntropyLoss()
        hist = []
        model.train()
        for ep in range(epochs):
            total = 0.0
            for xb, yb in make_loader(xtr, ytr, 32, True, seed):
                if aug > 0:
                    xb = torch.as_tensor(np.stack(
                        [shift_fn(im.numpy(), aug) for im in xb]).astype(np.float32))
                opt.zero_grad()
                loss = lf(model(xb), yb)
                loss.backward()
                opt.step()
                total += float(loss.item()) * len(yb)
            hist.append(total / len(ytr))
        histories[cond] = hist
        if aug == 0.0:
            last_model = model

    last_model.eval()
    clean = _acc(last_model, xva, yva)

    def acc_at(kind, level):
        xd = np.stack([apply_pert(im, r["image_id"], kind, level)
                       for im, r in zip(xva, _val_rows(data_root))]).astype(np.float32)
        return _acc(last_model, xd, yva)

    families = list(LEVELS)
    lvl1 = [clean] + [acc_at(k, 1) for k in families]
    lvl2 = [clean] + [acc_at(k, 2) for k in families]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    for cond, hist in histories.items():
        ax1.plot(range(1, epochs + 1), hist, label=cond)
    ax1.set_xlabel("эпоха"); ax1.set_ylabel("train loss")
    ax1.set_title("M1: кривые обучения (2 режима)"); ax1.legend()

    labels = ["clean"] + families
    x = np.arange(len(labels))
    ax2.plot(x, lvl1, "-o", label="уровень 1")
    ax2.plot(x, lvl2, "-s", label="уровень 2")
    ax2.set_xticks(x); ax2.set_xticklabels(labels, rotation=30, ha="right")
    ax2.set_ylabel("balanced accuracy"); ax2.set_title("M1: кривые устойчивости CNN")
    ax2.legend()
    plt.tight_layout()
    fig.savefig(FIGS / "m1_curves.png", dpi=130); plt.close(fig)
    return {"histories_last": {k: v[-1] for k, v in histories.items()},
            "robustness_clean": clean}


def _load(data_root, split):
    from m0_dataset import PetDataset
    ds = PetDataset(data_root, MANIFEST, split)
    xs = np.stack([ds[i]["image"] for i in range(len(ds))])
    ys = np.array([ds[i]["class_id"] for i in range(len(ds))])
    return xs, ys


def _val_rows(data_root):
    from m0_dataset import PetDataset
    return PetDataset(data_root, MANIFEST, "validation").rows


def _acc(model, x, y):
    import torch
    from train_utils import balanced_accuracy
    model.eval()
    xt = torch.as_tensor(x, dtype=torch.float32)
    with torch.no_grad():
        p = model(xt).argmax(1).numpy()
    return balanced_accuracy(y, p, 4)


def m2_sobel_canny(data_root):
    from m2_hog import to_gray, sobel_magnitude_angle, canny_reference
    import cv2

    rows = _first_per_class(_rows(), "train")
    fig, axes = plt.subplots(len(rows), 4, figsize=(14, 3.2 * len(rows)))
    for i, r in enumerate(rows):
        with Image.open(Path(data_root) / r["image_path"]) as im:
            gray = im.convert("L").resize((64, 64), Image.Resampling.BILINEAR)
            gray_u8 = np.asarray(gray, dtype=np.uint8)
        blurred = cv2.GaussianBlur(gray_u8, (5, 5), 1.0)
        mag, _ = sobel_magnitude_angle(blurred.astype(np.float64) / 255.0)
        canny1 = canny_reference(gray_u8, 50, 100)
        canny2 = canny_reference(gray_u8, 100, 200)
        axes[i, 0].imshow(gray_u8, cmap="gray"); axes[i, 0].set_title(f"{r['class_name']}")
        axes[i, 1].imshow(mag, cmap="magma"); axes[i, 1].set_title("Собель |g|")
        axes[i, 2].imshow(canny1, cmap="gray"); axes[i, 2].set_title("Canny 50/100")
        axes[i, 3].imshow(canny2, cmap="gray"); axes[i, 3].set_title("Canny 100/200")
        for a in axes[i]:
            a.axis("off")
    plt.tight_layout()
    fig.savefig(FIGS / "m2_sobel_canny.png", dpi=130); plt.close(fig)
    return {"n_classes": len(rows)}


def m3_matches(data_root, n_pairs=2):
    from m3_geometry import (resize_to_major, make_pair, extract_sift,
                             match_nearest, match_ratio_test, _points, estimate_homography)

    rows = _first_per_class(_rows(), "train")[:n_pairs]
    fig, axes = plt.subplots(len(rows), 3, figsize=(15, 4 * len(rows)))
    if len(rows) == 1:
        axes = axes[None, :]
    for i, r in enumerate(rows):
        with Image.open(Path(data_root) / r["image_path"]) as im:
            img = np.asarray(im.convert("RGB"))
        work, _ = resize_to_major(img, 256)
        transformed, _ = make_pair(work, 10, 0.9, 0.05)
        pa, da = extract_sift(work)
        pb, db = extract_sift(transformed)

        near = match_nearest(da, db)
        ratio = match_ratio_test(da, db, 0.75)
        ps, pd = _points(ratio, pa, pb)
        H, mask = estimate_homography(ps, pd)
        keep = ratio if mask is None else ratio[mask]

        axes[i, 0].imshow(work.astype(np.uint8)); axes[i, 0].set_title(f"{r['class_name']}: исходник")
        axes[i, 1].imshow(np.clip(transformed, 0, 255).astype(np.uint8))
        axes[i, 1].set_title("поворот+масштаб+сдвиг")
        ax = axes[i, 2]
        ax.imshow(np.hstack([work, transformed]))
        w = work.shape[1]
        for a, b in near[:60]:
            ax.plot([pa[a, 0], w + pb[b, 0]], [pa[a, 1], pb[b, 1]],
                    color="red", lw=0.4, alpha=0.4)
        for a, b in keep:
            ax.plot([pa[a, 0], w + pb[b, 0]], [pa[a, 1], pb[b, 1]],
                    color="lime", lw=0.8)
        ax.set_title(f"nearest(red,{len(near)}) vs ratio+ransac(green,{len(keep)})")
        for a in axes[i]:
            a.axis("off")
    plt.tight_layout()
    fig.savefig(FIGS / "m3_matches.png", dpi=90); plt.close(fig)
    return {"n_pairs": len(rows)}


def m5_panels(data_root, per_class=1):
    from m5_localization import (load_segmenter, predict_animal_mask, mask_to_box,
                                 iou, nms, equivariance_agreement)
    rows = _first_per_class(_rows(), "validation")[:per_class * 4]
    model, transform, cat, dog = load_segmenter()

    fig, axes = plt.subplots(len(rows), 4, figsize=(14, 3.2 * len(rows)))
    if len(rows) == 1:
        axes = axes[None, :]
    for i, r in enumerate(rows):
        with Image.open(Path(data_root) / r["image_path"]) as im:
            img = np.asarray(im.convert("RGB"))
        with Image.open(Path(data_root) / r["mask_path"]) as mm:
            raw = np.asarray(mm, dtype=np.uint8)
        gt = np.zeros(raw.shape, np.uint8); gt[raw == 1] = 1; gt[raw == 2] = 0
        fg, conf = predict_animal_mask(model, transform, img, cat, dog)
        err = (fg & (gt != 1)) | (~fg & (gt == 1))

        axes[i, 0].imshow(img); axes[i, 0].set_title(r["class_name"])
        axes[i, 1].imshow(gt, cmap="gray"); axes[i, 1].set_title("GT (1=животное)")
        axes[i, 2].imshow(fg, cmap="gray"); axes[i, 2].set_title(
            f"pred, IoU={_fg_iou(fg, gt):.2f}")
        axes[i, 3].imshow(err, cmap="Reds"); axes[i, 3].set_title("ошибки")
        for a in axes[i]:
            a.axis("off")
    plt.tight_layout()
    fig.savefig(FIGS / "m5_panels.png", dpi=90); plt.close(fig)

    base = (40, 40, 200, 200)
    cands, scores = [], []
    for k, (dx, dy, s) in enumerate([(0, 0, 1.0), (10, 8, 1.05), (25, 15, 0.9),
                                     (60, 55, 1.0), (-15, 20, 1.1)]):
        x1, y1, x2, y2 = base
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = (x2 - x1) * s, (y2 - y1) * s
        cands.append((cx + dx - w / 2, cy + dy - h / 2, cx + dx + w / 2, cy + dy + h / 2))
        scores.append(0.95 - 0.05 * k)
    keep = nms(cands, scores, 0.5)
    nms_report = {"n_candidates": len(cands), "n_kept": int(len(keep)),
                  "kept_indices": [int(k) for k in keep]}

    r = rows[0]
    with Image.open(Path(data_root) / r["image_path"]) as im:
        img = np.asarray(im.convert("RGB"))
    with Image.open(Path(data_root) / r["mask_path"]) as mm:
        raw = np.asarray(mm, dtype=np.uint8)
    gt = np.zeros(raw.shape, np.uint8); gt[raw == 1] = 1; gt[raw == 2] = 0
    dx, dy = 16, 0
    img_s = _shift_hw(img, dx, dy, fill=128)
    gt_s = _shift_hw(gt, dx, dy, fill=0)
    fg_x, _ = predict_animal_mask(model, transform, img, cat, dog)
    fg_tx, _ = predict_animal_mask(model, transform, img_s, cat, dog)
    T_fg_x = _shift_hw(fg_x.astype(np.uint8), dx, dy, fill=0).astype(bool)
    valid = _shift_hw(np.ones_like(gt), dx, dy, fill=0).astype(bool)
    agree = equivariance_agreement(fg_tx, T_fg_x, valid)
    gt_iou_shift = _fg_iou(fg_tx, gt_s)

    fig, ax = plt.subplots(1, 4, figsize=(14, 3.5))
    ax[0].imshow(img); ax[0].set_title("x")
    ax[1].imshow(img_s); ax[1].set_title("T(x)")
    ax[2].imshow(fg_tx, cmap="gray"); ax[2].set_title("pred(T(x))")
    ax[3].imshow(T_fg_x, cmap="gray"); ax[3].set_title(
        f"T(pred(x)), согласие={agree:.2f}")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    fig.savefig(FIGS / "m5_equivariance.png", dpi=90); plt.close(fig)

    return {"nms": nms_report, "equivariance_agreement": agree,
            "shifted_iou_vs_gt": gt_iou_shift}


def _fg_iou(pred, gt):
    from m5_localization import foreground_iou
    return foreground_iou(np.asarray(pred, np.uint8), np.asarray(gt, np.uint8))


def _shift_hw(arr, dx, dy, fill):
    out = np.full_like(arr, fill)
    h, w = arr.shape[:2]
    ys, ye = max(0, dy), min(h, h + dy)
    xs, xe = max(0, dx), min(w, w + dx)
    out[ys:ye, xs:xe] = arr[ys - dy:ye - dy, xs - dx:xe - dx]
    return out


def m7_vae_pca(data_root, epochs=300, seed=17):
    import torch
    from m0_dataset import PetDataset
    from m7_generative import build_vae, vae_torch_loss, pca_reconstruct
    from train_utils import set_seed

    def thumbs(split):
        ds = PetDataset(data_root, MANIFEST, split, size=16)
        x = np.stack([ds[i]["image"].mean(axis=0) for i in range(len(ds))])
        return x.reshape(len(x), -1).astype(np.float32)

    xtr = thumbs("train")
    xva = thumbs("validation")

    results = {}
    recon_va = {}
    prior_samples = None
    for beta in (0.0, 1.0):
        set_seed(seed)
        vae = build_vae()
        opt = torch.optim.Adam(vae.parameters(), lr=2e-3)
        xt = torch.as_tensor(xtr)
        vae.train()
        for ep in range(epochs):
            for start in range(0, len(xt), 32):
                xb = xt[start:start + 32]
                xh, mu, lv = vae(xb)
                loss = vae_torch_loss(xb, xh, mu, lv, beta=beta)
                opt.zero_grad(); loss.backward(); opt.step()
        vae.eval()
        with torch.no_grad():
            xv = torch.as_tensor(xva)
            xh, mu, lv = vae(xv)
            nll = float((0.5 * ((xv - xh) ** 2).sum(dim=1)).mean())
            prior = vae.decode(torch.randn(8, 8)).numpy()
        recon_va[beta] = xh.numpy()
        results[f"vae_beta={beta}"] = {"recon_nll": nll, "epochs": epochs}
        if beta == 1.0:
            prior_samples = prior

    pca_recon, pca_nll = pca_reconstruct(xtr, xva, n_components=8)

    fig, axes = plt.subplots(3, 8, figsize=(12, 5))
    n = 8
    for j in range(n):
        axes[0, j].imshow(xva[j].reshape(16, 16), cmap="gray"); axes[0, j].axis("off")
        axes[1, j].imshow(recon_va[1.0][j].reshape(16, 16), cmap="gray"); axes[1, j].axis("off")
        axes[2, j].imshow(pca_recon[j].reshape(16, 16), cmap="gray"); axes[2, j].axis("off")
    axes[0, 0].set_ylabel("GT", fontsize=9)
    axes[1, 0].set_ylabel("VAE", fontsize=9)
    axes[2, 0].set_ylabel("PCA", fontsize=9)
    plt.suptitle("M7: реконструкция validation (VAE β=1 vs PCA-8)")
    plt.tight_layout()
    fig.savefig(FIGS / "m7_reconstruction.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 8, figsize=(12, 1.8))
    for j in range(8):
        ax[j].imshow(prior_samples[j].reshape(16, 16), cmap="gray"); ax[j].axis("off")
    plt.suptitle("M7: случайные сэмплы VAE из prior")
    plt.tight_layout()
    fig.savefig(FIGS / "m7_prior_samples.png", dpi=130); plt.close(fig)

    results["pca"] = {"recon_nll": pca_nll, "n_components": 8}
    return results


def result_figures():
    import json
    R = ROOT / "work" / "results"

    def _json(rel):
        return json.loads((R / rel).read_text(encoding="utf-8"))

    base = _json("baseline/summary.json")
    m1 = _json("M1/cnn_report.json")
    m2 = _json("M2/hog_report.json")
    m4 = _json("M4/contrastive_report.json")
    clip_path = R / "M4" / "clip_report.json"
    clip_val = _json("M4/clip_report.json")["val_balanced_accuracy"] if clip_path.exists() else float("nan")

    methods = ["constant", "pixels16", "pixels64", "HOG-lite", "CNN-sup", "contrastive", "CLIP"]
    vals = [base["constant_balanced_accuracy"], base["balanced_accuracy"],
            m2["pixels"]["val_balanced_accuracy"], m2["hog_lite"]["val_balanced_accuracy"],
            m1["no_augmentation"]["val_balanced_accuracy"],
            m4["probe_balanced_accuracy_median"], clip_val]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(methods, vals, color=["#999"] + ["#4C72B0"] * 5 + ["#DD8452"])
    ax.set_ylabel("balanced accuracy (validation)")
    ax.set_title("Атлас представлений, compact, 4 породы"); ax.set_ylim(0, 1.05)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
    plt.xticks(rotation=20, ha="right"); plt.tight_layout()
    fig.savefig(FIGS / "atlas_representations.png", dpi=130); plt.close(fig)

    m = json.loads((R / "matrix" / "robustness_matrix.json").read_text(encoding="utf-8"))
    clean = m[0]["balanced_accuracy"]
    labels = [f'{r["transform"]}\nL{r["level"]}' for r in m[1:]]
    deltas = [r["balanced_accuracy"] for r in m[1:]]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(labels, deltas, color="#55A868")
    ax.axhline(clean, color="k", ls="--", lw=1, label=f"clean={clean:.2f}")
    ax.set_ylabel("balanced accuracy"); ax.set_ylim(0, 0.6)
    ax.set_title("CNN на пяти воздействиях (validation)"); ax.legend()
    plt.xticks(fontsize=8); plt.tight_layout()
    fig.savefig(FIGS / "robustness_matrix.png", dpi=130); plt.close(fig)

    atlas_path = R / "matrix" / "atlas_robustness.json"
    if atlas_path.exists():
        at = json.loads(atlas_path.read_text(encoding="utf-8"))
        reps = [k for k in at if k != "clip-zero-shot"]
        cols = ["clean", "shift_L1", "shift_L2", "rotate_L1", "rotate_L2",
                "brightness_L1", "brightness_L2", "blur_L1", "blur_L2",
                "noise_L1", "noise_L2"]
        grid = np.array([[at[r][c] for c in cols] for r in reps])
        fig, ax = plt.subplots(figsize=(10, 3.6))
        im = ax.imshow(grid, cmap="viridis", vmin=0.2, vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(reps)))
        ax.set_yticklabels(reps, fontsize=9)
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center",
                        color="w", fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.025, label="balanced accuracy")
        ax.set_title("Атлас 5×5: представления × воздействия (validation)")
        plt.tight_layout()
        fig.savefig(FIGS / "atlas_matrix.png", dpi=130); plt.close(fig)

    m9 = json.loads((R / "M9" / "final_report.json").read_text(encoding="utf-8"))
    eff = [e * 100 for e in m9.get("per_seed_effects_distorted")
           or m9.get("per_seed_effects", [])]
    ci = (m9.get("paired_interval_distorted") or m9.get("paired_interval"))["ci95"]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar([str(s) for s in m9["seeds"]], eff, color=["#4C72B0"] * len(eff))
    ax.axhline(0, color="k", lw=1)
    ax.set_ylabel("эффект B-A, п.п.")
    ax.set_title("M9: сдвиг-аугментация, эффект по seed")
    lo, hi = ci[0] * 100, ci[1] * 100
    ax.axhspan(lo, hi, color="orange", alpha=0.2, label=f"95% CI [{lo:.1f},{hi:.1f}]")
    ax.legend(); plt.tight_layout()
    fig.savefig(FIGS / "m9_effects.png", dpi=130); plt.close(fig)

    from m6_attention import stft_spectrogram
    fs = 8000; tt = np.arange(fs) / fs
    sig = 0.5 * np.sin(2 * np.pi * 440 * tt) + 0.3 * np.sin(2 * np.pi * 880 * tt)
    spec, _ = stft_spectrogram(sig, fs, 256, 128)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.imshow(spec[:80], aspect="auto", origin="lower",
              extent=[0, len(sig) / fs, 0, 80 * fs / 256], cmap="magma")
    ax.set_xlabel("время, с"); ax.set_ylabel("частота, Гц")
    ax.set_title("STFT тонов 440+880 Гц"); plt.tight_layout()
    fig.savefig(FIGS / "m6_stft.png", dpi=130); plt.close(fig)

    return {"result_figures": ["atlas_representations.png", "robustness_matrix.png",
                               "atlas_matrix.png",
                               "m9_effects.png", "m6_stft.png"]}


def paper_figures():
    from m4_contrastive import nt_xent_loss
    from m8_diffusion import linear_betas, alpha_bars

    rng = np.random.default_rng(0)
    N, d = 4, 8
    z = rng.normal(size=(2 * N, d)); z /= np.linalg.norm(z, axis=1, keepdims=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, tau in enumerate([0.1, 0.5]):
        sim = (z @ z.T) / tau
        im = ax[k].imshow(sim, cmap="coolwarm")
        for i in range(2 * N):
            j = (i + N) % (2 * N)
            ax[k].add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                          edgecolor="lime", lw=2))
        ax[k].set_title(f"NT-Xent s/T, T={tau}")
        ax[k].set_xlabel("j"); ax[k].set_ylabel("i")
        plt.colorbar(im, ax=ax[k], fraction=0.046)
    plt.suptitle("Свой рисунок к SimCLR: матрица сходства 2N и температура")
    plt.tight_layout(); fig.savefig(FIGS / "paper1_ntxent.png", dpi=120); plt.close(fig)

    betas = linear_betas(100); ab = alpha_bars(betas)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(range(1, 101), ab); ax[0].set_xlabel("t"); ax[0].set_ylabel("alpha_bar_t")
    ax[0].set_title("sqrt(alpha_bar_t) падает к t=T")
    ax[0].axhline(ab[-1], ls="--", color="r", lw=1)
    x0 = np.array([1.0, -0.5]); rng = np.random.default_rng(1)
    for t in [1, 25, 50, 75, 100]:
        a = ab[t - 1]; eps = rng.normal(size=(400, 2))
        xt = np.sqrt(a) * x0 + np.sqrt(1 - a) * eps
        ax[1].scatter(xt[:, 0], xt[:, 1], s=6, alpha=0.4, label=f"t={t}" if t in (1, 100) else None)
    ax[1].scatter(*x0, marker="x", s=80, c="k", label="x0"); ax[1].legend()
    ax[1].set_title("Облако x_t при разных t"); ax[1].set_xlabel("x_t[0]"); ax[1].set_ylabel("x_t[1]")
    plt.suptitle("Свой рисунок к DDPM: расписание и размывание сигнала")
    plt.tight_layout(); fig.savefig(FIGS / "paper2_ddpm.png", dpi=120); plt.close(fig)
    return {"paper_figures": ["paper1_ntxent.png", "paper2_ddpm.png"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--only", default="all",
                   choices=("all", "m1", "m2", "m3", "m5", "m7", "papers", "results"))
    args = p.parse_args()
    FIGS.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    out = {}
    if args.only in ("all", "results"):
        out["results"] = result_figures()
    if args.only in ("all", "papers"):
        out["papers"] = paper_figures()
    if args.only in ("all", "m1"):
        out["m1"] = m1_curves(args.data_root)
    if args.only in ("all", "m2"):
        out["m2"] = m2_sobel_canny(args.data_root)
    if args.only in ("all", "m3"):
        out["m3"] = m3_matches(args.data_root)
    if args.only in ("all", "m5"):
        out["m5"] = m5_panels(args.data_root)
    if args.only in ("all", "m7"):
        out["m7"] = m7_vae_pca(args.data_root)
    import json
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
