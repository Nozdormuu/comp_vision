import argparse
import csv
import json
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
RESULTS = ROOT / "work" / "results"
FIGS = RESULTS / "figures"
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


def m0_grid(data_root):
    from m0_dataset import load_mask

    rows = sorted((row for row in _rows() if row["split"] == "train"),
                  key=lambda row: row["image_id"])[:12]
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for row, axis in zip(rows, axes.flat):
        with Image.open(Path(data_root) / row["image_path"]) as image:
            image = image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
        mask = load_mask(Path(data_root) / row["mask_path"], 128)
        array = np.asarray(image).copy()
        array[mask == 0] = (0.55 * array[mask == 0] + 0.45 * np.array([30, 80, 170])).astype(np.uint8)
        axis.imshow(array)
        axis.set_title(f"{row['class_name']}\n{row['image_id']}", fontsize=8)
        axis.axis("off")
    fig.suptitle("M0: 12 train-примеров; затемнён mask=0, ignore=255 не используется как фон")
    plt.tight_layout()
    fig.savefig(FIGS / "m0_dataset_grid.png", dpi=130)
    plt.close(fig)
    return {"n_images": len(rows), "figure": "m0_dataset_grid.png"}


def m1_curves(data_root=None, epochs=None, seed=17):
    report = json.loads((RESULTS / "M1" / "cnn_report.json").read_text(encoding="utf-8"))
    epochs = int(report["config"]["epochs"])
    histories = report["histories"]
    labels = {"no_augmentation": "без аугментации", "shift_augmentation": "со сдвигом"}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for name, history in histories.items():
        x = np.arange(1, len(history["train"]) + 1)
        axes[0].plot(x, history["train"], label=f"{labels[name]}: train")
        axes[0].plot(x, history["validation"], "--", label=f"{labels[name]}: validation BA")
    axes[0].set_xlabel("эпоха")
    axes[0].set_title(f"M1: фактические кривые, {epochs} эпох")
    axes[0].legend(fontsize=8)
    families = ["shift", "rotate", "brightness", "blur", "noise"]
    x = np.arange(len(families) + 1)
    for axis, name in zip(axes[1:], ("no_augmentation", "shift_augmentation")):
        entries = report["robustness"][name]
        for level, marker in ((1, "-o"), (2, "-s")):
            values = [entries[0]["balanced_accuracy"]] + [
                next(item["balanced_accuracy"] for item in entries
                     if item["transform"] == family and item["level"] == level)
                for family in families]
            axis.plot(x, values, marker, label=f"уровень {level}")
        axis.set_xticks(x)
        axis.set_xticklabels(["clean"] + families, rotation=30, ha="right")
        axis.set_ylim(0, 1.02)
        axis.set_title(labels[name])
        axis.set_ylabel("balanced accuracy")
        axis.legend()
    plt.tight_layout()
    fig.savefig(FIGS / "m1_curves.png", dpi=130)
    plt.close(fig)
    return {"histories_last": {name: history["train"][-1] for name, history in histories.items()},
            "robustness_clean": {name: values[0]["balanced_accuracy"]
                                 for name, values in report["robustness"].items()}}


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


def _m3_frozen_ratio(default=0.75):
    path = RESULTS / "M3" / "geometry_report.json"
    if path.exists():
        val = json.loads(path.read_text(encoding="utf-8")).get("frozen_ratio")
        if val is not None:
            return float(val), str(path)
    return float(default), f"default {default:g} (geometry_report.json не найден или без frozen_ratio)"


def m3_matches(data_root, n_pairs=2):
    from m3_geometry import (resize_to_major, make_pair, extract_sift,
                             match_nearest, match_ratio_test, _points, estimate_homography)

    ratio, ratio_source = _m3_frozen_ratio()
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
        ratio_matches = match_ratio_test(da, db, ratio)
        ps, pd = _points(ratio_matches, pa, pb)
        H, mask = estimate_homography(ps, pd)
        keep = ratio_matches if mask is None else ratio_matches[mask]

        axes[i, 0].imshow(work.astype(np.uint8)); axes[i, 0].set_title(f"{r['class_name']}: исходник")
        axes[i, 1].imshow(np.clip(transformed, 0, 255).astype(np.uint8))
        axes[i, 1].set_title("поворот+масштаб+сдвиг")
        ax = axes[i, 2]
        ax.imshow(np.hstack([work.astype(np.uint8),
                             np.clip(transformed, 0, 255).astype(np.uint8)]))
        w = work.shape[1]
        for a, b in near[:60]:
            ax.plot([pa[a, 0], w + pb[b, 0]], [pa[a, 1], pb[b, 1]],
                    color="red", lw=0.4, alpha=0.4)
        for a, b in keep:
            ax.plot([pa[a, 0], w + pb[b, 0]], [pa[a, 1], pb[b, 1]],
                    color="lime", lw=0.8)
        ax.set_title(f"nearest(red,{len(near)}) vs ratio+ransac(green,{len(keep)}), ratio={ratio:g}")
        for a in axes[i]:
            a.axis("off")
    plt.tight_layout()
    fig.savefig(FIGS / "m3_matches.png", dpi=90); plt.close(fig)
    return {"n_pairs": len(rows), "frozen_ratio": ratio,
            "frozen_ratio_source": ratio_source}


def _trimap_to_binary(raw):
    # исходная trimap: 1=животное, 2=фон, 3=граница/ignore
    gt = np.full(raw.shape, 255, dtype=np.uint8)
    gt[raw == 1] = 1
    gt[raw == 2] = 0
    return gt


def m5_panels(data_root, per_class=1):
    from m5_localization import (load_segmenter, predict_animal_mask, mask_to_box,
                                 iou, nms, equivariance_agreement)
    rows = _first_per_class(_rows(), "validation")[:per_class * 4]
    model, transform, cat, dog = load_segmenter()

    fig, axes = plt.subplots(len(rows), 4, figsize=(14, 3.2 * len(rows)))
    if len(rows) == 1:
        axes = axes[None, :]
    panel_ious = []
    for i, r in enumerate(rows):
        with Image.open(Path(data_root) / r["image_path"]) as im:
            img = np.asarray(im.convert("RGB"))
        with Image.open(Path(data_root) / r["mask_path"]) as mm:
            raw = np.asarray(mm, dtype=np.uint8)
        gt = _trimap_to_binary(raw)
        valid = gt != 255
        fg, conf = predict_animal_mask(model, transform, img, cat, dog)
        err = ((fg & (gt != 1)) | (~fg & (gt == 1))) & valid
        iou_v = _fg_iou(fg, gt)
        panel_ious.append(iou_v)

        axes[i, 0].imshow(img); axes[i, 0].set_title(r["class_name"])
        axes[i, 1].imshow(gt, cmap="gray", vmin=0, vmax=255)
        axes[i, 1].set_title("GT trimap: 1=животное, 2=фон, 3=ignore")
        axes[i, 2].imshow(fg, cmap="gray"); axes[i, 2].set_title(
            f"pred, IoU={iou_v:.2f} (ignore-aware)")
        axes[i, 3].imshow(err, cmap="Reds"); axes[i, 3].set_title("ошибки (ignore исключён)")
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

    r = rows[0]
    with Image.open(Path(data_root) / r["image_path"]) as im:
        img = np.asarray(im.convert("RGB"))
    with Image.open(Path(data_root) / r["mask_path"]) as mm:
        raw = np.asarray(mm, dtype=np.uint8)
    gt = _trimap_to_binary(raw)
    dx, dy = 16, 0
    img_s = _shift_hw(img, dx, dy, fill=128)
    gt_s = _shift_hw(gt, dx, dy, fill=255)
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

    report = {
        "trimap_mapping": {"1": 1, "2": 0, "3": 255},
        "n_panels": len(rows),
        "panel_ious": [round(float(v), 6) for v in panel_ious],
        "mean_panel_iou": round(float(np.mean(panel_ious)), 6),
        "nms_n_candidates": len(cands),
        "nms_n_kept": int(len(keep)),
        "nms_kept": [int(k) for k in keep],
        "equivariance_agreement": float(agree),
        "shifted_iou_vs_gt": float(gt_iou_shift),
    }
    out_path = RESULTS / "M5" / "m5_figures_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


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


def m7_vae_pca(data_root, epochs=15, lr=0.001, seed=17):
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

    models, recon_va, recon_nll = {}, {}, {}
    prior_samples = None
    for beta in (0.0, 1.0):
        set_seed(seed)
        vae = build_vae()
        opt = torch.optim.Adam(vae.parameters(), lr=lr)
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
        models[beta] = vae
        recon_va[beta] = xh.numpy()
        recon_nll[beta] = nll
        if beta == 1.0:
            prior_samples = prior

    pca_recon, pca_nll = pca_reconstruct(xtr, xva, n_components=8)

    rows = [("GT", xva), ("VAE β=0", recon_va[0.0]),
            ("VAE β=1", recon_va[1.0]), ("PCA-8", pca_recon)]
    fig, axes = plt.subplots(4, 8, figsize=(12, 6.4))
    n = 8
    for i, (name, arr) in enumerate(rows):
        for j in range(n):
            axes[i, j].imshow(arr[j].reshape(16, 16), cmap="gray")
            axes[i, j].axis("off")
        axes[i, 0].set_ylabel(name, fontsize=9)
    plt.suptitle(f"M7: реконструкция validation (VAE {epochs} эпох, lr={lr:g}; PCA-8)")
    plt.tight_layout()
    fig.savefig(FIGS / "m7_reconstruction.png", dpi=130); plt.close(fig)

    vae1 = models[1.0]
    with torch.no_grad():
        _, mu_a, _ = vae1(torch.as_tensor(xva[0:1]))
        _, mu_b, _ = vae1(torch.as_tensor(xva[1:2]))
        alphas = np.linspace(0.0, 1.0, 8)
        zs = torch.cat([(1.0 - a) * mu_a + a * mu_b for a in alphas])
        interp = vae1.decode(zs).numpy()
    fig, ax = plt.subplots(1, 8, figsize=(12, 1.9))
    for j, a in enumerate(alphas):
        ax[j].imshow(interp[j].reshape(16, 16), cmap="gray")
        ax[j].set_title(f"α={a:.2f}", fontsize=8); ax[j].axis("off")
    plt.suptitle("M7: интерполяция в латенте VAE (β=1): z=(1−α)·z_A+α·z_B, validation A→B")
    plt.tight_layout()
    fig.savefig(FIGS / "m7_interpolations.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 8, figsize=(12, 1.8))
    for j in range(8):
        ax[j].imshow(prior_samples[j].reshape(16, 16), cmap="gray"); ax[j].axis("off")
    plt.suptitle("M7: случайные сэмплы VAE (β=1) из prior")
    plt.tight_layout()
    fig.savefig(FIGS / "m7_prior_samples.png", dpi=130); plt.close(fig)

    report = {
        "config": {"epochs": epochs, "lr": lr, "batch": 32, "optimizer": "Adam",
                   "latent": 8, "hidden": 64, "image": "16x16 grayscale",
                   "seed": seed,
                   "loss": "0.5*sum((x-x_hat)^2) + beta*KL, mean over batch"},
        "vae_beta0_recon_nll": recon_nll[0.0],
        "vae_beta1_recon_nll": recon_nll[1.0],
        "pca8_recon_nll": pca_nll,
        "figures": ["m7_reconstruction.png", "m7_interpolations.png",
                    "m7_prior_samples.png"],
    }
    out_path = RESULTS / "M7M8" / "vae_pca_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _read_gen2d_samples(path):
    """Читает gen2d_samples.csv; контракт: kind,sample,step,x,y.

    kind real/gan/ddpm — облака точек (step=-1 или 0);
    kind trajectory — обратный процесс DDPM, step=0..100 на каждый sample.
    """
    expected_kinds = {"real", "gan", "ddpm", "trajectory"}
    data = {}
    with open(path, newline="", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        required = ["kind", "sample", "step", "x", "y"]
        if rdr.fieldnames is None or any(c not in rdr.fieldnames for c in required):
            raise ValueError(f"{path}: ожидаются колонки {required}, найдены {rdr.fieldnames}")
        for row in rdr:
            kind = row["kind"].strip()
            if kind not in expected_kinds:
                raise ValueError(f"{path}: неизвестный kind={kind!r}, ожидаются {sorted(expected_kinds)}")
            data.setdefault(kind, []).append(
                (int(row["sample"]), int(float(row["step"])),
                 float(row["x"]), float(row["y"])))
    return data


def m7m8_gen2d_figures(csv_path=None):
    csv_path = Path(csv_path) if csv_path else RESULTS / "M7M8" / "gen2d_samples.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"нет {csv_path}; сначала запустите стадию gen2d "
            "(контракт CSV: колонки kind,sample,step,x,y; "
            "kind real/gan/ddpm с step=-1/0, kind trajectory с step=0..100)")
    data = _read_gen2d_samples(csv_path)

    kinds = ["real", "gan", "ddpm"]
    missing = [k for k in kinds if k not in data]
    if missing:
        raise ValueError(f"{csv_path}: нет строк kind={missing}")

    clouds = {}
    lo = np.array([np.inf, np.inf]); hi = -np.array([np.inf, np.inf])
    for k in kinds:
        xy = np.array([(x, y) for _, _, x, y in data[k]], dtype=np.float64)
        clouds[k] = xy
        lo = np.minimum(lo, xy.min(axis=0)); hi = np.maximum(hi, xy.max(axis=0))
    span = np.maximum(hi - lo, 1e-6)
    lo -= 0.05 * span; hi += 0.05 * span

    colors = {"real": "#444444", "gan": "#4C72B0", "ddpm": "#DD8452"}
    labels = {"real": "real (eight_gaussians)", "gan": "GAN", "ddpm": "DDPM (reverse, T=100)"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    for k, a in zip(kinds, ax):
        xy = clouds[k]
        if len(xy) > 1500:
            xy = xy[np.linspace(0, len(xy) - 1, 1500).astype(int)]
        a.scatter(xy[:, 0], xy[:, 1], s=6, alpha=0.45, c=colors[k])
        a.set_xlim(lo[0], hi[0]); a.set_ylim(lo[1], hi[1])
        a.set_aspect("equal"); a.set_title(f"{labels[k]} (n={len(data[k])})")
        a.set_xlabel("x"); a.set_ylabel("y")
    plt.suptitle("M7/M8: 2D-стенд, реальные точки и сэмплы GAN/DDPM")
    plt.tight_layout()
    fig.savefig(FIGS / "m7m8_gen2d_scatter.png", dpi=130); plt.close(fig)

    summary = {"csv": str(csv_path),
               "counts": {k: int(len(data[k])) for k in data},
               "figures": ["m7m8_gen2d_scatter.png"]}

    traj = data.get("trajectory", [])
    if traj:
        by_sample = {}
        for s, st, x, y in traj:
            by_sample.setdefault(s, []).append((st, x, y))
        ids = sorted(by_sample)[:6]
        fig, ax = plt.subplots(figsize=(6.6, 6.2))
        last_scatter = None
        for s in ids:
            pts = sorted(by_sample[s], key=lambda t: -t[0])  # от t=100 (шум) к t=0 (итог)
            steps = np.array([p[0] for p in pts])
            xy = np.array([[p[1], p[2]] for p in pts])
            ax.plot(xy[:, 0], xy[:, 1], color="gray", lw=0.6, alpha=0.5, zorder=1)
            last_scatter = ax.scatter(xy[:, 0], xy[:, 1], c=steps, cmap="viridis_r",
                                      s=16, zorder=2)
            ax.plot(xy[0, 0], xy[0, 1], "x", color="purple", ms=7, mew=1.5, zorder=3)
            ax.plot(xy[-1, 0], xy[-1, 1], "*", color="black", ms=13, mec="white", zorder=3)
        cb = fig.colorbar(last_scatter, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("шаг t (100=чистый шум → 0=итоговая точка)")
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal")
        ax.set_title(f"M8: DDPM trajectories обратного процесса (показано {len(ids)} из {len(by_sample)})")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        plt.tight_layout()
        fig.savefig(FIGS / "m8_ddpm_trajectories.png", dpi=130); plt.close(fig)
        summary["figures"].append("m8_ddpm_trajectories.png")
        summary["n_trajectory_samples"] = len(by_sample)
    return summary


def m8_spectra(data_root, n_images=8, blur_sigma=1.0, noise_sigma=0.08,
               repeats=20, seed=17):
    import cv2
    from m0_dataset import PetDataset
    from m8_diffusion import radial_power_spectrum, add_white_noise

    ds = PetDataset(data_root, MANIFEST, "train", size=64)
    imgs = [ds[i]["image"].mean(axis=0).astype(np.float64) for i in range(min(n_images, len(ds)))]

    rng = np.random.default_rng(seed)
    orig_s, blur_s, noise_s = [], [], []
    for img in imgs:
        orig_s.append(radial_power_spectrum(img))
        blur_s.append(radial_power_spectrum(cv2.GaussianBlur(img, (0, 0), blur_sigma)))
        for _ in range(repeats):
            noise_s.append(radial_power_spectrum(add_white_noise(img, noise_sigma, rng)))
    mean_orig = np.mean(orig_s, axis=0)
    mean_blur = np.mean(blur_s, axis=0)
    mean_noise = np.mean(noise_s, axis=0)

    n = imgs[0].shape[0]
    ys, xs = np.mgrid[0:n, 0:n]
    k1, k2, amp2 = 4, 11, 0.6
    clean = np.sin(2 * np.pi * k1 * xs / n) + amp2 * np.sin(2 * np.pi * k2 * ys / n)
    clean_s = radial_power_spectrum(clean)
    noisy_s = np.mean([radial_power_spectrum(add_white_noise(clean, noise_sigma, rng))
                       for _ in range(repeats)], axis=0)

    peak_bins = [k1, k2]
    exclude = {b + d for b in peak_bins for d in (-1, 0, 1)}
    floor_bins = [b for b in range(len(clean_s)) if b not in exclude]
    floor_clean = float(np.median(clean_s[floor_bins]))
    floor_noisy = float(np.median(noisy_s[floor_bins]))
    peaks_clean = [float(clean_s[b]) for b in peak_bins]
    peaks_noisy = [float(noisy_s[b]) for b in peak_bins]

    hf_from = len(mean_orig) // 2
    hf = lambda s: float(s[hf_from:].sum() / s.sum())
    pet_hf = {"original": hf(mean_orig), "blur": hf(mean_blur), "noise": hf(mean_noise)}

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    bins_o = np.arange(len(mean_orig))
    ax[0].semilogy(bins_o, np.maximum(mean_orig, 1e-12), label="original")
    ax[0].semilogy(bins_o, np.maximum(mean_blur, 1e-12), label=f"Gaussian blur σ={blur_sigma:g} пикс")
    ax[0].semilogy(bins_o, np.maximum(mean_noise, 1e-12),
                   label=f"Gaussian noise σ={noise_sigma:g} (20 повторов)")
    ax[0].set_xlabel("радиальная частота (бин)")
    ax[0].set_ylabel("средняя мощность (log)")
    ax[0].set_title(f"Pet train, grayscale {n}×{n}, {len(imgs)} изображений")
    ax[0].legend()
    bins_s = np.arange(len(clean_s))
    ax[1].semilogy(bins_s, np.maximum(clean_s, 1e-12), label="сумма двух синусоид (без шума)")
    ax[1].semilogy(bins_s, np.maximum(noisy_s, 1e-12),
                   label=f"+ Gaussian noise σ={noise_sigma:g}, среднее по {repeats} повторам")
    for b in peak_bins:
        ax[1].axvline(b, color="k", ls=":", lw=1)
    ax[1].set_xlabel("радиальная частота (бин)")
    ax[1].set_ylabel("мощность (log)")
    ax[1].set_title("Белый шум поднимает floor, не режет высокие частоты")
    ax[1].legend()
    plt.tight_layout()
    fig.savefig(FIGS / "m8_spectra.png", dpi=130); plt.close(fig)

    report = {
        "config": {"images": len(imgs), "split": "train", "gray": f"{n}x{n}",
                   "blur_sigma": blur_sigma, "noise_sigma": noise_sigma,
                   "noise_repeats": repeats,
                   "fft_norm": "radial_power_spectrum: |fftshift(fft2)|^2 / image.size, радиальное среднее",
                   "clipping": "float без clipping до спектров; [0,1] только для отображения",
                   "seed": seed},
        "figures": ["m8_spectra.png"],
        "radial_bins": int(len(mean_orig)),
        "pet_hf_energy_fraction": {"hf_radius_from": hf_from, **pet_hf},
        "mean_radial_spectra": {
            "original": [round(float(v), 8) for v in mean_orig],
            "blur": [round(float(v), 8) for v in mean_blur],
            "noise": [round(float(v), 8) for v in mean_noise],
        },
        "sinusoids": {"grid": f"{n}x{n}", "cycles": peak_bins, "amplitudes": [1.0, amp2],
                      "clean_peak_power": [round(v, 6) for v in peaks_clean],
                      "noisy_peak_power_mean": [round(v, 6) for v in peaks_noisy],
                      "clean_floor_median": round(floor_clean, 10),
                      "noisy_floor_median": round(floor_noisy, 10),
                      "noisy_peak_to_floor": [round(p / floor_noisy, 3) for p in peaks_noisy]},
    }
    out_path = RESULTS / "M7M8" / "m8_spectra_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def clip_heatmap():
    path = RESULTS / "M4" / "clip_text_similarities.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    query_ids = list(dict.fromkeys(row["query_id"] for row in rows))
    grid = np.empty((len(query_ids), 4))
    for row in rows:
        grid[query_ids.index(row["query_id"]), int(row["text_class"])] = float(row["similarity"])
    fig, axis = plt.subplots(figsize=(8, 0.65 * len(query_ids) + 2))
    image = axis.imshow(grid, cmap="coolwarm", aspect="auto")
    axis.set_xticks(range(4))
    axis.set_xticklabels(["Abyssinian", "Bengal", "beagle", "pug"], rotation=20, ha="right")
    axis.set_yticks(range(len(query_ids)))
    axis.set_yticklabels(query_ids, fontsize=8)
    for row_index in range(len(query_ids)):
        for class_id in range(4):
            axis.text(class_id, row_index, f"{grid[row_index, class_id]:.3f}",
                      ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=axis, label="cosine similarity")
    axis.set_title("M4: CLIP image–text, 3 успешных и 3 неуспешных запроса по фиксированному правилу")
    plt.tight_layout()
    fig.savefig(FIGS / "m4_clip_heatmap.png", dpi=140)
    plt.close(fig)
    return {"n_queries": len(query_ids), "figure": "m4_clip_heatmap.png"}


def result_figures():
    R = RESULTS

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

    atlas_path = R / "matrix" / "atlas_clip_matched.json"
    if atlas_path.exists():
        at = json.loads(atlas_path.read_text(encoding="utf-8"))
        reps = list(at)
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
        ax.set_title("Атлас 5×5: общий CLIP-matched validation subset (5 фото/класс, n=20)")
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

    clip_heatmap()
    return {"result_figures": ["atlas_representations.png", "robustness_matrix.png",
                               "atlas_matrix.png", "m4_clip_heatmap.png",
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

    betas = linear_betas(100); ab = alpha_bars(betas); sq = np.sqrt(ab)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(range(1, 101), sq); ax[0].set_xlabel("t"); ax[0].set_ylabel("sqrt(alpha_bar_t)")
    ax[0].set_title("sqrt(alpha_bar_t) падает к t=T")
    ax[0].axhline(sq[-1], ls="--", color="r", lw=1)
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
                   choices=("all", "m0", "m1", "m2", "m3", "m5", "m7", "m8", "papers", "results"))
    args = p.parse_args()
    FIGS.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    out = {}
    if args.only in ("all", "results"):
        out["results"] = result_figures()
    if args.only in ("all", "papers"):
        out["papers"] = paper_figures()
    if args.only in ("all", "m0"):
        out["m0"] = m0_grid(args.data_root)
    if args.only in ("all", "m1"):
        out["m1"] = m1_curves()
    if args.only in ("all", "m2"):
        out["m2"] = m2_sobel_canny(args.data_root)
    if args.only in ("all", "m3"):
        out["m3"] = m3_matches(args.data_root)
    if args.only in ("all", "m5"):
        out["m5"] = m5_panels(args.data_root)
    if args.only in ("all", "m7"):
        out["m7"] = m7_vae_pca(args.data_root)
    if args.only in ("all", "m8"):
        out["m8"] = {"gen2d": m7m8_gen2d_figures(),
                     "spectra": m8_spectra(args.data_root)}
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
