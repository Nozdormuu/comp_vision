import numpy as np


def validate_box(box):
    x1, y1, x2, y2 = box
    if x2 < x1 or y2 < y1:
        raise ValueError(f"некорректная рамка (x2<x1 или y2<y1): {box}")
    return x1, y1, x2, y2


def box_area(box):
    x1, y1, x2, y2 = validate_box(box)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = validate_box(box_a)
    bx1, by1, bx2, by2 = validate_box(box_b)
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = box_area(box_a) + box_area(box_b) - inter
    if union <= 0:
        return 0.0
    return inter / union


def nms(boxes, scores, iou_threshold=0.5):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64)
    if len(boxes) == 0:
        return np.zeros(0, dtype=int)
    order = sorted(range(len(boxes)), key=lambda i: (-scores[i], i))
    keep = []
    while order:
        i = order.pop(0)
        keep.append(i)
        rest = []
        for j in order:
            if iou(boxes[i], boxes[j]) <= iou_threshold:
                rest.append(j)
        order = rest
    return np.array(keep, dtype=int)


def _match_image(preds, gts, iou_thr=0.5):
    n = len(preds)
    tp = np.zeros(n, dtype=bool)
    used = np.zeros(len(gts), dtype=bool)
    order = sorted(range(n), key=lambda i: (-preds[i][0], i))
    for i in order:
        best_j, best_iou = -1, 0.0
        for j in range(len(gts)):
            if used[j]:
                continue
            v = iou(preds[i][1], gts[j])
            if v > best_iou:
                best_iou, best_j = v, j
        if best_j >= 0 and best_iou >= iou_thr:
            tp[i] = True
            used[best_j] = True
    return tp


def average_precision_05(predictions, ground_truth, iou_thr=0.5):
    indexed = list(enumerate(predictions))
    indexed.sort(key=lambda t: (-t[1]["confidence"], t[1]["image_id"], t[0]))

    per_image_tp = {}
    for img_id, group in _group_by(indexed):
        ordered = sorted(group, key=lambda t: (-t[1]["confidence"], t[0]))
        local = [(p["confidence"], p["box"]) for _, p in ordered]
        per_image_tp[img_id] = _match_image(local, ground_truth.get(img_id, []), iou_thr)
        for pos, (idx, _) in enumerate(ordered):
            per_image_tp[(img_id, idx)] = per_image_tp[img_id][pos]

    n_gt = sum(len(v) for v in ground_truth.values())
    if n_gt == 0:
        return 0.0
    tp_flags = np.array([per_image_tp[(p["image_id"], idx)] for idx, p in indexed],
                        dtype=bool)
    tp_cum = np.cumsum(tp_flags)
    fp_cum = np.cumsum(~tp_flags)
    recall = tp_cum / n_gt
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1)

    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])
    return float(ap)


def _group_by(indexed):
    groups = {}
    for idx, p in indexed:
        groups.setdefault(p["image_id"], []).append((idx, p))
    return list(groups.items())


def mask_to_box(mask):
    m = np.asarray(mask) > 0
    if not m.any():
        return None
    ys, xs = np.where(m)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def foreground_iou(pred_mask, gt_mask, ignore=255):
    p = np.asarray(pred_mask)
    g = np.asarray(gt_mask)
    valid = g != ignore
    if not valid.any():
        return float("nan")
    p = (p[valid] > 0)
    g = (g[valid] > 0)
    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    if union == 0:
        return 0.0
    return float(inter / union)


def pixel_accuracy(pred_mask, gt_mask, ignore=255):
    g = np.asarray(gt_mask)
    valid = g != ignore
    if not valid.any():
        return float("nan")
    p = (np.asarray(pred_mask)[valid] > 0)
    gt = (g[valid] > 0)
    return float((p == gt).mean())


def equivariance_agreement(pred_at_Tx, T_pred_x, valid):
    a = (np.asarray(pred_at_Tx) > 0)
    b = (np.asarray(T_pred_x) > 0)
    v = np.asarray(valid, dtype=bool)
    if not v.any():
        return float("nan")
    return float((a[v] == b[v]).mean())


def load_segmenter():
    import torch
    from torchvision.models.segmentation import (
        lraspp_mobilenet_v3_large, LRASPP_MobileNet_V3_Large_Weights)
    weights = LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1
    model = lraspp_mobilenet_v3_large(weights=weights).eval()
    cats = list(weights.meta["categories"])
    return model, weights.transforms(), cats.index("cat"), cats.index("dog")


def predict_animal_mask(model, transform, image_uint8, cat_idx, dog_idx):
    import torch
    import torch.nn.functional as F
    from PIL import Image

    H, W = image_uint8.shape[:2]
    tensor = transform(Image.fromarray(image_uint8)).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)["out"]
        logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
        probs = torch.softmax(logits, dim=1)[0]
        cls = logits.argmax(dim=1)[0]
    fg = ((cls == cat_idx) | (cls == dog_idx)).numpy()
    conf = (probs[cat_idx] + probs[dog_idx]).numpy()
    return fg, conf


def animal_confidence(fg_mask, conf_map):
    m = np.asarray(fg_mask, dtype=bool)
    if not m.any():
        return 0.0
    return float(np.asarray(conf_map)[m].mean())
