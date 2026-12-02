"""Единый интерфейс проекта: classify(image), retrieve(image, k=5), localize(image).

Каждая функция возвращает вместе с результатом название метода и ограничения,
как требует задание (§2). Модели грузятся лениво: CLIP — для классификации и поиска,
LR-ASPP MobileNetV3 — для локализации. Вход принимает путь к файлу, PIL.Image или
numpy-массив HWC.

Пример:
    from interface import VisionLab
    lab = VisionLab(data_root="work/data/oxford-iiit-pet")
    print(lab.classify("photo.jpg"))
    print(lab.retrieve("photo.jpg", k=5))
    print(lab.localize("photo.jpg"))
"""

import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[1]
MANIFEST = ROOT / "work" / "manifests" / "manifest.csv"
DATA_ROOT = ROOT / "work" / "data" / "oxford-iiit-pet"

sys.path.insert(0, str(SRC))

CLASS_NAMES = ("Abyssinian", "Bengal", "beagle", "pug")
CLIP_MODEL = "openai/clip-vit-base-patch32"
CLIP_PROMPT = "a photo of a {breed}"


def _as_pil(image):
    from PIL import Image

    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0.0, 1.0) if arr.max() <= 1.0 else np.clip(arr, 0, 255)
        arr = (arr * 255).round().astype(np.uint8) if arr.max() <= 1 else arr.astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


class VisionLab:

    def __init__(self, data_root=None, manifest=None, local_files_only=True):
        self.data_root = Path(data_root) if data_root else DATA_ROOT
        self.manifest = Path(manifest) if manifest else MANIFEST
        self.local_files_only = local_files_only
        self._clip = None
        self._text = None
        self._segmenter = None
        self._gallery = None

    def _load_clip(self):
        if self._clip is not None:
            return
        import torch
        from transformers import CLIPModel, CLIPProcessor

        model = CLIPModel.from_pretrained(
            CLIP_MODEL, local_files_only=self.local_files_only).eval()
        processor = CLIPProcessor.from_pretrained(
            CLIP_MODEL, local_files_only=self.local_files_only)
        texts = [CLIP_PROMPT.format(breed=b) for b in CLASS_NAMES]
        with torch.no_grad():
            inputs = processor(text=texts, return_tensors="pt", padding=True)
            txt = model.text_model(input_ids=inputs["input_ids"],
                                   attention_mask=inputs["attention_mask"])
            t = model.text_projection(txt.pooler_output).cpu().numpy()
        self._clip = (model, processor)
        self._text = t / np.linalg.norm(t, axis=1, keepdims=True)

    def _image_embedding(self, images):
        import torch

        self._load_clip()
        model, processor = self._clip
        feats = []
        with torch.no_grad():
            for image in images:
                inputs = processor(images=_as_pil(image), return_tensors="pt")
                vis = model.vision_model(pixel_values=inputs["pixel_values"])
                f = model.visual_projection(vis.pooler_output).cpu().numpy()
                feats.append(f)
        f = np.concatenate(feats)
        return f / np.linalg.norm(f, axis=1, keepdims=True)

    def classify(self, image):
        emb = self._image_embedding([image])
        sims = (emb @ self._text.T)[0]
        idx = int(sims.argmax())
        return {
            "label": CLASS_NAMES[idx],
            "class_id": idx,
            "confidence": float(sims[idx]),
            "method": f"CLIP zero-shot ({CLIP_MODEL}), prompt '{CLIP_PROMPT}'",
            "limitations": ("zero-shot по четырём описаниям; распределение sims — "
                            "не калиброванная вероятность; предобученные веса могли "
                            "видеть похожие изображения Pet"),
        }

    def _build_gallery(self):
        if self._gallery is not None:
            return self._gallery
        from common import read_manifest
        from PIL import Image

        rows = [r for r in read_manifest(self.manifest) if r["split"] == "train"]
        images, ids, labels = [], [], []
        for r in rows:
            with Image.open(self.data_root / r["image_path"]) as im:
                images.append(im.convert("RGB"))
            ids.append(r["image_id"])
            labels.append(int(r["class_id"]))
        emb = self._image_embedding(images)
        self._gallery = (emb, ids, np.array(labels))
        return self._gallery

    def retrieve(self, image, k=5):
        emb = self._image_embedding([image])[0]
        gallery, ids, labels = self._build_gallery()
        query_id = Path(image).stem if isinstance(image, (str, Path)) else None
        keep = np.array([image_id != query_id for image_id in ids])
        gallery, labels = gallery[keep], labels[keep]
        ids = list(np.asarray(ids)[keep])
        sims = gallery @ emb
        order = np.lexsort((np.asarray(ids), -sims))[:k]
        hits = [{"image_id": ids[j], "label": CLASS_NAMES[int(labels[j])],
                 "score": float(sims[j])} for j in order]
        return {
            "results": hits,
            "method": f"CLIP cosine retrieval (gallery=train, k={k})",
            "limitations": ("поиск по визуальному сходству CLIP; gallery = train-сплит; "
                            "self по image_id исключён; метрика — precision@k, не гарантирует ту же особь"),
        }

    def _load_segmenter(self):
        if self._segmenter is not None:
            return
        from m5_localization import load_segmenter

        self._segmenter = load_segmenter()

    def localize(self, image):
        from m5_localization import predict_animal_mask, mask_to_box

        pil = _as_pil(image)
        arr = np.asarray(pil)
        self._load_segmenter()
        model, transform, cat_idx, dog_idx = self._segmenter
        fg, _ = predict_animal_mask(model, transform, arr, cat_idx, dog_idx)
        box = mask_to_box(fg)
        return {
            "mask": fg.astype(np.uint8),
            "box": box,
            "method": "LR-ASPP MobileNetV3 (COCO_WITH_VOC_LABELS_V1), cat+dog->animal",
            "limitations": ("бинарная локализация животного (вид), не четырёх пород; "
                            "модель не U-Net; пустая маска => нет детекции"),
        }


_DEFAULT = None


def _default():
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = VisionLab()
    return _DEFAULT


def classify(image):
    return _default().classify(image)


def retrieve(image, k=5):
    return _default().retrieve(image, k=k)


def localize(image):
    return _default().localize(image)


if __name__ == "__main__":
    import json

    target = sys.argv[1] if len(sys.argv) > 1 else None
    lab = VisionLab()
    if target is None:
        print("укажите путь к изображению: python interface.py <image>")
        raise SystemExit(0)
    print(json.dumps({"classify": lab.classify(target)}, ensure_ascii=False, indent=2))
