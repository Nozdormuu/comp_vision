import numpy as np
from PIL import Image

from common import read_manifest, read_sidecar, sha256_file, sha256_manifest

IGNORE = 255


def load_trimap(mask_path):
    arr = np.asarray(Image.open(mask_path), dtype=np.uint8)
    unique = set(np.unique(arr).tolist())
    if not unique <= {1, 2, 3}:
        raise ValueError(f"в маске {mask_path} неожиданные значения: {sorted(unique)}")
    return arr


def trimap_to_binary(mask):
    out = np.full(mask.shape, IGNORE, dtype=np.uint8)
    out[mask == 1] = 1
    out[mask == 2] = 0
    return out


def load_original_image(image_path):
    with Image.open(image_path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))


def preprocess_image(image, size=64):
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[0] != 3:
        raise ValueError("ожидается RGB CHW")
    hwc = np.clip(np.transpose(arr, (1, 2, 0)), 0.0, 1.0)
    pil = Image.fromarray((hwc * 255).round().astype(np.uint8))
    pil = pil.resize((size, size), Image.Resampling.BILINEAR)
    return np.transpose(np.asarray(pil, dtype=np.float32) / 255.0, (2, 0, 1))


def preprocess_trimap(mask, size=64):
    raw = np.asarray(mask, dtype=np.uint8)
    if set(np.unique(raw).tolist()) - {1, 2, 3}:
        raise ValueError("ожидается исходная trimap со значениями 1/2/3")
    pil = Image.fromarray(raw).resize((size, size), Image.Resampling.NEAREST)
    return trimap_to_binary(np.asarray(pil, dtype=np.uint8))


def load_image(image_path, size=64):
    return preprocess_image(load_original_image(image_path), size)


def load_mask(mask_path, size=64):
    with Image.open(mask_path) as im:
        im = im.resize((size, size), Image.Resampling.NEAREST)
        raw = np.asarray(im, dtype=np.uint8)
    binary = trimap_to_binary(raw)
    values = set(np.unique(binary).tolist())
    if not values <= {0, 1, IGNORE}:
        raise ValueError(f"некорректные метки маски: {sorted(values)}")
    return binary


def parse_class_id(row):
    cid = int(row["class_id"])
    if cid not in (0, 1, 2, 3):
        raise ValueError(f"class_id вне 0..3: {cid}")
    return cid


class PetDataset:

    def __init__(self, data_root, manifest_path, split="train", size=64,
                 verify_hash=False):
        self.data_root = str(data_root)
        self.rows = [r for r in read_manifest(manifest_path) if r["split"] == split]
        if not self.rows:
            raise ValueError(f"в manifest нет строк для split={split}")
        self.size = size
        self.verify_hash = verify_hash

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        image_path = f"{self.data_root}/{row['image_path']}"
        mask_path = f"{self.data_root}/{row['mask_path']}"
        if self.verify_hash:
            if sha256_file(image_path) != row["image_sha256"]:
                raise ValueError(f"хеш изображения не совпал: {row['image_id']}")
        image = load_image(image_path, self.size)
        mask = load_mask(mask_path, self.size)
        if image.shape[1:] != mask.shape:
            raise ValueError("геометрия изображения и маски разошлись")
        return {
            "image": image,
            "mask": mask,
            "class_id": parse_class_id(row),
            "image_id": row["image_id"],
            "source_id": row["source_id"],
        }


def batch_shapes(dataset, batch_size=12):
    n = min(batch_size, len(dataset))
    images = np.stack([dataset[i]["image"] for i in range(n)])
    masks = np.stack([dataset[i]["mask"] for i in range(n)])
    labels = np.array([dataset[i]["class_id"] for i in range(n)], dtype=np.int64)
    return {
        "images": images.shape,
        "masks": masks.shape,
        "labels": labels.shape,
    }


def verify_no_leakage(rows):
    where = {}
    for row in rows:
        src = row["source_id"]
        if src in where and where[src] != row["split"]:
            raise ValueError(f"утечка source_id {src}: {where[src]} и {row['split']}")
        where[src] = row["split"]
    return True


def manifest_matches_sidecar(manifest_path):
    meta = read_sidecar(manifest_path)
    if meta is None:
        return True
    return meta.get("manifest_sha256") == sha256_manifest(manifest_path)
