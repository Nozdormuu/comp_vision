import csv
import hashlib
import json
from pathlib import Path

CLASS_NAMES = ("Abyssinian", "Bengal", "beagle", "pug")
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_manifest(path):
    data = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_manifest(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"пустой manifest: {path}")
    return rows


def read_sidecar(manifest_path):
    sidecar = Path(manifest_path).with_suffix(".json")
    if not sidecar.exists():
        return None
    return json.loads(sidecar.read_text(encoding="utf-8"))


def subset_hash(source_ids):
    ids = sorted(set(str(s) for s in source_ids))
    return sha256_text("\n".join(ids))


def split_rows(rows, split):
    return [r for r in rows if r["split"] == split]
