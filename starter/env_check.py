"""Report the actual environment; never select a mandatory GPU."""
import argparse
import importlib
import importlib.metadata
import json
import platform
from pathlib import Path


def report(check_imports=False):
    packages = {}
    for name in ("numpy", "pillow", "scikit-learn", "scikit-image", "torch",
                 "torchvision", "transformers", "opencv-python-headless", "opencv-python"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    result = {"python": platform.python_version(), "platform": platform.platform(),
              "packages": packages, "device": "cpu"}
    try:
        import torch
        result["cuda_available"] = torch.cuda.is_available()
        result["mps_available"] = torch.backends.mps.is_available()
        if result["cuda_available"]:
            result["device"] = torch.cuda.get_device_name(0)
    except Exception as exc:
        result["torch_note"] = str(exc)
    if check_imports:
        # Distribution metadata alone cannot detect incompatible binary wheels
        # or lazy-import failures. No weights or datasets are downloaded here.
        # skimage is optional for this project (SIFT/Canny come from cv2); it only
        # warns when a wheel for the interpreter is unavailable.
        required = {"numpy": (), "PIL.Image": (), "sklearn": (),
                    "torch": (), "torchvision": (),
                    "cv2": ("SIFT_create",),
                    "transformers": ("CLIPModel", "CLIPProcessor")}
        optional = {"skimage": ()}
        result["import_checks"] = {}
        for module_name, attributes in {**required, **optional}.items():
            try:
                module = importlib.import_module(module_name)
                for name in attributes:
                    getattr(module, name)
                result["import_checks"][module_name] = {"ok": True}
            except Exception as exc:
                result["import_checks"][module_name] = {
                    "ok": False, "optional": module_name in optional,
                    "error": f"{type(exc).__name__}: {exc}"}
        result["import_check_passed"] = all(
            check["ok"] for name, check in result["import_checks"].items()
            if name in required)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/environment.json"))
    parser.add_argument("--check-imports", action="store_true",
                        help="Import the full course stack without downloading weights; exit 1 on errors")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = report(args.check_imports)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.out.read_text(encoding="utf-8"))
    if args.check_imports and not result["import_check_passed"]:
        raise SystemExit(1)
