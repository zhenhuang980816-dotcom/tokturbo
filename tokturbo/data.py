# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Test images. The data directory holds

  imagenetv2/<class index>/<file>   ImageNetV2 matched-frequency (Hugging Face dataset vaishaal/ImageNetV2, MIT)
  coco/<file>                       COCO val2017 (images.cocodataset.org/zips/val2017.zip)
  kodak/kodimNN.png                 the 24 Kodak images

as written by run/00_setup.sh. The paper uses the first file (sorted) of every ImageNetV2 class, the first 1000 COCO
val2017 files (sorted) and all Kodak images; the receiver sweeps then take evenly spaced subsets of them.
"""
from pathlib import Path

EXT = (".jpeg", ".jpg", ".png", ".JPEG", ".JPG", ".PNG")


def imagenetv2(root, n=1000):
    """ImageNetV2 matched-frequency: the first file (sorted) of each class folder, whose name is the ImageNet class
    index. With n < 1000 the classes are subsampled evenly."""
    root = Path(root)
    items = []
    for c in range(1000):
        files = sorted(p for p in (root / str(c)).iterdir() if p.suffix in EXT)
        items.append({"path": str(files[0]), "label": c, "id": f"inv2_{c:03d}_{files[0].stem}"})
    if n < 1000:
        items = [items[(i * 1000) // n] for i in range(n)]
    return items


def coco(root, n=1000):
    files = sorted(p for p in Path(root).iterdir() if p.suffix in EXT)[:n]
    return [{"path": str(p), "label": -1, "id": f"coco_{p.stem}"} for p in files]


def kodak(root):
    files = sorted(p for p in Path(root).iterdir() if p.name.startswith("kodim") and p.suffix in EXT)
    return [{"path": str(p), "label": -1, "id": p.stem} for p in files]


def listing(name, data_dir, n=None):
    root = Path(data_dir) / name
    if name == "imagenetv2":
        return imagenetv2(root, n or 1000)
    if name == "coco":
        return coco(root, n or 1000)
    if name == "kodak":
        return kodak(root)
    raise ValueError(name)
