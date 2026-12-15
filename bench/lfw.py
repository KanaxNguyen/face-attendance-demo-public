"""LFW (deep-funneled) pair loader for verification benchmarks.

Data: Labeled Faces in the Wild, University of Massachusetts Amherst.
No licence is attached to LFW; it is distributed for research. It is used
here only to measure verification accuracy and is never committed. It is
downloaded by scikit-learn's ``fetch_lfw_pairs`` mirror into ``.cache/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LFW = ROOT / ".cache" / "sklearn" / "lfw_home"


@dataclass(frozen=True)
class Pair:
    fold: int
    a: Path
    b: Path
    same: bool


def _img(root: Path, name: str, index: str) -> Path:
    return root / "lfw_funneled" / name / f"{name}_{int(index):04d}.jpg"


def ensure_lfw(root: Path = DEFAULT_LFW) -> Path:
    if not (root / "pairs.txt").is_file():
        from sklearn.datasets import fetch_lfw_pairs

        # Downloads lfw-funneled.tgz + pairs files; skip the costly array cache.
        try:
            fetch_lfw_pairs(subset="10_folds", data_home=str(root.parent), download_if_missing=True, resize=0.1)
        except MemoryError:
            pass
    return root


def load_pairs(root: Path = DEFAULT_LFW) -> list[Pair]:
    lines = (root / "pairs.txt").read_text().strip().splitlines()
    folds, per = (int(x) for x in lines[0].split())
    pairs: list[Pair] = []
    body = lines[1:]
    for fold in range(folds):
        chunk = body[fold * 2 * per:(fold + 1) * 2 * per]
        for line in chunk:
            parts = line.split("\t")
            if len(parts) == 3:
                pairs.append(Pair(fold, _img(root, parts[0], parts[1]), _img(root, parts[0], parts[2]), True))
            else:
                pairs.append(Pair(fold, _img(root, parts[0], parts[1]), _img(root, parts[2], parts[3]), False))
    return pairs


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))
