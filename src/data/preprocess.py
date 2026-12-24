"""Reproducible chest X-ray preprocessing (Week 02).

Eval pipeline
    read grayscale -> aspect-preserving resize + black padding to a square
    -> percentile windowing (optional) -> CLAHE (optional)
    -> mean/std normalisation -> float32 array of shape (3, S, S)
Train pipeline
    same as eval, plus a small intensity-only augmentation (gamma, contrast, brightness)

Deliberately NOT used: horizontal/vertical flips, rotations, crops, blur, noise, colour jitter.
Left/right and up/down carry diagnostic meaning (heart on the image left, "left pleural
effusion" in the report), and a crop could remove the lung apices or costophrenic angles.

Every parameter lives in PreprocessConfig, which can be saved to JSON with a fingerprint, so
any result can be traced back to the exact preprocessing that produced it.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import platform
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

try:  # torch is optional, so the module can be tested and used without it
    import torch
    from torch.utils.data import Dataset as _DatasetBase
except ImportError:  # pragma: no cover
    torch = None
    _DatasetBase = object

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- config
@dataclass(frozen=True)
class PreprocessConfig:
    version: str = "v1"
    image_size: int = 224                       # output is image_size x image_size
    pad_value: float = 0.0                      # padding is black, in [0, 1] units
    percentile_clip: tuple | None = (0.5, 99.5)  # window to these percentiles, None = off
    clahe_clip_limit: float | None = None       # None = CLAHE off
    clahe_tile: int = 8
    to_rgb: bool = True                         # replicate to 3 channels for pretrained encoders
    mean: tuple = IMAGENET_MEAN
    std: tuple = IMAGENET_STD
    aug_gamma: tuple = (0.9, 1.1)               # training-only, intensity-only bounds
    aug_contrast: float = 0.10                  # contrast factor in [1 - x, 1 + x]
    aug_brightness: float = 0.05                # additive shift in [-x, +x] (image range is 0..1)
    seed: int = 42

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def replace(self, **changes) -> "PreprocessConfig":
        return dataclasses.replace(self, **changes)

    def fingerprint(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:12]

    @classmethod
    def from_dict(cls, d: dict) -> "PreprocessConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        clean = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in names}
        return cls(**clean)


def save_config(cfg: PreprocessConfig, path) -> dict:
    """Write the config as JSON, with its fingerprint and the library versions used."""
    payload = {
        **cfg.to_dict(),
        "fingerprint": cfg.fingerprint(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_config(path, verify: bool = True) -> PreprocessConfig:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg = PreprocessConfig.from_dict(payload)
    if verify and payload.get("fingerprint") not in (None, cfg.fingerprint()):
        raise ValueError(f"{path}: parameters do not match the stored fingerprint (file edited by hand?)")
    return cfg


# --------------------------------------------------------------------------- reading
def _decode(path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)     # works with non-ASCII Windows paths
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"cannot decode image: {path}")
    return img


def _to_gray01(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    return img.astype(np.float32) / scale


def read_gray(path) -> np.ndarray:
    """Read a PNG/JPEG as float32 grayscale in [0, 1]. Handles 8/16-bit and 3/4-channel files."""
    return _to_gray01(_decode(path))


def describe_image(path) -> dict:
    """Facts about one raw file, used to audit the dataset before choosing parameters."""
    raw = _decode(path)
    gray = _to_gray01(raw)
    h, w = gray.shape
    k = max(1, int(0.1 * min(h, w)))
    corners = np.concatenate([gray[:k, :k].ravel(), gray[:k, -k:].ravel(),
                              gray[-k:, :k].ravel(), gray[-k:, -k:].ravel()])
    return {
        "file": Path(path).name, "width": w, "height": h, "aspect": round(w / h, 3),
        "channels": 1 if raw.ndim == 2 else raw.shape[2], "dtype": str(raw.dtype),
        "min": float(gray.min()), "max": float(gray.max()),
        "mean": float(gray.mean()), "std": float(gray.std()),
        "corner_mean": float(corners.mean()),
        "possibly_inverted": bool(corners.mean() > 0.5),   # heuristic: bright background
    }


# --------------------------------------------------------------------------- geometry
def resize_pad(img: np.ndarray, size: int, pad_value: float = 0.0):
    """Aspect-preserving resize of the longer side to `size`, centred on a square canvas.

    Nothing is cropped, so no anatomy is lost. Returns (image, foreground_mask, meta);
    meta lets later phases map a heatmap back onto the original image.
    """
    h, w = img.shape
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = np.clip(cv2.resize(img, (nw, nh), interpolation=interp), 0.0, 1.0)
    out = np.full((size, size), pad_value, dtype=np.float32)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = resized
    mask = np.zeros((size, size), dtype=bool)
    mask[top:top + nh, left:left + nw] = True
    meta = {"orig_h": h, "orig_w": w, "scale": float(scale), "top": top, "left": left,
            "new_h": nh, "new_w": nw, "size": size}
    return out, mask, meta


def foreground_mask(meta: dict) -> np.ndarray:
    m = np.zeros((meta["size"], meta["size"]), dtype=bool)
    m[meta["top"]:meta["top"] + meta["new_h"], meta["left"]:meta["left"] + meta["new_w"]] = True
    return m


# --------------------------------------------------------------------------- intensity
def _repad(img: np.ndarray, mask: np.ndarray, pad_value: float) -> np.ndarray:
    out = img.astype(np.float32, copy=True)
    out[~mask] = pad_value
    return out


def window_percentile(img, mask, lo_p, hi_p, pad_value=0.0):
    """Clip the extreme pixels (percentiles of the real image area only) and rescale to [0, 1]."""
    lo, hi = np.percentile(img[mask], [lo_p, hi_p])
    if hi - lo < 1e-6:
        return img
    return _repad(np.clip((img - lo) / (hi - lo), 0.0, 1.0), mask, pad_value)


def apply_clahe(img, mask, clip_limit, tile=8, pad_value=0.0):
    """Contrast-limited adaptive histogram equalisation.

    Runs on 8-bit data on purpose: the usual clip limits (2.0 = mild, 4.0 = strong) assume 256
    histogram bins. With 16-bit data OpenCV uses 65,536 bins and the clip limit stops having any
    effect, so "mild" would silently behave like full equalisation.
    """
    u8 = np.round(np.clip(img, 0, 1) * 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile), int(tile)))
    out = clahe.apply(u8).astype(np.float32) / 255.0
    return _repad(out, mask, pad_value)


def adjust_intensity(img, mask, gamma=1.0, contrast=1.0, brightness=0.0, pad_value=0.0):
    """Gamma, then contrast around the image mean, then a brightness shift. Geometry is untouched."""
    out = np.clip(img, 0.0, 1.0) ** gamma
    mu = out[mask].mean()
    out = np.clip((out - mu) * contrast + mu + brightness, 0.0, 1.0)
    return _repad(out, mask, pad_value)


def sample_aug_params(cfg: PreprocessConfig, rng: np.random.Generator) -> dict:
    return {
        "gamma": float(rng.uniform(*cfg.aug_gamma)),
        "contrast": float(1.0 + rng.uniform(-cfg.aug_contrast, cfg.aug_contrast)),
        "brightness": float(rng.uniform(-cfg.aug_brightness, cfg.aug_brightness)),
    }


# --------------------------------------------------------------------------- pipeline
def preprocess(src, cfg: PreprocessConfig, train: bool = False, rng=None,
               aug_params: dict | None = None, return_meta: bool = False):
    """Image path (or 2-D array in [0, 1]) -> float32 array (C, S, S), C = 3 if cfg.to_rgb else 1."""
    img = read_gray(src) if isinstance(src, (str, Path)) else np.asarray(src, dtype=np.float32)
    img, mask, meta = resize_pad(img, cfg.image_size, cfg.pad_value)

    if cfg.percentile_clip:
        img = window_percentile(img, mask, *cfg.percentile_clip, pad_value=cfg.pad_value)
    if cfg.clahe_clip_limit:
        img = apply_clahe(img, mask, cfg.clahe_clip_limit, cfg.clahe_tile, cfg.pad_value)
    if train:
        if aug_params is None:
            if rng is None:
                raise ValueError("train=True needs rng=np.random.default_rng(...) or aug_params")
            aug_params = sample_aug_params(cfg, rng)
        img = adjust_intensity(img, mask, pad_value=cfg.pad_value, **aug_params)

    if cfg.to_rgb:
        x = np.stack([(img - m) / s for m, s in zip(cfg.mean[:3], cfg.std[:3])])
    else:
        x = ((img - float(np.mean(cfg.mean))) / float(np.mean(cfg.std)))[None]
    x = np.ascontiguousarray(x, dtype=np.float32)
    return (x, meta) if return_meta else x


def to_display(x: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """Undo the normalisation of channel 0 -> a 2-D image in [0, 1] for plotting and checks."""
    if cfg.to_rgb:
        return np.clip(x[0] * cfg.std[0] + cfg.mean[0], 0.0, 1.0)
    return np.clip(x[0] * float(np.mean(cfg.std)) + float(np.mean(cfg.mean)), 0.0, 1.0)


# --------------------------------------------------------------------------- orientation guard
def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel() - a.mean()
    b = b.astype(np.float64).ravel() - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom > 0 else 0.0


_WRONG_ORIENTATIONS = {
    "hflip": lambda a: a[:, ::-1], "vflip": lambda a: a[::-1, :], "rot180": lambda a: a[::-1, ::-1],
    "rot90": lambda a: np.rot90(a, 1), "rot270": lambda a: np.rot90(a, 3),
}


def orientation_check(path, cfg: PreprocessConfig, n_aug: int = 10, extra_variants: dict | None = None) -> dict:
    """Check that the pipeline output still has the original anatomical orientation.

    Reference = same geometry, no intensity operations. Every output variant (eval pipeline and
    `n_aug` random training draws) must correlate better with the reference than with any
    flipped/rotated copy of it (chest X-rays are nearly symmetric, so each variant is compared
    with its own wrong-orientation copies, not with a global threshold). `extra_variants` maps a name to a function(reference) -> 2-D
    array, used as a negative control (for example a deliberately flipped image).
    """
    ref_cfg = cfg.replace(percentile_clip=None, clahe_clip_limit=None)
    ref = to_display(preprocess(path, ref_cfg), ref_cfg)
    wrong = {k: f(ref) for k, f in _WRONG_ORIENTATIONS.items()}

    variants = {"eval": to_display(preprocess(path, cfg), cfg)}
    rng = np.random.default_rng(cfg.seed)
    for i in range(n_aug):
        variants[f"train_{i}"] = to_display(preprocess(path, cfg, train=True, rng=rng), cfg)
    for name, fn in (extra_variants or {}).items():
        variants[name] = fn(ref)

    ref_scores, margins = [], []
    for v in variants.values():
        r = ncc(v, ref)
        w = max(ncc(v, a) for a in wrong.values())
        ref_scores.append(r)
        margins.append(r - w)          # how much closer the variant is to the true orientation
    min_ref, min_margin = min(ref_scores), min(margins)
    return {"n_variants": len(variants), "min_ncc_ref": round(min_ref, 4),
            "min_margin": round(min_margin, 4),
            "passed": bool(min_margin > 0)}


# --------------------------------------------------------------------------- dataset
class CXRDataset(_DatasetBase):
    """Manifest -> preprocessed images. Deterministic: the same (seed, epoch, index) always
    gives the same augmentation, regardless of DataLoader workers or batch order.

    Call `set_epoch(e)` at the start of each epoch, and keep DataLoader(persistent_workers=False)
    so the workers see the new epoch.
    """

    def __init__(self, manifest, cfg: PreprocessConfig, root=".", train: bool = False, label_cols=None):
        if isinstance(manifest, (str, Path)):
            manifest = pd.read_csv(manifest, dtype={"patient_proxy": str})   # keep "0001" as text
        self.df = manifest.reset_index(drop=True)
        self.cfg, self.root, self.train = cfg, Path(root), train
        self.label_cols = list(label_cols) if label_cols else None
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int) -> dict:
        row = self.df.iloc[i]
        rng = np.random.default_rng([self.cfg.seed, self.epoch, int(i)]) if self.train else None
        x = preprocess(self.root / row["image_path"], self.cfg, train=self.train, rng=rng)
        item = {"image": torch.from_numpy(x) if torch is not None else x,
                "study_id": int(row["study_id"]), "index": int(i)}
        if self.label_cols:
            labels = row[self.label_cols].to_numpy(dtype=np.float32)
            item["labels"] = torch.from_numpy(labels) if torch is not None else labels
        return item
