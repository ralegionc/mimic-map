"""BioCLIP image embeddings for streamed iNaturalist photos.

Each photo is downloaded, embedded (whole frame and a centre crop), and discarded.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("HF_HOME", "D:/hf-cache")

import numpy as np
import torch

from inat import load_photo

_MODEL = {}


def model():
    if not _MODEL:
        import open_clip
        torch.set_num_threads(int(os.environ.get("MIMIC_THREADS", "6")))
        m, _, pre = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
        m.eval()
        tok = open_clip.get_tokenizer("hf-hub:imageomics/bioclip")
        _MODEL.update(m=m, pre=pre, tok=tok)
    return _MODEL


def centre_crop(img, frac: float = 0.6):
    w, h = img.size
    s = int(min(w, h) * frac)
    l, t = (w - s) // 2, (h - s) // 2
    return img.crop((l, t, l + s, t + s))


@torch.no_grad()
def embed_images(imgs) -> np.ndarray:
    M = model()
    x = torch.stack([M["pre"](im) for im in imgs])
    f = M["m"].encode_image(x)
    f = f / f.norm(dim=-1, keepdim=True)
    return f.numpy().astype(np.float32)


@torch.no_grad()
def embed_text(texts) -> np.ndarray:
    M = model()
    f = M["m"].encode_text(M["tok"](texts))
    f = f / f.norm(dim=-1, keepdim=True)
    return f.numpy().astype(np.float32)


def embed_urls(urls, batch: int = 32, workers: int = 8, keep=None):
    """Yield (index, full_vec, crop_vec, PIL image or None) in input order chunks.
    `keep(i)` decides whether the PIL image is returned for later colour analysis."""
    urls = list(urls)
    with ThreadPoolExecutor(workers) as ex:
        for s in range(0, len(urls), batch):
            chunk = list(ex.map(load_photo, urls[s:s + batch]))
            ok = [(s + j, im) for j, im in enumerate(chunk) if im is not None]
            if not ok:
                continue
            full = embed_images([im for _, im in ok])
            crop = embed_images([centre_crop(im) for _, im in ok])
            for (i, im), a, b in zip(ok, full, crop):
                yield i, a, b, (im if keep and keep(i) else None)
