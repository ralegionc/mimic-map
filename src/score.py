"""Embed every sampled photo (centre crop, BioCLIP) in resumable shards.

Run: python src/score.py
Writes data/derived/emb/shard_*.npz with arrays obs_id and vec (float16).
"""
import os
import time

import numpy as np
import pandas as pd

from collect import DER
from embed import centre_crop, embed_images
from inat import load_photo
from concurrent.futures import ThreadPoolExecutor

EMB = DER / "emb"
EMB.mkdir(exist_ok=True)
SHARD = 512


def done_ids():
    ids = [np.load(f)["obs_id"] for f in EMB.glob("shard_*.npz")]
    return set(np.concatenate(ids).tolist()) if ids else set()


def load_embeddings() -> pd.DataFrame:
    parts = [np.load(f) for f in sorted(EMB.glob("shard_*.npz"))]
    ids = np.concatenate([p["obs_id"] for p in parts])
    vec = np.concatenate([p["vec"] for p in parts]).astype(np.float32)
    return ids, vec


def main():
    s = pd.read_parquet(DER / "sample.parquet")
    have = done_ids()
    todo = s[~s.obs_id.isin(have)].reset_index(drop=True)
    # interleave roles so a partial run already covers every species
    todo = todo.sample(frac=1.0, random_state=7).reset_index(drop=True)
    print(f"{len(have)} done, {len(todo)} to go", flush=True)
    k = len(list(EMB.glob("shard_*.npz")))
    t0 = time.time()
    starts = list(range(0, len(todo), SHARD))
    with ThreadPoolExecutor(12) as ex:
        fetch = lambda st: [ex.submit(load_photo, u) for u in todo.iloc[st:st + SHARD].photo_url]
        nxt = fetch(starts[0]) if starts else None
        for i, st in enumerate(starts):
            chunk = todo.iloc[st:st + SHARD]
            imgs = [f.result() for f in nxt]
            nxt = fetch(starts[i + 1]) if i + 1 < len(starts) else None  # prefetch while embedding
            ok = [(oid, centre_crop(im)) for oid, im in zip(chunk.obs_id, imgs) if im is not None]
            vecs = []
            for b in range(0, len(ok), 32):
                vecs.append(embed_images([im for _, im in ok[b:b + 32]]))
            np.savez(EMB / f"shard_{k:04d}.npz", obs_id=np.array([o for o, _ in ok]),
                     vec=np.concatenate(vecs).astype(np.float16))
            k += 1
            n = st + len(chunk)
            rate = n / (time.time() - t0)
            print(f"{n}/{len(todo)}  {rate:.2f}/s  eta {(len(todo) - n) / rate / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
