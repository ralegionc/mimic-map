"""Round 2: sample observations at 1 degree and embed up to 3 photos each.

Reuses round 1 embeddings when the photo is the same. Resumable shards in data/derived/emb_r2/.
Run: python src/r2_score.py sample|embed
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from collect import DER, RAW
from embed import centre_crop, embed_images
from inat import load_photo

R2 = RAW / "r2"
EMB2 = DER / "emb_r2"
EMB2.mkdir(parents=True, exist_ok=True)
DEG, CAP, CAP_USER, MIN_N, MAX_PHOTOS, SEED = 1.0, 15, 5, 10, 3, 2026


def cell1(lat, lon, deg=DEG):
    return (np.floor(np.asarray(lat) / deg).astype(int) * 1000 + np.floor(np.asarray(lon) / deg).astype(int))


def load_photo_taxa():
    fs = [f for f in R2.glob("obs_*.parquet")]
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    from collect import ROLES
    d["species"] = d.label
    d["role"] = d.species.map(ROLES)
    d["cell"] = cell1(d.lat, d.lon)
    d["month"] = pd.to_datetime(d.observed_on, errors="coerce").dt.month
    return d


def sample():
    d = load_photo_taxa().sample(frac=1.0, random_state=SEED)
    d = d.groupby(["species", "cell", "user_id"], sort=False).head(CAP_USER)
    capped = d.groupby(["species", "cell"], sort=False).head(CAP)
    d = pd.concat([capped[capped.role != "k1"], d[d.role == "k1"]])   # K1 keeps every observation
    n = d.groupby(["species", "cell"]).obs_id.transform("size")
    d = d[(n >= MIN_N) | (d.role == "fly")]
    rows = []
    for r in d.itertuples():
        for k, p in enumerate(json.loads(r.photos)[:MAX_PHOTOS]):
            rows.append({"obs_id": r.obs_id, "k": k, "photo_id": p["id"], "url": p["url"], "lic": p["lic"],
                         "attr": p["attr"]})
    ph = pd.DataFrame(rows)
    d.drop(columns=["photos"]).reset_index(drop=True).to_parquet(DER / "r2_sample.parquet")
    ph.to_parquet(DER / "r2_photos.parquet")
    print(d.groupby("role").size().to_string())
    print("photos:", len(ph), " per obs:", round(len(ph) / len(d), 2))
    old = pd.read_parquet(DER / "sample.parquet")[["obs_id", "photo_id"]]
    print("reusable from round 1:", ph.photo_id.isin(old.photo_id).sum())


def done_ids():
    ids = [np.load(f)["photo_id"] for f in EMB2.glob("shard_*.npz")]
    return set(np.concatenate(ids).tolist()) if ids else set()


def seed_from_round1():
    """Copy round 1 vectors for photos that are reused (same photo id, same model and crop)."""
    if (EMB2 / "shard_r1.npz").exists():
        return
    from score import load_embeddings
    ph = pd.read_parquet(DER / "r2_photos.parquet")
    old = pd.read_parquet(DER / "sample.parquet")[["obs_id", "photo_id"]]
    ids, vec = load_embeddings()
    pos = pd.Series(np.arange(len(ids)), index=ids)
    old = old[old.obs_id.isin(pos.index) & old.photo_id.isin(ph.photo_id)]
    np.savez(EMB2 / "shard_r1.npz", photo_id=old.photo_id.values,
             vec=vec[pos.loc[old.obs_id].values].astype(np.float16))
    print("seeded", len(old), "vectors from round 1")


def embed():
    seed_from_round1()
    ph = pd.read_parquet(DER / "r2_photos.parquet")
    have = done_ids()
    todo = ph[~ph.photo_id.isin(have)].drop_duplicates("photo_id").sample(frac=1.0, random_state=7)
    print(f"{len(have)} done, {len(todo)} to go", flush=True)
    k = len(list(EMB2.glob("shard_0*.npz")))
    t0, SH = time.time(), 512
    starts = list(range(0, len(todo), SH))
    with ThreadPoolExecutor(12) as ex:
        fetch = lambda st: [ex.submit(load_photo, u) for u in todo.url.iloc[st:st + SH]]
        nxt = fetch(starts[0]) if starts else None
        for i, st in enumerate(starts):
            chunk = todo.iloc[st:st + SH]
            imgs = [f.result() for f in nxt]
            nxt = fetch(starts[i + 1]) if i + 1 < len(starts) else None
            ok = [(pid, centre_crop(im)) for pid, im in zip(chunk.photo_id, imgs) if im is not None]
            vecs = [embed_images([im for _, im in ok[b:b + 32]]) for b in range(0, len(ok), 32)]
            if vecs:
                np.savez(EMB2 / f"shard_{k:04d}.npz", photo_id=np.array([p for p, _ in ok]),
                         vec=np.concatenate(vecs).astype(np.float16))
            k += 1
            n = st + len(chunk)
            rate = n / (time.time() - t0)
            print(f"{n}/{len(todo)}  {rate:.2f}/s  eta {(len(todo) - n) / rate / 3600:.1f} h", flush=True)


def load_r2_embeddings():
    parts = [np.load(f) for f in sorted(EMB2.glob("shard_*.npz"))]
    return (np.concatenate([p["photo_id"] for p in parts]),
            np.concatenate([p["vec"] for p in parts]).astype(np.float32))


if __name__ == "__main__":
    {"sample": sample, "embed": embed}[sys.argv[1]]()
