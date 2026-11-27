"""Pilot: does a BioCLIP wasp-vs-fly axis behave sensibly on a few hundred photos?

Looks only at metric behaviour (wasps high, plain flies low, mimics between),
never at the geography that the pre-registered hypotheses are about.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from inat import fetch_observations
from embed import embed_urls

OUT = Path(__file__).resolve().parents[1] / "data" / "pilot"
OUT.mkdir(parents=True, exist_ok=True)
TAXA = {"Vespula germanica": 126155, "Vespula vulgaris": 127777, "Calliphora vicina": 119115,
        "Mesembrina meridiana": 333502, "Chrysotoxum festivum": 451465,
        "Episyrphus balteatus": 52482, "Volucella bombylans": 61857, "Eristalis tenax": None}

frames = []
for name, tid in TAXA.items():
    if tid is None:
        continue
    t = time.time()
    d = fetch_observations(tid, limit=150).head(150)
    print(name, len(d), f"{time.time()-t:.0f}s", flush=True)
    frames.append(d)
obs = pd.concat(frames, ignore_index=True)
full, crop, idx = [], [], []
t = time.time()
for i, a, b, _ in embed_urls(obs.photo_url):
    idx.append(i); full.append(a); crop.append(b)
print("embedded", len(idx), f"{time.time()-t:.0f}s")
obs = obs.iloc[idx].reset_index(drop=True)
obs.to_parquet(OUT / "obs.parquet")
np.save(OUT / "full.npy", np.stack(full)); np.save(OUT / "crop.npy", np.stack(crop))
