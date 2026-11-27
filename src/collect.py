"""Collect observation metadata, per-cell effort counts and summer climate.

Resumable: each taxon and each cell is cached under data/raw/ and skipped if present.
Run: python src/collect.py [obs|sample|counts|climate|all]
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
import requests

from inat import ROOT, count, fetch_observations

RAW = ROOT / "data" / "raw"
DER = ROOT / "data" / "derived"
RAW.mkdir(parents=True, exist_ok=True)
DER.mkdir(parents=True, exist_ok=True)

CELL_DEG = 2.0
CAP_CELL, CAP_USER, SEED = 30, 5, 2026
MIN_SAMPLED = 10      # species-cells below this cannot enter the analysis, so are not scored
POOL_CAP = 4000       # wasp and hornet probe pools (half train, half held out)

MIMICS = {
    "Episyrphus balteatus": 52482, "Syrphus ribesii": 52488, "Syrphus torvus": 322366,
    "Eupeodes corollae": 69190, "Eupeodes luniger": 210336, "Scaeva pyrastri": 52160,
    "Sphaerophoria scripta": 52964, "Dasysyrphus albostriatus": 346005, "Didea fasciata": 363776,
    "Chrysotoxum festivum": 451465, "Chrysotoxum cautum": 124549, "Chrysotoxum bicinctum": 337019,
    "Xanthogramma pedissequum": 136600, "Xanthogramma citrofasciatum": 344020,
    "Temnostoma vespiforme": 124162, "Sericomyia silentis": 70190, "Helophilus pendulus": 52486,
    "Myathropa florea": 70211, "Spilomyia diophthalma": 367154, "Volucella inanis": 363754,
}
HORNET_MIMICS = {"Volucella zonaria": 343983, "Milesia crabroniformis": 336139}
FLIES = {"Calliphora vicina": 119115, "Lucilia sericata": 128824, "Musca domestica": 120156,
         "Mesembrina meridiana": 333502}
WASPS = {"Vespula vulgaris": 127777, "Vespula germanica": 126155, "Dolichovespula media": 363952,
         "Dolichovespula saxonica": 129102}
HORNET = {"Vespa crabro": 54327}
K1 = {"Volucella bombylans": 61857}

ROLES = {**{k: "mimic" for k in MIMICS}, **{k: "hornet_mimic" for k in HORNET_MIMICS},
         **{k: "fly" for k in FLIES}, **{k: "wasp" for k in WASPS},
         **{k: "hornet" for k in HORNET}, **{k: "k1" for k in K1}}
PHOTO_TAXA = {**MIMICS, **HORNET_MIMICS, **FLIES, **WASPS, **HORNET, **K1}

# Count-only taxa (all research-grade observations, any licence).
INSECTA = 47158
BOMBUS_RED = [57619]                      # B. lapidarius
BOMBUS_WHITE = [57516, 1092510, 121989]    # B. terrestris, B. lucorum complex, B. hortorum


def cell_of(lat, lon):
    return (np.floor(np.asarray(lat) / CELL_DEG).astype(int) * 1000
            + np.floor(np.asarray(lon) / CELL_DEG).astype(int))


def decode(c):
    """Cell id -> (lat index, lon index). Ids are lat_idx*1000 + lon_idx with lon_idx in [-500, 500)."""
    c = int(c)
    lat_idx = int(np.round(c / 1000))
    lon_idx = c - lat_idx * 1000
    return lat_idx, lon_idx


def bounds(c):
    a, b = decode(c)
    return a * CELL_DEG, b * CELL_DEG, (a + 1) * CELL_DEG, (b + 1) * CELL_DEG


def step_obs():
    for name, tid in PHOTO_TAXA.items():
        f = RAW / f"obs_{tid}.parquet"
        if f.exists():
            continue
        t = time.time()
        d = fetch_observations(tid)
        d["species"] = name
        d["role"] = ROLES[name]
        d.to_parquet(f)
        print(f"{name}: {len(d)} obs, {time.time() - t:.0f}s", flush=True)


def load_obs():
    d = pd.concat([pd.read_parquet(f) for f in sorted(RAW.glob("obs_*.parquet"))], ignore_index=True)
    d = d.dropna(subset=["lat", "lon"])
    d["cell"] = cell_of(d.lat, d.lon)
    d["month"] = pd.to_datetime(d.observed_on, errors="coerce").dt.month
    return d


def step_sample():
    d = load_obs()
    rng = np.random.default_rng(SEED)
    d = d.sample(frac=1.0, random_state=SEED)
    d = d.groupby(["species", "cell", "user_id"], sort=False).head(CAP_USER)
    d = d.groupby(["species", "cell"], sort=False).head(CAP_CELL)
    n = d.groupby(["species", "cell"]).obs_id.transform("size")
    d = d[(n >= MIN_SAMPLED) | d.role.isin(["wasp", "hornet", "fly"])]
    for role in ["wasp", "hornet"]:
        idx = d.index[d.role == role]
        if len(idx) > POOL_CAP:
            d = d.drop(pd.Index(idx).difference(d.loc[idx].sample(POOL_CAP, random_state=SEED).index))
    # fixed 50/50 split for probe training (wasps, hornet, flies only)
    d["train"] = False
    trainable = d.role.isin(["wasp", "hornet", "fly"])
    d.loc[trainable, "train"] = rng.random(trainable.sum()) < 0.5
    d = d.sort_values(["role", "species", "cell", "obs_id"]).reset_index(drop=True)
    d.to_parquet(DER / "sample.parquet")
    print(d.groupby("role").size().to_string())
    print("species-cells with >=10:", (d.groupby(["species", "cell"]).size() >= 10).sum())


def step_counts():
    d = load_obs()
    s = pd.read_parquet(DER / "sample.parquet")
    cells = sorted(set(s.cell))
    f = RAW / "cell_counts.jsonl"
    done = set()
    if f.exists():
        done = {json.loads(l)["cell"] for l in f.read_text().splitlines() if l.strip()}
    groups = {
        "insecta": [INSECTA],
        "yellowjacket": [61356, 52912],  # genera Vespula + Dolichovespula
        "hornet": list(HORNET.values()),
        "mimic": list(MIMICS.values()),
        "bombus_red": BOMBUS_RED,
        "bombus_white": BOMBUS_WHITE,
    }
    with f.open("a") as fh:
        for i, c in enumerate(cells):
            if c in done:
                continue
            s_, w_, n_, e_ = bounds(c)
            row = {"cell": int(c)}
            for g, ids in groups.items():
                row[g] = count({"taxon_id": ",".join(map(str, ids)), "quality_grade": "research",
                                "swlat": s_, "swlng": w_, "nelat": n_, "nelng": e_,
                                "place_id": 97391})
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if i % 25 == 0:
                print(f"counts {i}/{len(cells)}", flush=True)


def step_climate():
    s = pd.read_parquet(DER / "sample.parquet")
    pts = s.groupby("cell")[["lat", "lon"]].mean()
    f = RAW / "climate.jsonl"
    done = set()
    if f.exists():
        done = {json.loads(l)["cell"] for l in f.read_text().splitlines() if l.strip()}
    S = requests.Session()
    with f.open("a") as fh:
        for c, r in pts.iterrows():
            if int(c) in done:
                continue
            for k in range(6):
                try:
                    q = S.get("https://archive-api.open-meteo.com/v1/archive", timeout=120, params={
                        "latitude": round(r.lat, 3), "longitude": round(r.lon, 3),
                        "start_date": "2015-01-01", "end_date": "2024-12-31",
                        "daily": "temperature_2m_mean", "timezone": "UTC"})
                    if q.status_code == 200:
                        break
                except requests.RequestException:
                    pass
                time.sleep(20 * (k + 1))
            j = q.json()["daily"]
            t = pd.Series(j["temperature_2m_mean"], index=pd.to_datetime(j["time"]), dtype=float)
            fh.write(json.dumps({"cell": int(c), "lat": r.lat, "lon": r.lon,
                                 "t_jja": float(t[t.index.month.isin([6, 7, 8])].mean()),
                                 "t_ann": float(t.mean()),
                                 "t_spring": float(t[t.index.month.isin([3, 4, 5])].mean())}) + "\n")
            fh.flush()
            time.sleep(1.0)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in [("obs", step_obs), ("sample", step_sample), ("counts", step_counts),
                     ("climate", step_climate)]:
        if step in (name, "all"):
            fn()
