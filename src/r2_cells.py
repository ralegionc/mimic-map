"""Round 2 square table at 1 degree (plus 0.5 degree in Britain for K1-GB).

Insect totals from the iNaturalist count API, summer temperature from Open-Meteo,
wasp and bumblebee counts binned from downloaded records. Resumable jsonl caches.
Run: python src/r2_cells.py
"""
import json
import time

import numpy as np
import pandas as pd
import requests

from collect import DER, RAW
from inat import EUROPE, count
from r2_score import cell1

R2 = RAW / "r2"
GB = (49.8, 59.0, -8.0, 2.0)


def bounds(c, deg):
    a = int(np.round(c / 1000)); b = c - a * 1000
    return a * deg, b * deg, (a + 1) * deg, (b + 1) * deg


def squares():
    s = pd.read_parquet(DER / "r2_sample.parquet")
    out = [(int(c), 1.0) for c in sorted(s.cell.unique())]
    k = s[(s.role == "k1") & s.lat.between(GB[0], GB[1]) & s.lon.between(GB[2], GB[3])]
    out += [(int(c), 0.5) for c in sorted(set(cell1(k.lat, k.lon, 0.5)))]
    pts = {}
    for (c, deg) in out:
        sub = s if deg == 1.0 else k
        cc = cell1(sub.lat, sub.lon, deg)
        m = sub[cc == c]
        pts[(c, deg)] = (float(m.lat.mean()), float(m.lon.mean()))
    return out, pts


def insect_counts(out):
    f = R2 / "insecta.jsonl"
    done = {(r["cell"], r["deg"]) for r in map(json.loads, f.read_text().splitlines())} if f.exists() else set()
    with f.open("a") as fh:
        for i, (c, deg) in enumerate(out):
            if (c, deg) in done:
                continue
            s_, w, n, e = bounds(c, deg)
            v = count({"taxon_id": 47158, "quality_grade": "research", "place_id": EUROPE,
                       "swlat": s_, "swlng": w, "nelat": n, "nelng": e})
            fh.write(json.dumps({"cell": c, "deg": deg, "insecta": v}) + "\n"); fh.flush()
            if i % 100 == 0:
                print(f"insecta {i}/{len(out)}", flush=True)


def climate(out, pts):
    f = R2 / "climate.jsonl"
    done = {(r["cell"], r["deg"]) for r in map(json.loads, f.read_text().splitlines())} if f.exists() else set()
    S = requests.Session()
    with f.open("a") as fh:
        for i, (c, deg) in enumerate(out):
            if (c, deg) in done:
                continue
            lat, lon = pts[(c, deg)]
            for k in range(8):
                try:
                    q = S.get("https://archive-api.open-meteo.com/v1/archive", timeout=120, params={
                        "latitude": round(lat, 3), "longitude": round(lon, 3), "start_date": "2015-01-01",
                        "end_date": "2024-12-31", "daily": "temperature_2m_mean", "timezone": "UTC"})
                    if q.status_code == 200:
                        break
                except requests.RequestException:
                    pass
                time.sleep(30 * (k + 1))
            try:
                js = q.json()
            except Exception:
                js = {}
            while "daily" not in js:            # daily quota hit: wait for the reset, then retry
                print("open-meteo:", js.get("reason"), "- waiting 30 min", flush=True)
                time.sleep(1800)
                try:
                    q = S.get("https://archive-api.open-meteo.com/v1/archive", timeout=120, params={
                        "latitude": round(lat, 3), "longitude": round(lon, 3), "start_date": "2015-01-01",
                        "end_date": "2024-12-31", "daily": "temperature_2m_mean", "timezone": "UTC"})
                    js = q.json() if q.status_code in (200, 429, 400) else {}
                except (requests.RequestException, ValueError):
                    js = {}
            j = js["daily"]
            t = pd.Series(j["temperature_2m_mean"], index=pd.to_datetime(j["time"]), dtype=float)
            fh.write(json.dumps({"cell": c, "deg": deg, "t_jja": float(t[t.index.month.isin([6, 7, 8])].mean())}) + "\n")
            fh.flush()
            if i % 100 == 0:
                print(f"climate {i}/{len(out)}", flush=True)
            time.sleep(0.8)


def table():
    out, pts = squares()
    rows = []
    for (c, deg) in out:
        rows.append({"cell": c, "deg": deg, "lat_m": pts[(c, deg)][0], "lon_m": pts[(c, deg)][1]})
    t = pd.DataFrame(rows)
    ins = pd.read_json(R2 / "insecta.jsonl", lines=True).astype({"deg": float})
    cl = pd.read_json(R2 / "climate.jsonl", lines=True).astype({"deg": float})
    t = t.merge(ins, on=["cell", "deg"], how="left").merge(cl, on=["cell", "deg"], how="left")
    for lab in ["yellowjacket", "bombus_red", "bombus_white"]:
        r = pd.read_parquet(R2 / f"count_{lab}.parquet")
        for deg in [1.0, 0.5]:
            n = pd.Series(cell1(r.lat, r.lon, deg)).value_counts()
            m = t.deg == deg
            t.loc[m, lab] = t.loc[m, "cell"].map(n).fillna(0).values
    mimic = pd.read_parquet(DER / "r2_sample.parquet")
    allm = pd.concat([pd.read_parquet(f) for f in R2.glob("obs_*.parquet")])
    from collect import MIMICS
    allm = allm[allm.label.isin(MIMICS)]
    n = pd.Series(cell1(allm.lat, allm.lon, 1.0)).value_counts()
    t.loc[t.deg == 1.0, "mimic"] = t.loc[t.deg == 1.0, "cell"].map(n).fillna(0).values
    t["share"] = np.log((t.yellowjacket + 0.5) / (t.insecta + 0.5))
    t["ratio"] = np.log((t.mimic + 0.5) / (t.yellowjacket + 0.5))
    t["bombus_lr"] = np.log((t.bombus_red + 0.5) / (t.bombus_white + 0.5))
    t["T"] = t.t_jja
    ab = np.array([(int(np.round(c / 1000)), c - int(np.round(c / 1000)) * 1000) for c in t.cell])
    t["lat_c"] = (ab[:, 0] + 0.5) * t.deg
    t["lon_c"] = (ab[:, 1] + 0.5) * t.deg
    t["block"] = np.floor(t.lat_c / 6).astype(int) * 1000 + np.floor(t.lon_c / 6).astype(int)
    t.to_parquet(DER / "r2_cells.parquet")
    print(t.groupby("deg").size().to_string(), "\nmissing insecta:", t.insecta.isna().sum(), "missing T:", t.t_jja.isna().sum())


if __name__ == "__main__":
    out, pts = squares()
    print(len(out), "squares", flush=True)
    import threading
    insect_counts(out)
    climate(out, pts)
    table()
