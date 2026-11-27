"""Round 2 data: every open-licence photo per observation, and raw records for 1-degree counts.

Writes data/raw/r2/obs_<taxon>.parquet. Photo taxa keep all photos (JSON list in `photos`).
Count taxa (wasps, bumblebees) keep one row per research-grade record with any licence.
Resumable: existing files are skipped.

Run: python src/r2_fetch.py
"""
from __future__ import annotations

import json
import time

import pandas as pd

from collect import FLIES, K1, MIMICS, RAW
from inat import EUROPE, OPEN_LICENCES, _get

R2 = RAW / "r2"
R2.mkdir(parents=True, exist_ok=True)

COUNT_TAXA = {
    "yellowjacket": [61356, 52912],                      # genera Vespula, Dolichovespula
    "bombus_red": [57619, 124910, 53524],                # B. lapidarius, B. pratorum, B. ruderarius
    "bombus_white": [57516, 1092510, 121989],            # B. terrestris, B. lucorum complex, B. hortorum
}


def fetch(taxon_ids, photos: bool):
    rows, id_above = [], 0
    while True:
        p = {"taxon_id": ",".join(map(str, taxon_ids)), "place_id": EUROPE, "quality_grade": "research",
             "per_page": 200, "order_by": "id", "order": "asc", "id_above": id_above}
        if photos:
            p["photo_license"] = OPEN_LICENCES
        res = _get("observations", p)["results"]
        if not res:
            break
        for o in res:
            id_above = max(id_above, o["id"])
            if not o.get("geojson"):
                continue
            lon, lat = o["geojson"]["coordinates"]
            row = {"obs_id": o["id"], "taxon_id": o["taxon"]["id"], "taxon": o["taxon"]["name"],
                   "lat": lat, "lon": lon, "observed_on": o.get("observed_on"), "user_id": o["user"]["id"]}
            if photos:
                ph = [{"id": x["id"], "url": x["url"].replace("square", "medium"), "lic": x["license_code"],
                       "attr": x.get("attribution", "")} for x in o.get("photos", []) if x.get("license_code")]
                if not ph:
                    continue
                row["photos"] = json.dumps(ph)
                row["n_photos"] = len(ph)
            rows.append(row)
        if len(res) < 200:
            break
    return pd.DataFrame(rows)


def check_ids():
    for name in ["Bombus pratorum", "Bombus ruderarius"]:
        t = _get("taxa", {"q": name, "rank": "species", "per_page": 1})["results"][0]
        print(name, t["id"], t["name"])
        assert t["name"] == name


def main():
    check_ids()
    jobs = [(f"obs_{tid}", [tid], True, name) for name, tid in {**MIMICS, **FLIES, **K1}.items()]
    jobs += [(f"count_{k}", v, False, k) for k, v in COUNT_TAXA.items()]
    for fname, ids, photos, label in jobs:
        f = R2 / f"{fname}.parquet"
        if f.exists():
            continue
        t = time.time()
        d = fetch(ids, photos)
        d["label"] = label
        d.to_parquet(f)
        extra = f", mean photos {d.n_photos.mean():.2f}" if photos and len(d) else ""
        print(f"{label}: {len(d)} rows{extra}, {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
