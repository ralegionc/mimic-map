"""iNaturalist helpers: polite paging of research-grade observations with open-licence photos.

Photos are streamed from the iNaturalist open-data bucket, scored, and discarded.
Only observation metadata and derived numbers are stored on disk.
"""
from __future__ import annotations

import io
import time
from pathlib import Path

import pandas as pd
import requests

API = "https://api.inaturalist.org/v1"
EUROPE = 97391
OPEN_LICENCES = "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nd,cc-by-nc-sa,cc-by-nc-nd"
ROOT = Path(__file__).resolve().parents[1]

_S = requests.Session()
_S.headers["User-Agent"] = "mimic-map research script (non-commercial)"
_last = [0.0]


def _get(path: str, params: dict, pause: float = 1.0, tries: int = 6) -> dict:
    for k in range(tries):
        wait = pause - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            r = _S.get(f"{API}/{path}", params=params, timeout=60)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(5 * (k + 1))
                continue
            r.raise_for_status()
        except requests.RequestException:
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"iNat request failed: {path} {params}")


def count(params: dict) -> int:
    p = dict(params, per_page=0)
    return int(_get("observations", p)["total_results"])


def fetch_observations(taxon_id: int, place_id: int = EUROPE, limit: int | None = None,
                       extra: dict | None = None) -> pd.DataFrame:
    """All research-grade observations with an open-licence photo, one row per observation
    (first photo only, which is the observer's chosen lead image)."""
    rows, id_above = [], 0
    while True:
        params = {"taxon_id": taxon_id, "place_id": place_id, "quality_grade": "research",
                  "photo_license": OPEN_LICENCES, "per_page": 200, "order_by": "id",
                  "order": "asc", "id_above": id_above, "geoprivacy": "open",
                  "only_id": "false"}
        if extra:
            params.update(extra)
        res = _get("observations", params)["results"]
        if not res:
            break
        for o in res:
            id_above = max(id_above, o["id"])
            ph = [p for p in o.get("photos", []) if p.get("license_code")]
            if not ph or not o.get("geojson"):
                continue
            lon, lat = o["geojson"]["coordinates"]
            p = ph[0]
            rows.append({
                "obs_id": o["id"], "taxon_id": o["taxon"]["id"], "taxon": o["taxon"]["name"],
                "lat": lat, "lon": lon, "observed_on": o.get("observed_on"),
                "user_id": o["user"]["id"], "photo_id": p["id"],
                "photo_url": p["url"].replace("square", "medium"),
                "licence": p["license_code"], "attribution": p.get("attribution", ""),
                "accuracy_m": o.get("positional_accuracy"),
            })
        if limit and len(rows) >= limit:
            break
        if len(res) < 200:
            break
    return pd.DataFrame(rows)


def load_photo(url: str, tries: int = 4):
    from PIL import Image
    for k in range(tries):
        try:
            r = _S.get(url, timeout=60)
            if r.status_code == 200 and r.content[:2] in (b"\xff\xd8", b"\x89P"):
                return Image.open(io.BytesIO(r.content)).convert("RGB")
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 * (k + 1))
    return None
