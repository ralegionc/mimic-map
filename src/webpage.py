"""Build docs/data.js for the interactive map in docs/index.html. Run after analysis.py."""
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from shapely.geometry import box

import os
from collect import DER, RAW, ROOT, bounds
DRY = os.environ.get("MIMIC_DRYRUN") == "1"
SUF = "_dryrun" if DRY else ""

DOCS = ROOT / ("docs_dryrun" if DRY else "docs")
DOCS.mkdir(exist_ok=True)


def main():
    res = json.loads((ROOT / ("results_dryrun" if DRY else "results") / "results.json").read_text())
    mim = pd.read_parquet(DER / f"analysis_mimic{SUF}.parquet")
    cells = pd.read_parquet(DER / "cells.parquet")
    r = smf.ols("W ~ C(species) + C(month)", mim).fit()
    mim = mim.assign(res=r.resid)
    adj = mim.groupby("cell").agg(adj=("res", "mean"), n=("res", "size")).reset_index()
    per = (mim.groupby(["cell", "species"]).agg(m=("res", "mean"), k=("res", "size")).reset_index())
    sp = sorted(mim.species.unique())
    spi = {s: i for i, s in enumerate(sp)}
    k1 = pd.read_parquet(DER / f"k1_cells{SUF}.parquet")[["cell", "red", "n"]].rename(columns={"n": "k1n"})
    c = adj.merge(cells, on="cell", how="left").merge(k1, on="cell", how="left")
    out = []
    for _, row in c.iterrows():
        s, w, n, e = bounds(row.cell)
        pr = per[per.cell == row.cell]
        out.append({
            "b": [w, s, e, n], "adj": round(float(row.adj), 3), "n": int(row.n),
            "share": round(float(row.yellowjacket / max(row.insecta, 1) * 1000), 2),
            "wasp": int(row.yellowjacket), "ins": int(row.insecta), "t": round(float(row.t_jja), 1),
            "red": None if pd.isna(row.red) else round(float(row.red), 2),
            "brs": round(float(row.bombus_red / max(row.bombus_red + row.bombus_white, 1)), 2),
            "sp": {str(spi[x.species]): [round(float(x.m), 2), int(x.k)] for x in pr.itertuples()},
        })
    land = gpd.read_file("zip://" + str(RAW / "ne_50m_land.zip"))
    land = gpd.clip(land, box(-13, 33, 43, 72)).explode(index_parts=False)
    land = land[land.to_crs("EPSG:3035").area > 2e8]
    land["geometry"] = land.geometry.simplify(0.03)
    gj = json.loads(land[["geometry"]].to_json())
    for f in gj["features"]:
        f["properties"] = {}
    keep = {k: res[k] for k in ["H1", "H1_control_fly", "H1_diff", "H2", "H4", "K3_T", "K1", "H3",
                                "H1_pass", "H2_pass", "H3_pass", "H4_pass", "K3_pass", "corr_share_T",
                                "n_mimic_photos", "n_mimic_cells", "auc_wasp"]}
    keep["K1"] = {k: res["K1"][k] for k in ["slope", "ci", "pass", "cv_accuracy", "n_cells"]}
    js = "window.MIMIC = " + json.dumps({"cells": out, "species": sp, "land": gj, "res": keep},
                                        separators=(",", ":")) + ";"
    (DOCS / "data.js").write_text(js, encoding="utf-8")
    print("data.js", round(len(js) / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
