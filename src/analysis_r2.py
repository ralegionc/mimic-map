"""Round 2 analysis, as pre-registered in PREREGISTRATION_R2.md.

Steps: wasp probe (identical to round 1), pose probe, observation scores, G1 reliability,
then (only with --geo) K1-R2, K1-GB, H5, H6, H1-R2, control, sensitivity.
Run: python src/analysis_r2.py            # G1 only, no place-linked numbers
     python src/analysis_r2.py --geo      # everything
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import analysis as A
from collect import DER, ROOT
from r2_score import cell1, load_r2_embeddings

warnings.filterwarnings("ignore")
RES = ROOT / "results" / "round2"
RES.mkdir(parents=True, exist_ok=True)
SEED = 2026
MIGRANTS = ["Episyrphus balteatus", "Eupeodes corollae", "Scaeva pyrastri"]
RESIDENTS = ["Chrysotoxum festivum", "Chrysotoxum cautum", "Chrysotoxum bicinctum", "Xanthogramma pedissequum",
             "Xanthogramma citrofasciatum", "Temnostoma vespiforme", "Sericomyia silentis",
             "Spilomyia diophthalma", "Volucella inanis", "Dasysyrphus albostriatus"]
UNCLASSIFIED = ["Syrphus ribesii", "Syrphus torvus", "Eupeodes luniger", "Sphaerophoria scripta",
                "Helophilus pendulus", "Myathropa florea", "Didea fasciata"]


def fit_lr(X, y):
    return LogisticRegressionCV(Cs=10, cv=5, max_iter=5000).fit(X, y)


def round1_probes():
    """Refit the round 1 wasp probe and its mirror on exactly the round 1 training rows."""
    s, X = A.load()
    wasp, fly, train = (s.role == "wasp").values, (s.role == "fly").values, s.train.values
    main = fit_lr(X[train & (wasp | fly)], wasp[train & (wasp | fly)])
    mirror = fit_lr(X[~train & (wasp | fly)], wasp[~train & (wasp | fly)])
    fly_train = set(s.obs_id[train & fly])
    pl = pd.read_csv(ROOT / "data" / "labels" / "pose_labels.csv")
    pos = pd.Series(np.arange(len(s)), index=s.obs_id)
    pose = fit_lr(X[pos.loc[pl.obs_id].values], pl.good_view.values)
    return main, mirror, fly_train, pose


def observation_scores():
    main, mirror, fly_train, pose = round1_probes()
    smp = pd.read_parquet(DER / "r2_sample.parquet")
    ph = pd.read_parquet(DER / "r2_photos.parquet")
    pid, vec = load_r2_embeddings()
    keep = ~pd.Series(pid).duplicated().values
    pid, vec = pid[keep], vec[keep]
    v = pd.DataFrame({"photo_id": pid, "W_main": main.decision_function(vec),
                      "W_mirror": mirror.decision_function(vec), "p_good": pose.predict_proba(vec)[:, 1]})
    ph = ph.merge(v, on="photo_id", how="inner").merge(smp[["obs_id", "species", "role"]], on="obs_id")
    ph["W"] = np.where(ph.obs_id.isin(fly_train) & (ph.role == "fly"), ph.W_mirror, ph.W_main)
    ph.to_parquet(DER / "r2_photo_scores.parquet")

    def agg(g):
        good = g[g.p_good >= 0.5]
        if len(good):
            return pd.Series({"W": good.W.mean(), "k_good": len(good), "k": len(g)})
        return pd.Series({"W": g.loc[g.p_good.idxmax(), "W"], "k_good": 0, "k": len(g)})

    ob = ph.groupby("obs_id").apply(agg).reset_index()
    ob = smp.merge(ob, on="obs_id", how="inner")
    ob.to_parquet(DER / "r2_obs_scores.parquet")
    return ph, ob


def g1(ph, ob):
    good = ph[ph.p_good >= 0.5].sort_values(["obs_id", "k"])
    two = good.groupby("obs_id").head(2)
    two = two[two.groupby("obs_id").photo_id.transform("size") == 2].copy()
    two["j"] = two.groupby("obs_id").cumcount()
    w = two.pivot(index="obs_id", columns="j", values="W").dropna()
    w = w.join(ph.drop_duplicates("obs_id").set_index("obs_id")[["species", "role"]])
    w = w[w.role == "mimic"]
    for j in [0, 1]:
        w[f"r{j}"] = w[j] - w.groupby("species")[j].transform("mean")
    r1 = float(np.corrcoef(w.r0, w.r1)[0, 1])
    m = ob[ob.role == "mimic"]
    k_med = float(np.median(np.maximum(m.k_good, 1)))
    proj = k_med * r1 / (1 + (k_med - 1) * r1)
    # round 1 comparison: single first photo, same pairs
    first = ph[ph.k == 0].set_index("obs_id").W
    return {"n_pairs": int(len(w)), "r1_two_good_photos": r1, "median_good_photos": k_med,
            "projected_reliability": proj, "target_met": bool(proj >= 0.70),
            "share_obs_with_good_photo": float((m.k_good > 0).mean()),
            "mean_photos_per_obs": float(m.k.mean())}


# ---------------------------------------------------------------- place-linked

def model_frame(ob, cells, deg=1.0):
    c = cells[cells.deg == deg]
    d = ob.merge(c, on="cell", how="inner").dropna(subset=["month", "T", "share"])
    d["month"] = d.month.astype(int)
    d["gcell"] = d.cell.astype(str)
    n = d.groupby(["species", "cell"]).obs_id.transform("size")
    return d[(n >= 10) | (d.role == "k1")]


def standardise(d, cells, cols):
    sub = cells[cells.cell.isin(d.cell.unique()) & (cells.deg == 1.0)]
    d = d.copy()
    for c in cols:
        d[c] = (d[c] - sub[c].mean()) / sub[c].std()
    return d


def slope(d, x="share"):
    return A.ri_fit(d, f"W ~ {'C(species) + ' if d.species.nunique() > 1 else ''}C(month) + T + {x}").get(x, np.nan)


def k1(ob, cells, deg, region=None):
    v = ob[ob.role == "k1"].copy()
    if region:
        v = v[v.lat.between(region[0], region[1]) & v.lon.between(region[2], region[3])]
    v["cell"] = cell1(v.lat, v.lon, deg)
    # form probe on observation-mean embeddings
    ph = pd.read_parquet(DER / "r2_photos.parquet")
    pid, vec = load_r2_embeddings()
    pv = pd.Series(np.arange(len(pid)), index=pid)
    pv = pv[~pv.index.duplicated()]
    ph = ph[ph.obs_id.isin(v.obs_id) & ph.photo_id.isin(pv.index)]
    E = ph.assign(i=pv.loc[ph.photo_id].values).groupby("obs_id").i.apply(lambda ii: vec[list(ii)].mean(0))
    v = v[v.obs_id.isin(E.index)].reset_index(drop=True)
    lab = v.taxon.map({"Volucella bombylans bombylans": 1, "Volucella bombylans haemorrhoidalis": 1,
                       "Volucella bombylans plumata": 0})
    X = np.stack(E.loc[v.obs_id].values)
    L = lab.notna().values
    y = lab[L].astype(int).values
    pred = cross_val_predict(LogisticRegressionCV(Cs=10, cv=5, max_iter=5000), X[L], y,
                             cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    acc = float((pred == y).mean())
    m = fit_lr(X[L], y)
    v["red"] = m.predict(X)
    v.loc[L, "red"] = y
    g = v.groupby("cell").agg(n=("red", "size"), red=("red", "mean")).reset_index()
    g = g[g.n >= 10].merge(cells[cells.deg == deg][["cell", "bombus_lr", "block", "bombus_red", "bombus_white"]],
                           on="cell")
    fit = lambda d: smf.wls("red ~ bombus_lr", d, weights=d.n).fit().params["bombus_lr"]
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(1000):
        bl = g.block.unique()
        d = pd.concat([g[g.block == b] for b in rng.choice(bl, len(bl))])
        try:
            bs.append(fit(d))
        except Exception:
            pass
    lo, hi = A.ci(bs)
    out = {"deg": deg, "n_labelled": int(L.sum()), "cv_accuracy": acc, "n_cells": int(len(g)),
           "n_obs": int(g.n.sum()), "slope": float(fit(g)), "ci": [lo, hi], "pass": bool(acc >= 0.9 and lo > 0)}
    g.to_parquet(DER / f"r2_k1_cells_{str(deg).replace('.', 'p')}{'_gb' if region else ''}.parquet")
    return out


def geo(ob, n_boot):
    cells = pd.read_parquet(DER / "r2_cells.parquet")
    out = {}
    out["K1_R2"] = k1(ob, cells, 1.0)
    out["K1_GB"] = k1(ob, cells, 0.5, region=(49.8, 59.0, -8.0, 2.0))

    d = model_frame(ob, cells)
    mim = standardise(d[d.role == "mimic"], cells, ["share", "ratio", "T"])
    fl = standardise(d[d.role == "fly"], cells, ["share", "ratio", "T"])
    mc = cells[(cells.deg == 1.0) & cells.cell.isin(mim.cell)]
    out["corr_share_T"] = float(np.corrcoef(mc.share, mc["T"])[0, 1])
    res, mig, unc = mim[mim.species.isin(RESIDENTS)], mim[mim.species.isin(MIGRANTS)], mim[mim.species.isin(UNCLASSIFIED)]
    out["n"] = {k: {"obs": int(len(x)), "cells": int(x.cell.nunique()), "species": int(x.species.nunique())}
                for k, x in [("residents", res), ("migrants", mig), ("unclassified", unc), ("all", mim), ("flies", fl)]}

    both = pd.concat([res.assign(_g="r"), mig.assign(_g="m"), fl.assign(_g="f"), mim.assign(_g="a"),
                      pd.concat([mig, unc]).assign(_g="mu")], ignore_index=True)

    def stats(x):
        g = {k: x[x._g == k] for k in ["r", "m", "f", "a", "mu"]}
        return {k: slope(v) for k, v in g.items()}

    point = stats(both)
    draws = pd.DataFrame(A.boot(stats, both, n_boot))
    def ci_of(series):
        return [float(v) for v in A.ci(series)]
    out["H5_residents"] = {"slope": point["r"], "ci": ci_of(draws.r)}
    out["migrants"] = {"slope": point["m"], "ci": ci_of(draws.m)}
    out["H6_res_minus_mig"] = {"slope": point["r"] - point["m"], "ci": ci_of(draws.r - draws.m)}
    out["H1_R2_all"] = {"slope": point["a"], "ci": ci_of(draws.a)}
    out["control_flies"] = {"slope": point["f"], "ci": ci_of(draws.f)}
    out["res_minus_flies"] = {"slope": point["r"] - point["f"], "ci": ci_of(draws.r - draws.f)}
    out["sens_res_minus_mig_plus_unclassified"] = {"slope": point["r"] - point["mu"], "ci": ci_of(draws.r - draws.mu)}
    fl_ok = out["control_flies"]["ci"][0] <= 0 <= out["control_flies"]["ci"][1]
    out["H5_pass"] = bool(out["H5_residents"]["ci"][0] > 0 and fl_ok and out["res_minus_flies"]["ci"][0] > 0)
    out["H6_pass"] = bool(out["H6_res_minus_mig"]["ci"][0] > 0)
    out["H1_R2_pass"] = bool(out["H1_R2_all"]["ci"][0] > 0)
    out["uninformative"] = bool(not out["K1_R2"]["pass"] or abs(out["corr_share_T"]) > 0.7)
    sp = {}
    for s_, x in mim.groupby("species"):
        if x.cell.nunique() >= 15:
            sp[s_] = float(slope(x))
    out["per_species"] = sp
    mim.to_parquet(DER / "r2_analysis_mimic.parquet"); fl.to_parquet(DER / "r2_analysis_fly.parquet")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--geo", action="store_true")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    ph, ob = observation_scores()
    out = {"G1": g1(ph, ob)}
    print(json.dumps(out, indent=2), flush=True)
    if a.geo:
        out.update(geo(ob, a.boot))
        print(json.dumps({k: v for k, v in out.items() if k != "per_species"}, indent=2))
    (RES / ("results.json" if a.geo else "g1.json")).write_text(json.dumps(out, indent=2))
