"""Pre-registered analysis: probes, known-answer checks K1-K3, hypotheses H1-H4.

Run: python src/analysis.py [--boot N]
Writes results/results.json and tables in data/derived/.
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from joblib import Parallel, delayed
from scipy.stats import binomtest, spearmanr
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict, StratifiedKFold

from collect import DER, RAW, ROOT, decode, CELL_DEG

warnings.filterwarnings("ignore")
import os
DRY = os.environ.get("MIMIC_DRYRUN") == "1"   # scramble photo locations to test code blind
RES = ROOT / ("results_dryrun" if DRY else "results")
RES.mkdir(exist_ok=True)
SUF = "_dryrun" if DRY else ""
BLOCK_DEG = 6.0
MIN_N = 10
SEED = 2026


# ---------------------------------------------------------------- data

def load():
    from score import load_embeddings
    s = pd.read_parquet(DER / "sample.parquet")
    ids, vec = load_embeddings()
    pos = pd.Series(np.arange(len(ids)), index=ids)
    s = s[s.obs_id.isin(pos.index)].copy()
    X = vec[pos.loc[s.obs_id].values]
    s = s.reset_index(drop=True)
    if DRY:
        rng = np.random.default_rng(99)
        for r in s.role.unique():
            i = s.index[s.role == r]
            s.loc[i, "cell"] = rng.permutation(s.loc[i, "cell"].values)
    return s, X


def cell_table() -> pd.DataFrame:
    c = pd.read_json(RAW / "cell_counts.jsonl", lines=True)
    k = pd.read_json(RAW / "climate.jsonl", lines=True)[["cell", "t_jja", "t_ann"]]
    c = c.merge(k, on="cell", how="left")
    c["T"] = c.t_jja
    c["share"] = np.log((c.yellowjacket + 0.5) / (c.insecta + 0.5))
    c["ratio"] = np.log((c.mimic + 0.5) / (c.yellowjacket + 0.5))
    c["hornet_share"] = np.log((c.hornet + 0.5) / (c.insecta + 0.5))
    c["bombus_lr"] = np.log((c.bombus_red + 0.5) / (c.bombus_white + 0.5))
    ab = np.array([decode(x) for x in c.cell])
    c["lat_c"] = (ab[:, 0] + 0.5) * CELL_DEG
    c["lon_c"] = (ab[:, 1] + 0.5) * CELL_DEG
    c["block"] = (np.floor(c.lat_c / BLOCK_DEG).astype(int) * 1000
                  + np.floor(c.lon_c / BLOCK_DEG).astype(int))
    return c


# ---------------------------------------------------------------- probes

def probe(X, pos_mask, neg_mask, train):
    tr = train & (pos_mask | neg_mask)
    m = LogisticRegressionCV(Cs=10, cv=5, max_iter=5000).fit(X[tr], pos_mask[tr])
    te = (~train) & (pos_mask | neg_mask)
    auc = roc_auc_score(pos_mask[te], m.decision_function(X[te]))
    return m.decision_function(X), float(auc), float(m.C_[0])


# ---------------------------------------------------------------- models

def mixed(df, y, x, extra="", species=True):
    rhs = (["C(species)"] if species and df.species.nunique() > 1 else []) + ["C(month)", "T"] + [x]
    f = f"{y} ~ " + " + ".join(rhs) + extra
    return ri_fit(df, f)


def ri_fit(df, formula, group="gcell", return_lambda=False):
    """Exact REML fit of a random-intercept model: y = Xb + u[group] + e.

    For one random intercept the likelihood depends on a single number,
    lam = var(u) / var(e), so it is profiled by a bounded 1-D search instead of
    statsmodels' general optimiser (which collapsed var(u) to 0 and returned wild
    slopes on many bootstrap resamples). Given lam, b is ordinary least squares on
    partially demeaned data: v_ij - theta_i * mean_i(v), theta_i = 1 - 1/sqrt(1 + n_i lam).
    """
    import patsy
    from scipy.optimize import minimize_scalar
    yv, Xd = patsy.dmatrices(formula, df, return_type="dataframe")
    X, yv = Xd.values, yv.values[:, 0]
    keep = np.linalg.matrix_rank(X) == X.shape[1]
    if not keep:  # drop exactly collinear columns (a level absent from a resample)
        q, r_ = np.linalg.qr(X)
        ok = np.abs(np.diag(r_)) > 1e-8 * np.abs(np.diag(r_)).max()
        X, cols = X[:, ok], Xd.columns[ok]
    else:
        cols = Xd.columns
    g = pd.factorize(df[group].values)[0]
    n_i = np.bincount(g).astype(float)
    N, p = X.shape
    Xbar = np.vstack([np.bincount(g, X[:, j]) for j in range(p)]).T / n_i[:, None]
    ybar = np.bincount(g, yv) / n_i

    def solve(lam):
        th = 1 - 1 / np.sqrt(1 + n_i * lam)
        Xs = X - (th[:, None] * Xbar)[g]
        ys = yv - (th * ybar)[g]
        b, *_ = np.linalg.lstsq(Xs, ys, rcond=None)
        rss = float(((ys - Xs @ b) ** 2).sum())
        _, logdet = np.linalg.slogdet(Xs.T @ Xs)
        nll = 0.5 * ((N - p) * np.log(rss / (N - p)) + np.log1p(n_i * lam).sum() + logdet)
        return nll, b

    opt = minimize_scalar(lambda t: solve(np.exp(t))[0], bounds=(-14, 4), method="bounded",
                          options={"xatol": 1e-4})
    lam = float(np.exp(opt.x))
    if solve(0.0)[0] <= opt.fun:
        lam = 0.0
    b = pd.Series(solve(lam)[1], index=cols)
    return (b, lam) if return_lambda else b


def standardise(df, cells, cols):
    sub = cells[cells.cell.isin(df.cell.unique())]
    out = df.copy()
    for c in cols:
        mu, sd = sub[c].mean(), sub[c].std()
        out[c] = (out[c] - mu) / sd
    return out


def block_draw(df, rng):
    blocks = df.block.unique()
    pick = rng.choice(blocks, size=len(blocks), replace=True)
    parts = []
    for j, b in enumerate(pick):
        p = df[df.block == b].copy()
        p["gcell"] = p["gcell"].astype(str) + f"_{j}"
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


def boot(fn, df, n, seed=SEED):
    seeds = np.random.SeedSequence(seed).spawn(n)
    return Parallel(n_jobs=12, verbose=2)(delayed(fn)(block_draw(df, np.random.default_rng(s))) for s in seeds)


def ci(vals):
    v = np.asarray([x for x in vals if np.isfinite(x)])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


# ---------------------------------------------------------------- main

def main(n_boot: int):
    s, X = load()
    cells = cell_table()
    out = {"n_photos": int(len(s))}

    # probes
    train = s.train.values
    wasp, fly, hornet = (s.role == "wasp").values, (s.role == "fly").values, (s.role == "hornet").values
    s["W"], out["auc_wasp"], out["C_wasp"] = probe(X, wasp, fly, train)
    s["H"], out["auc_hornet"], out["C_hornet"] = probe(X, hornet, fly, train)
    # Cross-fit: a mirror probe trained on the held-out half scores the training-half flies,
    # so every plain fly has an out-of-sample W for the control (mimics keep the main probe).
    w_mirror, out["auc_wasp_mirror"], _ = probe(X, wasp, fly, ~train & (wasp | fly))
    s.loc[train & fly, "W"] = w_mirror[train & fly]
    s.drop(columns=[]).to_parquet(DER / f"scored{SUF}.parquet")
    out["species_mean_W"] = (s[~s.train].groupby("species").W.mean().sort_values().round(3).to_dict())

    s = s.merge(cells, on="cell", how="left")
    s["T"] = s.t_jja
    s["gcell"] = s.cell.astype(str)
    s = s.dropna(subset=["month", "T", "share"])
    s["month"] = s.month.astype(int)

    def eligible(d):
        n = d.groupby(["species", "cell"]).obs_id.transform("size")
        return d[n >= MIN_N]

    mim = standardise(eligible(s[s.role == "mimic"]), cells, ["share", "ratio", "T"])
    fl = standardise(eligible(s[s.role == "fly"]), cells, ["share", "ratio", "T"])
    hm = standardise(eligible(s[s.role == "hornet_mimic"]), cells, ["hornet_share", "T"])
    mc = cells[cells.cell.isin(mim.cell)]
    out["n_mimic_photos"], out["n_mimic_cells"] = int(len(mim)), int(mim.cell.nunique())
    out["n_mimic_species_cells"] = int(mim.groupby(["species", "cell"]).ngroups)
    out["n_fly_photos"], out["n_fly_cells"] = int(len(fl)), int(fl.cell.nunique())
    out["corr_share_T"] = float(np.corrcoef(mc.share, mc.t_jja)[0, 1])
    out["corr_ratio_T"] = float(np.corrcoef(mc.ratio, mc.t_jja)[0, 1])
    out["uninformative_collinear"] = bool(abs(out["corr_share_T"]) > 0.7)

    # H1 + control + K3, paired draws
    def h1(d_m, d_f):
        a = mixed(d_m, "W", "share")
        b = mixed(d_f, "W", "share")
        return a.get("share", np.nan), b.get("share", np.nan), a.get("T", np.nan)

    pm, pf, pt = h1(mim, fl)
    both = pd.concat([mim.assign(_g="m"), fl.assign(_g="f")], ignore_index=True)

    def h1_boot(d):
        return h1(d[d._g == "m"], d[d._g == "f"])

    bs = boot(h1_boot, both, n_boot)
    bm, bf, bt = map(np.array, zip(*bs))
    out["H1"] = {"slope": float(pm), "ci": ci(bm)}
    out["H1_control_fly"] = {"slope": float(pf), "ci": ci(bf)}
    out["H1_diff"] = {"slope": float(pm - pf), "ci": ci(bm - bf)}
    out["K3_T"] = {"slope": float(pt), "ci": ci(bt)}
    out["H1_pass"] = bool(out["H1"]["ci"][0] > 0 and out["H1_control_fly"]["ci"][0] <= 0 <= out["H1_control_fly"]["ci"][1]
                          and out["H1_diff"]["ci"][0] > 0)
    out["K3_pass"] = bool(out["K3_T"]["ci"][0] > 0)

    # H2
    p2 = mixed(mim, "W", "ratio").get("ratio", np.nan)
    b2 = boot(lambda d: mixed(d, "W", "ratio").get("ratio", np.nan), mim, n_boot)
    out["H2"] = {"slope": float(p2), "ci": ci(b2)}
    out["H2_pass"] = bool(out["H2"]["ci"][1] < 0)

    # H3: per-species slopes
    ncell = mim.groupby("species").cell.nunique()
    keep = ncell[ncell >= 15].index
    d3 = mim[mim.species.isin(keep)]
    r3 = mixed(d3, "W", "0", extra=" + C(species):share")
    sl = {k.split("[")[1].split("]")[0].replace("T.", ""): float(v) for k, v in r3.items() if ":share" in k}
    npos = sum(v > 0 for v in sl.values())
    out["H3"] = {"slopes": sl, "n_species": len(sl), "n_positive": int(npos),
                 "p_sign": float(binomtest(npos, len(sl), 0.5, alternative="greater").pvalue)}
    out["H3_pass"] = bool(out["H3"]["p_sign"] < 0.05 and npos > len(sl) / 2)

    # H4: hornets
    p4 = mixed(hm, "H", "hornet_share").get("hornet_share", np.nan)
    b4 = boot(lambda d: mixed(d, "H", "hornet_share").get("hornet_share", np.nan), hm, n_boot)
    out["H4"] = {"slope": float(p4), "ci": ci(b4), "n_photos": int(len(hm)), "n_cells": int(hm.cell.nunique())}
    out["H4_pass"] = bool(out["H4"]["ci"][0] > 0)

    out["K1"] = k1(s, X, cells, n_boot)
    out["K2"] = k2(out["species_mean_W"])

    # tables for figures
    mim.to_parquet(DER / f"analysis_mimic{SUF}.parquet")
    fl.to_parquet(DER / f"analysis_fly{SUF}.parquet")
    cells.to_parquet(DER / "cells.parquet")
    (RES / "results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "species_mean_W"}, indent=2))


def k1(s_all, X, cells, n_boot):
    from score import load_embeddings
    sc = pd.read_parquet(DER / "sample.parquet")
    v = sc[sc.role == "k1"].copy()
    ids, vec = load_embeddings()
    pos = pd.Series(np.arange(len(ids)), index=ids)
    v = v[v.obs_id.isin(pos.index)].reset_index(drop=True)
    if DRY:
        v["cell"] = np.random.default_rng(99).permutation(v.cell.values)
    Xv = vec[pos.loc[v.obs_id].values]
    lab = v.taxon.map({"Volucella bombylans bombylans": 1, "Volucella bombylans haemorrhoidalis": 1,
                       "Volucella bombylans plumata": 0})
    L = lab.notna().values
    y = lab[L].astype(int).values
    m = LogisticRegressionCV(Cs=10, cv=5, max_iter=5000)
    pred = cross_val_predict(m, Xv[L], y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    acc = float((pred == y).mean())
    m.fit(Xv[L], y)
    v["red"] = m.predict(Xv)
    v.loc[L, "red"] = y
    res = {"n_labelled": int(L.sum()), "n_red_labelled": int(y.sum()), "cv_accuracy": acc,
           "classifier_ok": acc >= 0.9}
    g = v.groupby("cell").agg(n=("red", "size"), red=("red", "mean")).reset_index()
    g = g[g.n >= MIN_N].merge(cells[["cell", "bombus_lr", "block", "bombus_red", "bombus_white"]], on="cell")
    g.to_parquet(DER / f"k1_cells{SUF}.parquet")

    def fit(d):
        return smf.wls("red ~ bombus_lr", d, weights=d.n).fit().params["bombus_lr"]

    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(n_boot):
        bl = g.block.unique()
        d = pd.concat([g[g.block == b] for b in rng.choice(bl, len(bl))])
        try:
            bs.append(fit(d))
        except Exception:
            pass
    res.update({"n_cells": int(len(g)), "slope": float(fit(g)), "ci": ci(bs),
                "spearman": float(spearmanr(g.red, g.bombus_lr).statistic)})
    res["pass"] = bool(res["classifier_ok"] and res["ci"][0] > 0)
    return res


def k2(species_mean):
    f = ROOT / "data" / "labels" / "leavey2021_similarity.csv"
    if not f.exists():
        return {"status": "skipped: Leavey et al. 2021 per-species scores not available"}
    L = pd.read_csv(f)
    m = pd.DataFrame({"species": list(species_mean), "W": list(species_mean.values())}).merge(L, on="species")
    r = spearmanr(m.W, m.similarity, alternative="greater")
    return {"n_species": int(len(m)), "rho": float(r.statistic), "p": float(r.pvalue),
            "pass": bool(r.pvalue < 0.05 and r.statistic > 0), "pairs": m.round(3).to_dict("records")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    main(ap.parse_args().boot)
