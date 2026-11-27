"""Exploratory diagnostics, run AFTER the pre-registered results were seen. Not tests of the hypotheses.

They answer one question: is the null because the score cannot see individual hoverflies,
or because there is no geography to see?

1. repeat   - score a second photo of the same observation; how well do the two scores agree?
2. variance - how much of the score is species, month, cell, and leftover?
3. season   - does the score move with month within a species (a real within-species signal)?

Run: python src/explore.py
"""
import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import analysis as A
from collect import DER, ROOT
from embed import centre_crop, embed_images
from inat import _get, load_photo

OUT = ROOT / "results" / "exploratory.json"
N_REPEAT, SEED = 700, 2026


def repeatability(s, X):
    train = s.train.values
    wasp, fly = (s.role == "wasp").values, (s.role == "fly").values
    from sklearn.linear_model import LogisticRegressionCV
    tr = train & (wasp | fly)
    m = LogisticRegressionCV(Cs=10, cv=5, max_iter=5000).fit(X[tr], wasp[tr])
    s = s.assign(W=m.decision_function(X))
    cache = DER / "repeat.parquet"
    if not cache.exists():
        pick = s[s.role == "mimic"].sample(4000, random_state=SEED)
        rows = []
        for st in range(0, len(pick), 200):
            ids = pick.obs_id.iloc[st:st + 200].tolist()
            res = _get("observations", {"id": ",".join(map(str, ids)), "per_page": 200})["results"]
            for o in res:
                ph = [p for p in o.get("photos", []) if p.get("license_code")]
                if len(ph) >= 2:
                    rows.append({"obs_id": o["id"], "url2": ph[1]["url"].replace("square", "medium")})
            if len(rows) >= N_REPEAT:
                break
        r = pd.DataFrame(rows).head(N_REPEAT)
        vec, ok = [], []
        for st in range(0, len(r), 32):
            ims = [load_photo(u) for u in r.url2.iloc[st:st + 32]]
            good = [(i, centre_crop(im)) for i, im in zip(r.obs_id.iloc[st:st + 32], ims) if im is not None]
            if good:
                vec.append(embed_images([im for _, im in good])); ok += [i for i, _ in good]
        r = pd.DataFrame({"obs_id": ok, "W2": m.decision_function(np.concatenate(vec))})
        r.to_parquet(cache)
    r = pd.read_parquet(cache).merge(s[["obs_id", "species", "W"]], on="obs_id")
    r["W_res"] = r.W - r.groupby("species").W.transform("mean")
    r["W2_res"] = r.W2 - r.groupby("species").W2.transform("mean")
    return {"n": int(len(r)), "r_raw": float(np.corrcoef(r.W, r.W2)[0, 1]),
            "r_within_species": float(np.corrcoef(r.W_res, r.W2_res)[0, 1])}


def variance(mim):
    tot = mim.W.var()
    sp = smf.ols("W ~ C(species)", mim).fit()
    spm = smf.ols("W ~ C(species) + C(month)", mim).fit()
    _, lam = A.ri_fit(mim, "W ~ C(species) + C(month)", return_lambda=True)
    resid = spm.resid.var()
    cell = resid * lam / (1 + lam)
    return {"total_var": float(tot), "species_share": float(sp.rsquared),
            "month_share": float(spm.rsquared - sp.rsquared),
            "cell_share": float(cell / tot), "leftover_share": float((resid - cell) / tot),
            "cell_sd": float(np.sqrt(cell)), "within_sd": float(np.sqrt(resid - cell)), "lambda": float(lam)}


def season(mim):
    b = A.ri_fit(mim, "W ~ C(species) + C(month, Treatment(reference=7)) + T + share")
    out = {int(k.split("T.")[1].split("]")[0]): float(v) for k, v in b.items() if "month" in k}
    out[7] = 0.0
    n = mim.groupby("month").size().to_dict()
    return {"month_effect_vs_july": dict(sorted(out.items())), "n_by_month": {int(k): int(v) for k, v in n.items()}}


if __name__ == "__main__":
    s, X = A.load()
    mim = pd.read_parquet(DER / "analysis_mimic.parquet")
    res = {"variance": variance(mim), "season": season(mim), "repeat": repeatability(s, X)}
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
