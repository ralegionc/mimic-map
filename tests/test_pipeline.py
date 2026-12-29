"""Tests that can fail: cell geometry, sampling caps, and planted-effect recovery for the models."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from collect import bounds, cell_of, decode, CAP_CELL, CAP_USER  # noqa: E402
import analysis as A  # noqa: E402


@pytest.mark.parametrize("lat,lon", [(51.5, -0.1), (40.4, -3.7), (60.2, 24.9), (36.1, -5.4),
                                     (-1.0, -1.0), (69.9, 39.9), (43.0, 0.0)])
def test_cell_roundtrip(lat, lon):
    c = int(cell_of([lat], [lon])[0])
    s, w, n, e = bounds(c)
    assert s <= lat < n and w <= lon < e
    assert n - s == 2 and e - w == 2


def test_negative_longitude_cells_distinct():
    a = int(cell_of([50.5], [-0.5])[0])
    b = int(cell_of([50.5], [0.5])[0])
    assert a != b and decode(a)[1] == -1 and decode(b)[1] == 0


def test_sample_respects_caps():
    s = pd.read_parquet(Path(A.DER) / "sample.parquet") if (Path(A.DER) / "sample.parquet").exists() else None
    if s is None:
        pytest.skip("sample not built")
    assert s.groupby(["species", "cell"]).size().max() <= CAP_CELL
    assert s.groupby(["species", "cell", "user_id"]).size().max() <= CAP_USER
    assert not s[s.role.isin(["mimic", "hornet_mimic", "k1"])].train.any()
    assert s.obs_id.is_unique


def _synthetic(slope, n_cells=120, per=25, seed=0, t_slope=0.3):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_cells):
        share, T = rng.normal(), rng.normal()
        u = rng.normal(0, 0.3)
        lat, lon = 36 + (c // 12) * 2.0, -10 + (c % 12) * 2.0
        for sp in ["a", "b", "c"]:
            for _ in range(per // 3 + 1):
                m = int(rng.integers(5, 10))
                rows.append(dict(species=sp, month=m, T=T, share=share, ratio=-share, cell=c,
                                 gcell=str(c), block=int(lat // 6) * 1000 + int(lon // 6),
                                 W=slope * share + t_slope * T + {"a": 1, "b": 2, "c": 0}[sp]
                                 + 0.1 * (m - 7) + u + rng.normal(0, 0.6)))
    return pd.DataFrame(rows)


@pytest.mark.parametrize("planted", [0.0, 0.25])
def test_mixed_recovers_planted_slope(planted):
    d = _synthetic(planted)
    est = A.mixed(d, "W", "share")
    assert abs(est["share"] - planted) < 0.08
    assert abs(est["T"] - 0.3) < 0.08


def test_block_bootstrap_spread_matches_true_sampling_spread():
    # Across 20 fresh synthetic worlds the slope estimate has SD ~0.038 (measured once, 2026-11-14).
    # The block bootstrap from a single world should give a spread of the same order and exclude zero.
    d = _synthetic(0.25, seed=3)
    draws = [A.mixed(A.block_draw(d, np.random.default_rng(k)), "W", "share")["share"] for k in range(40)]
    lo, hi = A.ci(draws)
    assert lo > 0
    assert 0.019 < np.std(draws) < 0.076


def test_block_draw_relabels_duplicated_cells():
    d = _synthetic(0.0, n_cells=24, per=3)
    b = A.block_draw(d, np.random.default_rng(1))
    # every (gcell) group must come from a single original cell
    assert (b.groupby("gcell").cell.nunique() == 1).all()


def test_probe_separates_and_scores_heldout():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 16))
    pos = np.zeros(400, bool); pos[:200] = True
    X[pos, 0] += 3
    train = rng.random(400) < 0.5
    w, auc, _ = A.probe(X, pos, ~pos, train)
    assert auc > 0.95 and w[pos].mean() > w[~pos].mean()


def test_ri_fit_matches_dense_gls_and_dense_reml():
    """Brute force on a small problem: build V = I + lam * ZZ' explicitly."""
    import patsy
    d = _synthetic(0.25, n_cells=30, per=6, seed=11)
    f = "W ~ C(species) + C(month) + T + share"
    b, lam = A.ri_fit(d, f, return_lambda=True)
    y, X = patsy.dmatrices(f, d, return_type="dataframe")
    y, Xv = y.values[:, 0], X.values
    gcell = np.asarray(d.gcell)
    Z = (gcell[:, None] == np.unique(gcell)[None, :]).astype(float)

    def dense(lm):
        V = np.eye(len(y)) + lm * Z @ Z.T
        Vi = np.linalg.inv(V)
        A_ = Xv.T @ Vi @ Xv
        beta = np.linalg.solve(A_, Xv.T @ Vi @ y)
        r = y - Xv @ beta
        n, p = Xv.shape
        nll = 0.5 * ((n - p) * np.log(r @ Vi @ r / (n - p)) + np.linalg.slogdet(V)[1] + np.linalg.slogdet(A_)[1])
        return beta, nll

    beta, nll = dense(lam)
    assert np.allclose(b.values, beta, atol=1e-6)
    grid = lam * np.array([0.5, 0.8, 1.25, 2.0])
    assert all(dense(g)[1] > nll - 1e-6 for g in grid)     # lam is the REML optimum


def test_ri_fit_recovers_variance_ratio():
    d = _synthetic(0.1, n_cells=200, seed=5)        # planted var(u)=0.09, var(e)=0.36 -> 0.25
    _, lam = A.ri_fit(d, "W ~ C(species) + C(month) + T + share", return_lambda=True)
    assert 0.17 < lam < 0.35


def test_ri_fit_survives_missing_level_in_resample():
    d = _synthetic(0.25, seed=2)
    d = d[~((d.species == "c") & (d.cell > 3))]      # species c nearly absent
    d2 = d[d.cell > 3]                                # ... and absent here
    b = A.ri_fit(d2, "W ~ C(species) + C(month) + T + share")
    assert abs(b["share"] - 0.25) < 0.1


def test_bootstrap_spread_is_stable_not_heavy_tailed():
    d = _synthetic(0.0, seed=8)
    dr = np.array([A.mixed(A.block_draw(d, np.random.default_rng(k)), "W", "share")["share"] for k in range(60)])
    assert np.abs(dr).max() < 0.2                     # the old solver produced |slopes| > 0.3 here-like
