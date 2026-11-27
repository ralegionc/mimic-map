"""Round 2 posters. Run after analysis_r2.py --geo.

figures/
  08_r2_scorecard.png   every round 2 pre-registered result with its CI
  09_r2_groups.png      residents vs migrants: per-species slopes and the hero map of resident residuals
  10_r2_volucella.png   K1-R2 (Europe, 1 degree) and K1-GB (Britain, 0.5 degree)
"""
from __future__ import annotations

import json

import geopandas as gpd
import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import box

from analysis_r2 import MIGRANTS, RESIDENTS, UNCLASSIFIED
from collect import DER, ROOT
from figures import (BEE, BG, CROSS, CRS, DIM, EDGE, FIG, FLY, INK, WASP, basemap, foot, glow_cells, land,
                     partial, title, cell_effects)

R = json.loads((ROOT / "results" / "round2" / "results.json").read_text())
RES_C, MIG_C, UNC_C = "#7dffb0", "#c58bff", DIM
GOOD, BAD = "#7dffb0", "#ff6b8a"


def polys(cells, deg):
    geoms = []
    for c in cells:
        a = int(np.round(c / 1000)); b = c - a * 1000
        geoms.append(box(b * deg, a * deg, (b + 1) * deg, (a + 1) * deg))
    g = gpd.GeoDataFrame({"cell": list(cells)}, geometry=geoms, crs="EPSG:4326")
    g["geometry"] = g.geometry.segmentize(0.25)
    return g.to_crs(CRS)


def interval(ax, i, b, lo, hi, c):
    ax.plot([lo, hi], [i, i], color=c, lw=3, solid_capstyle="round",
            path_effects=[pe.Stroke(linewidth=9, foreground=c, alpha=0.18), pe.Normal()])
    ax.scatter([b], [i], color=c, s=60, zorder=5, edgecolor=BG, lw=1.5)


# ---------------------------------------------------------------- 08 scorecard

def fig_scorecard():
    lo_ok = lambda r: r["ci"][0] > 0
    fl = R["control_flies"]
    rows = [
        ("K1-R2  bumblebee forms track bumblebees (gate)", R["K1_R2"], R["K1_R2"]["pass"]),
        ("K1-GB  same, Britain at 0.5° (secondary)", R["K1_GB"], R["K1_GB"]["pass"]),
        ("H5  residents: wasp share slope", R["H5_residents"], lo_ok(R["H5_residents"])),
        ("     migrants: same slope", R["migrants"], None),
        ("H6  residents minus migrants", R["H6_res_minus_mig"], lo_ok(R["H6_res_minus_mig"])),
        ("H1-R2  all 20 mimics at 1°", R["H1_R2_all"], lo_ok(R["H1_R2_all"])),
        ("     plain flies (control, should be ~0)", fl, bool(fl["ci"][0] <= 0 <= fl["ci"][1])),
        ("     residents minus plain flies", R["res_minus_flies"], lo_ok(R["res_minus_flies"])),
        ("     sensitivity: H6 with unclassified as migrants", R["sens_res_minus_mig_plus_unclassified"], None),
    ]
    fig = plt.figure(figsize=(14, 9.5))
    ax = fig.add_axes([0.45, 0.15, 0.5, 0.6])
    for i, (lab, r, ok) in enumerate(rows[::-1]):
        interval(ax, i, r["slope"], *r["ci"], {True: GOOD, False: BAD, None: FLY}[ok])
        fig.text(0.03, 0.15 + (i + 0.5) / len(rows) * 0.6, lab, fontsize=11.5, color=INK, va="center")
    ax.axvline(0, color=DIM, lw=1, ls=":")
    ax.set_yticks([]); ax.set_ylim(-0.6, len(rows) - 0.4)
    for s_ in ["left", "right", "top"]: ax.spines[s_].set_visible(False)
    ax.set_xlabel("slope (per SD of wasp share; K1 per log unit of red:white bees) with 95% block-bootstrap CI", fontsize=10)
    g = R["G1"]
    verdict = ("The gate failed, so every hypothesis below is labelled uninformative."
               if R["uninformative"] else "The gate passed.")
    title(fig, "Round 2 scorecard",
          "Several photos per fly, top-down views preferred, 1° squares, residents vs migrants.\n"
          f"Green where the prediction held, red where it failed, blue where no direction was predicted.\n{verdict}")
    foot(fig, f"G1 reliability: two good-view photos of one fly agree at r = {g['r1_two_good_photos']:.2f}; median good views per fly "
              f"{g['median_good_photos']:.0f}, so projected reliability {g['projected_reliability']:.2f} (target 0.70, not met).\n"
              f"Share vs temperature across squares r = {R['corr_share_T']:+.2f}. K1-GB has only 3 blocks of 6°, so its interval is not trustworthy; "
              "with 1° blocks it spans zero.")
    fig.savefig(FIG / "08_r2_scorecard.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 09 groups

def fig_groups():
    mim = pd.read_parquet(DER / "r2_analysis_mimic.parquet")
    res = mim[mim.species.isin(RESIDENTS)]
    ce = cell_effects(res)
    ce = ce[ce.n >= 10]
    L = land()
    g = polys(ce.cell, 1.0).merge(ce, on="cell")
    fig = plt.figure(figsize=(17, 12))
    ax = fig.add_axes([0.0, 0.1, 0.55, 0.72])
    basemap(ax, L)
    lim = np.nanpercentile(np.abs(ce.adj), 95)
    norm = mpl.colors.Normalize(-lim, lim)
    glow_cells(ax, g, "adj", CROSS, norm)
    ax.set_title("Resident mimics: wasp-likeness vs species average", fontsize=12, color=INK, loc="left")
    cax = fig.add_axes([0.06, 0.09, 0.3, 0.011])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm, CROSS), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=9)
    cax.set_title("less wasp-like  ←      →  more wasp-like", fontsize=9.5, color=DIM, pad=6)

    sp = pd.Series(R["per_species"]).sort_values()
    grp = {s: ("resident", RES_C) if s in RESIDENTS else ("migrant", MIG_C) if s in MIGRANTS else ("unclassified", UNC_C)
           for s in sp.index}
    sa = fig.add_axes([0.64, 0.44, 0.32, 0.38])
    for i, (s, b) in enumerate(sp.items()):
        c = grp[s][1]
        sa.plot([0, b], [i, i], color=c, lw=2, alpha=0.6)
        sa.scatter([b], [i], color=c, s=50, zorder=5, edgecolor=BG)
        sa.text(-0.02 if b >= 0 else 0.02, i, s, fontsize=8.5, style="italic", color=INK, va="center",
                ha="right" if b >= 0 else "left")
    sa.axvline(0, color=DIM, lw=1, ls=":")
    sa.set_yticks([]); sa.set_xlabel("share slope, species alone", fontsize=9)
    for s_ in ["left", "right", "top"]: sa.spines[s_].set_visible(False)
    sa.tick_params(labelsize=8)
    sa.set_title("Each species with 15+ squares", fontsize=10.5, color=INK, loc="left")
    hand = [plt.Line2D([], [], color=c, marker="o", lw=0, ms=8) for c in [RES_C, MIG_C, UNC_C]]
    sa.legend(hand, ["resident", "migrant", "unclassified"], frameon=False, fontsize=9, loc="upper center",
              bbox_to_anchor=(0.5, -0.13), ncol=3, labelcolor=INK)

    ga = fig.add_axes([0.64, 0.1, 0.32, 0.2])
    ks = [("residents", R["H5_residents"], RES_C), ("migrants", R["migrants"], MIG_C),
          ("plain flies", R["control_flies"], FLY)]
    for i, (lab, r, c) in enumerate(ks[::-1]):
        interval(ga, i, r["slope"], *r["ci"], c)
        ga.text(min(k[1]["ci"][0] for k in ks) - 0.01, i + 0.28, lab, fontsize=9.5,
                color=INK, ha="left")
    ga.axvline(0, color=DIM, lw=1, ls=":")
    ga.set_yticks([]); ga.set_ylim(-0.6, len(ks) - 0.1)
    for s_ in ["left", "right", "top"]: ga.spines[s_].set_visible(False)
    ga.set_xlabel("group share slope, 95% CI", fontsize=9); ga.tick_params(labelsize=8)

    h6 = R["H6_res_minus_mig"]
    title(fig, "Stay-at-homes vs travellers",
          "Hoverflies that stay put can adapt to local wasps; migrants that cross Europe every year mix their genes too widely.\n"
          f"Prediction: residents look more wasp-like where wasps are common, migrants do not. Residents minus migrants: "
          f"{h6['slope']:+.3f} [{h6['ci'][0]:+.3f}, {h6['ci'][1]:+.3f}].")
    foot(fig, "Map: 1° squares with 10+ scored resident observations; colour = mean residual after species and month. "
              "Slopes are per SD of log wasp share of insect records,\nafter species, month and summer temperature, "
              "with a random intercept per square. Migrants: Episyrphus balteatus, Eupeodes corollae, Scaeva pyrastri.")
    fig.savefig(FIG / "09_r2_groups.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 10 K1

def fig_k1():
    fig = plt.figure(figsize=(15, 8))
    for j, (f, key, lab) in enumerate([("r2_k1_cells_1p0.parquet", "K1_R2", "Europe, 1° squares"),
                                        ("r2_k1_cells_0p5_gb.parquet", "K1_GB", "Britain and Ireland, 0.5° squares")]):
        k = pd.read_parquet(DER / f)
        r = R[key]
        a = fig.add_axes([0.07 + j * 0.47, 0.15, 0.4, 0.58])
        a.scatter(k.bombus_lr, k.red, s=np.sqrt(k.n) * 9, color=BEE, alpha=0.55, lw=0)
        xs = np.linspace(k.bombus_lr.min(), k.bombus_lr.max(), 50)
        b = r["slope"]
        a.plot(xs, np.average(k.red, weights=k.n) + b * (xs - np.average(k.bombus_lr, weights=k.n)), color=BEE, lw=2.2,
               path_effects=[pe.Stroke(linewidth=6, foreground=BEE, alpha=0.2), pe.Normal()])
        a.set_title(f"{lab}\nslope {b:+.3f}  [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}],  {r['n_cells']} squares, "
                    f"{r['n_obs']:,} flies", fontsize=11, color=INK, loc="left")
        a.set_xlabel("log (red-tailed + 0.5) / (white-tailed + 0.5) bumblebee records", fontsize=10)
        a.set_ylabel("red-tailed share of Volucella bombylans", fontsize=10)
        for s_ in a.spines.values(): s_.set_color(EDGE)
        a.set_ylim(-0.03, 1.03)
    title(fig, "Known answer, round 2",
          "Does the red-tailed form of the bumblebee hoverfly get commoner where red-tailed bumblebees are?\n"
          f"Edmunds & Reader (2014) say yes. With every observation kept and finer squares, this pipeline still cannot see it. "
          f"Form accuracy {R['K1_R2']['cv_accuracy']:.0%}.")
    foot(fig, "Dot size = flies per square (10+). Line = weighted least squares slope. CIs: block bootstrap over 6° blocks. "
              "Britain falls in only 3 such blocks, so its CI is not trustworthy;\nwith 1° blocks (exploratory) the Britain slope is "
              "-0.091 [-0.308, +0.061].")
    fig.savefig(FIG / "10_r2_volucella.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_scorecard(); fig_groups(); fig_k1()
