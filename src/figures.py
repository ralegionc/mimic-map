"""Night-style posters for Mimic Map. Run after analysis.py.

figures/
  01_mimic_map.png      hero: how wasp-like the mimics look in each cell, with the share test inset
  02_ladder.png         every species' wasp-likeness, plain flies to wasps
  03_volucella.png      K1 known answer: bumblebee tails vs Volucella forms
  04_scorecard.png      every pre-registered test with its CI
  05_species.png        H3 per-species slopes
  06_gallery.png        least and most wasp-like photos of one species
"""
from __future__ import annotations

import json

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from shapely.geometry import box

import os
from collect import DER, RAW, ROOT, bounds
DRY = os.environ.get("MIMIC_DRYRUN") == "1"
SUF = "_dryrun" if DRY else ""

FIG = ROOT / ("figures_dryrun" if DRY else "figures")
FIG.mkdir(exist_ok=True)
RES = json.loads((ROOT / ("results_dryrun" if DRY else "results") / "results.json").read_text())

BG, LAND, EDGE, INK, DIM = "#070b14", "#121a2b", "#24304a", "#e8ecf5", "#8a94ab"
WASP, FLY, BEE, HORN = "#ffc21a", "#5fd0ff", "#ff6b5f", "#ff9a3c"
CROSS = mpl.colors.LinearSegmentedColormap.from_list(
    "glow", ["#2d6cdf", "#1b3a73", "#16213a", "#5c4a12", "#ffc21a", "#fff1b8"])
CRS = "EPSG:3035"
EXTENT = box(-35, 22, 75, 82)
WINDOW = (-10.5, 34.5, 34, 70.5)  # lon/lat window shown on maps

mpl.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": DIM, "ytick.color": DIM, "axes.edgecolor": EDGE,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})


def land():
    g = gpd.read_file("zip://" + str(RAW / "ne_50m_land.zip"))
    return gpd.clip(g, EXTENT).to_crs(CRS)


def cell_polys(cells):
    geoms = [box(w, s, e, n) for s, w, n, e in (bounds(c) for c in cells)]
    g = gpd.GeoDataFrame({"cell": list(cells)}, geometry=geoms, crs="EPSG:4326")
    g["geometry"] = g.geometry.segmentize(0.25)
    return g.to_crs(CRS)


def basemap(ax, L):
    L.plot(ax=ax, color=LAND, edgecolor=EDGE, linewidth=0.4)
    w, s_, e, n = WINDOW
    lon = np.r_[np.linspace(w, e, 30), np.full(30, e), np.linspace(e, w, 30), np.full(30, w)]
    lat = np.r_[np.full(30, s_), np.linspace(s_, n, 30), np.full(30, n), np.linspace(n, s_, 30)]
    pts = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs="EPSG:4326").to_crs(CRS)
    x, y = pts.x.values, pts.y.values
    ax.set_xlim(np.percentile(x, 8), np.percentile(x, 92)); ax.set_ylim(y.min(), y.max() - 2e5)
    ax.set_aspect("equal"); ax.set_axis_off()


def glow_cells(ax, g, col, cmap, norm, alpha=0.92):
    for _, r in g.iterrows():
        c = cmap(norm(r[col]))
        xs, ys = r.geometry.exterior.xy
        for lw, a in [(9, 0.04), (5, 0.08), (2.5, 0.16)]:
            ax.plot(xs, ys, color=c, lw=lw, alpha=a, solid_joinstyle="round", zorder=3)
        ax.fill(xs, ys, color=c, alpha=alpha, lw=0, zorder=4)


def title(fig, big, small, y=0.965):
    fig.text(0.04, y, big, fontsize=27, weight="bold", color=INK, va="top")
    fig.text(0.04, y - 0.045, small, fontsize=12.5, color=DIM, va="top", linespacing=1.5)


def foot(fig, text):
    fig.text(0.04, 0.018, text, fontsize=8.5, color=DIM, va="bottom", linespacing=1.4)


def cell_effects(d):
    """Mean residual per cell after species and month (what the map shows)."""
    r = smf.ols("W ~ C(species) + C(month)", d).fit()
    d = d.assign(res=r.resid)
    return d.groupby("cell").agg(adj=("res", "mean"), n=("res", "size"), share=("share", "first"),
                                 T=("T", "first")).reset_index()


def partial(d):
    """Cell means of W after species, month and temperature: the quantity the share slope explains."""
    r = smf.ols("W ~ C(species) + C(month) + T", d).fit()
    d = d.assign(res=r.resid)
    return d.groupby("cell").agg(res=("res", "mean"), n=("res", "size"), share=("share", "first")).reset_index()


# ---------------------------------------------------------------- 01 hero

def fig_map():
    mim = pd.read_parquet(DER / f"analysis_mimic{SUF}.parquet")
    fl = pd.read_parquet(DER / f"analysis_fly{SUF}.parquet")
    ce = cell_effects(mim)
    L = land()
    g = cell_polys(ce.cell).merge(ce, on="cell")
    fig = plt.figure(figsize=(14, 15.5))
    ax = fig.add_axes([0.01, 0.12, 0.7, 0.72])
    basemap(ax, L)
    lim = np.nanpercentile(np.abs(ce.adj), 95)
    norm = mpl.colors.Normalize(-lim, lim)
    glow_cells(ax, g, "adj", CROSS, norm)
    cax = fig.add_axes([0.08, 0.1, 0.3, 0.012])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm, CROSS), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=9)
    cax.set_title("mimics here look less  ←  wasp-likeness vs species average  →  more wasp-like",
                  fontsize=9.5, color=DIM, pad=6)

    # inset: the test
    ia = fig.add_axes([0.765, 0.47, 0.21, 0.25])
    ib = fig.add_axes([0.765, 0.13, 0.21, 0.25])
    for a, d, col, lab, key in [(ia, mim, WASP, "20 wasp-mimic hoverflies", "H1"),
                                (ib, fl, FLY, "4 plain flies (control)", "H1_control_fly")]:
        p = partial(d)
        a.scatter(p.share, p.res, s=np.sqrt(p.n) * 4, color=col, alpha=0.45, lw=0)
        b = RES[key]["slope"]; lo, hi = RES[key]["ci"]
        xs = np.linspace(p.share.min(), p.share.max(), 50)
        a.plot(xs, b * xs + np.average(p.res, weights=p.n), color=col, lw=2.2,
               path_effects=[pe.Stroke(linewidth=6, foreground=col, alpha=0.2), pe.Normal()])
        a.axhline(0, color=EDGE, lw=0.8)
        a.set_title(f"{lab}\nslope {b:+.3f}  [{lo:+.3f}, {hi:+.3f}]", fontsize=10, color=INK, loc="left")
        a.set_xlabel("wasp share of insect records (z)", fontsize=9)
        a.set_ylabel("cell wasp-likeness (adj.)", fontsize=9)
        for s in a.spines.values(): s.set_color(EDGE)
        a.tick_params(labelsize=8)
        a.set_ylim(np.percentile(p.res, 1) - 0.2, np.percentile(p.res, 99) + 0.2)

    verdict = "holds" if RES["H1_pass"] else "does not hold"
    title(fig, "Mimic Map",
          "Do hoverflies look more like wasps where wasps are common?\n"
          f"{RES['n_mimic_photos']:,} iNaturalist photos of 20 wasp-mimic hoverflies, scored by a BioCLIP wasp-vs-fly probe, "
          f"{RES['n_mimic_cells']} cells of 2°.\nPre-registered answer: the prediction {verdict}."
          + ("" if RES["K1"]["pass"] else " The known-answer check failed too, so read it as: no signal found at this scale."))
    foot(fig, "Each square is a 2° cell with at least one species seen 10+ times. Colour = mean wasp-likeness after removing species and month.\n"
              "Insets remove temperature too. Lines use the mixed-model slope; brackets are 95% block-bootstrap CIs over 6° blocks.\n"
              "Photos: iNaturalist contributors (open licences). Counts: iNaturalist research grade. Temperature: ERA5 via Open-Meteo.")
    fig.savefig(FIG / "01_mimic_map.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 02 ladder

def fig_ladder():
    s = pd.read_parquet(DER / f"scored{SUF}.parquet")
    s = s[~s.train]
    order = s.groupby("species").W.median().sort_values()
    colour = {"mimic": WASP, "wasp": "#ffe27a", "fly": FLY, "hornet": HORN, "hornet_mimic": HORN, "k1": BEE}
    fig = plt.figure(figsize=(12, 17))
    ax = fig.add_axes([0.3, 0.07, 0.66, 0.8])
    xs = np.linspace(-6, 6, 400)
    from scipy.stats import gaussian_kde
    for i, sp in enumerate(order.index):
        v = s.loc[s.species == sp, "W"].values
        role = s.loc[s.species == sp, "role"].iloc[0]
        k = gaussian_kde(v, bw_method=0.25)(xs)
        k = k / k.max() * 1.6
        c = colour[role]
        ax.fill_between(xs, i, i + k, color=c, alpha=0.55, lw=0, zorder=len(order) - i)
        ax.plot(xs, i + k, color=c, lw=1.2, zorder=len(order) - i + 0.5)
        ax.text(-6.2, i + 0.15, sp, ha="right", va="bottom", fontsize=10.5, style="italic", color=INK)
        ax.text(5.9, i + 0.15, f"n={len(v):,}", ha="right", fontsize=8, color=DIM, va="bottom")
    ax.set_yticks([]); ax.set_xlim(-6, 6)
    for sp_ in ["left", "right", "top"]: ax.spines[sp_].set_visible(False)
    ax.set_xlabel("wasp-likeness (probe logit; 0 = could be either)", fontsize=11)
    ax.axvline(0, color=EDGE, lw=1, ls=":")
    handles = [plt.Line2D([], [], color=c, lw=6, alpha=0.7) for c in [FLY, BEE, WASP, HORN, "#ffe27a"]]
    ax.legend(handles, ["plain flies", "bumblebee mimic", "wasp-mimic hoverflies", "hornet + hornet mimics",
                        "yellowjackets"], loc="upper left", frameon=False, fontsize=10, bbox_to_anchor=(0.0, 0.98))
    title(fig, "The ladder of likeness",
          f"How wasp-like each species looks to a model that has only seen wasps and plain flies.\n"
          f"Held-out AUC wasp vs fly: {RES['auc_wasp']:.3f}. Hoverflies were never in training.")
    foot(fig, "Kernel densities of the probe score for held-out photos. Species sorted by median.")
    fig.savefig(FIG / "02_ladder.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 03 K1

def fig_volucella():
    k = pd.read_parquet(DER / f"k1_cells{SUF}.parquet")
    k["bombus_red_share"] = k.bombus_red / (k.bombus_red + k.bombus_white)
    L = land()
    g = cell_polys(k.cell).merge(k, on="cell")
    cmap = mpl.colors.LinearSegmentedColormap.from_list("tail", ["#f3f0e6", "#e0bf8f", "#d0804e", "#c2321f", "#ff4a3a"])
    norm = mpl.colors.Normalize(0, 1)
    fig = plt.figure(figsize=(16, 10.5))
    for j, (col, lab) in enumerate([("bombus_red_share", "Red-tailed share of bumblebee records\n(B. lapidarius vs white-tailed species)"),
                                    ("red", "Red-tailed share of Volucella bombylans photos\n(observer label or probe)")]):
        ax = fig.add_axes([0.02 + j * 0.42, 0.1, 0.42, 0.68])
        basemap(ax, L)
        glow_cells(ax, g, col, cmap, norm)
        ax.set_title(lab, fontsize=12, color=INK, loc="left")
    ia = fig.add_axes([0.87, 0.3, 0.11, 0.3])
    ia.scatter(k.bombus_lr, k.red, s=np.sqrt(k.n) * 6, color=BEE, alpha=0.6, lw=0)
    ia.set_xlabel("log red:white bumblebees", fontsize=8.5); ia.set_ylabel("red-tailed form share", fontsize=8.5)
    ia.tick_params(labelsize=7.5)
    for s_ in ia.spines.values(): s_.set_color(EDGE)
    r = RES["K1"]
    verdict = "passes" if r["pass"] else "fails"
    title(fig, "Known answer: the bumblebee hoverfly",
          f"Volucella bombylans comes in a red-tailed and a white-tailed form, each copying local bumblebees. "
          f"Edmunds & Reader (2014) found the forms track the bees.\n"
          f"Pipeline check {verdict}: slope {r['slope']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}], "
          f"{r['n_cells']} cells, form probe accuracy {r['cv_accuracy']:.0%} on {r['n_labelled']} observer-labelled photos.", y=0.97)
    foot(fig, "Cells with at least 10 V. bombylans photos. Same colour scale on both maps: pale = white-tailed, red = red-tailed.")
    fig.savefig(FIG / "03_volucella.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 04 scorecard

def fig_scorecard():
    rows = [
        ("K1  bumblebee forms track bumblebees", RES["K1"]["slope"], RES["K1"]["ci"], RES["K1"]["pass"], "known answer"),
        ("K3  wasp-likeness rises with summer warmth", RES["K3_T"]["slope"], RES["K3_T"]["ci"], RES["K3_pass"], "known answer"),
        ("H1  mimics: wasp share slope", RES["H1"]["slope"], RES["H1"]["ci"], RES["H1"]["ci"][0] > 0, "main"),
        ("     plain flies: same slope (control)", RES["H1_control_fly"]["slope"], RES["H1_control_fly"]["ci"], None, "control"),
        ("     mimics minus flies", RES["H1_diff"]["slope"], RES["H1_diff"]["ci"], RES["H1_diff"]["ci"][0] > 0, "main"),
        ("H2  mimic:model ratio slope (predicted < 0)", RES["H2"]["slope"], RES["H2"]["ci"], RES["H2_pass"], "main"),
        ("H4  hornet mimics: hornet share slope", RES["H4"]["slope"], RES["H4"]["ci"], RES["H4_pass"], "secondary"),
    ]
    fig = plt.figure(figsize=(13, 8.5))
    ax = fig.add_axes([0.42, 0.14, 0.53, 0.62])
    for i, (lab, b, (lo, hi), ok, kind) in enumerate(rows[::-1]):
        c = {True: "#7dffb0", False: "#ff6b8a", None: FLY}[ok]
        ax.plot([lo, hi], [i, i], color=c, lw=3, solid_capstyle="round",
                path_effects=[pe.Stroke(linewidth=9, foreground=c, alpha=0.18), pe.Normal()])
        ax.scatter([b], [i], color=c, s=60, zorder=5, edgecolor=BG, lw=1.5)
        fig.text(0.03, 0.14 + (i + 0.5) / len(rows) * 0.62, lab, fontsize=11.5, color=INK, va="center")
    ax.axvline(0, color=DIM, lw=1, ls=":")
    ax.set_yticks([]); ax.set_ylim(-0.6, len(rows) - 0.4)
    for s_ in ["left", "right", "top"]: ax.spines[s_].set_visible(False)
    ax.set_xlabel("slope (per SD; K1 per log unit) with 95% block-bootstrap CI", fontsize=10)
    title(fig, "Scorecard", "Every pre-registered test, green where the prediction held, red where it failed.\n"
          f"share vs temperature correlation across cells: r = {RES['corr_share_T']:+.2f} (uninformative if |r| > 0.7).")
    h3 = RES["H3"]
    foot(fig, f"H3: {h3['n_positive']} of {h3['n_species']} species have a positive share slope (sign test p = {h3['p_sign']:.3f}). "
              f"K2 {RES['K2'].get('status', '')}.")
    fig.savefig(FIG / "04_scorecard.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 05 species

def fig_species():
    sl = pd.Series(RES["H3"]["slopes"]).sort_values()
    mim = pd.read_parquet(DER / f"analysis_mimic{SUF}.parquet")
    nc = mim.groupby("species").cell.nunique()
    fig = plt.figure(figsize=(11, 10))
    ax = fig.add_axes([0.36, 0.1, 0.58, 0.7])
    for i, (sp, b) in enumerate(sl.items()):
        c = WASP if b > 0 else FLY
        ax.plot([0, b], [i, i], color=c, lw=2.5, alpha=0.8)
        ax.scatter([b], [i], s=nc[sp] * 1.5, color=c, alpha=0.85, lw=0, zorder=4)
        ax.text(-0.02 if b >= 0 else 0.02, i, f"{sp}  ", ha="right" if b >= 0 else "left", va="center",
                fontsize=10, style="italic", color=INK, transform=ax.get_yaxis_transform() if False else ax.transData)
    ax.axvline(0, color=DIM, lw=1)
    ax.set_yticks([]); [ax.spines[s_].set_visible(False) for s_ in ["left", "right", "top"]]
    ax.set_xlabel("wasp-share slope for this species (W per SD of share)", fontsize=10)
    h3 = RES["H3"]
    title(fig, "Species by species",
          f"{h3['n_positive']} of {h3['n_species']} species look more wasp-like where wasps are commoner "
          f"(sign test p = {h3['p_sign']:.3f}).")
    foot(fig, "Species with at least 15 cells. Dot area ~ number of cells. One mixed model with a share slope per species.")
    fig.savefig(FIG / "05_species.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 06 gallery

def fig_gallery(species="Chrysotoxum festivum", k=5):
    from inat import load_photo
    from embed import centre_crop
    s = pd.read_parquet(DER / f"scored{SUF}.parquet")
    s = s[(s.species == species) & s.licence.isin(["cc0", "cc-by", "cc-by-sa", "cc-by-nc"])].sort_values("W")
    picks = []
    for part in [s.head(k * 3), s.tail(k * 3).iloc[::-1]]:
        got = []
        for _, r in part.iterrows():
            im = load_photo(r.photo_url)
            if im is not None:
                got.append((r, centre_crop(im)))
            if len(got) == k:
                break
        picks.append(got)
    fig = plt.figure(figsize=(15, 8.6))
    credits = []
    for row, got in enumerate(picks):
        for j, (r, im) in enumerate(got):
            ax = fig.add_axes([0.04 + j * 0.19, 0.47 - row * 0.4, 0.17, 0.32])
            ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
            c = FLY if row == 0 else WASP
            for s_ in ax.spines.values(): s_.set_color(c); s_.set_linewidth(2)
            ax.set_title(f"W = {r.W:+.2f}", fontsize=10.5, color=c)
            credits.append(f"{r.attribution} (iNat obs {r.obs_id})")
    fig.text(0.04, 0.81, "least wasp-like", fontsize=12, color=FLY)
    fig.text(0.04, 0.41, "most wasp-like", fontsize=12, color=WASP)
    title(fig, f"Same species, different copies: {species}",
          "The five least and five most wasp-like photos by the probe (centre crop, as the model saw them).", y=0.97)
    foot(fig, "Photos by iNaturalist contributors under Creative Commons licences. Full credit for each photo, in order, is in figures/06_gallery_credits.txt.")
    fig.savefig(FIG / "06_gallery.png", dpi=130)
    (FIG / "06_gallery_credits.txt").write_text("\n".join(credits), encoding="utf-8")
    plt.close(fig)


if __name__ == "__main__":
    for f in [fig_ladder, fig_scorecard, fig_species, fig_map, fig_volucella, fig_gallery]:
        f(); print("done", f.__name__, flush=True)
