"""Poster 07: exploratory diagnostics. Run after explore.py."""
import json

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import pandas as pd

from figures import DER, DIM, EDGE, FIG, FLY, HORN, INK, RES, ROOT, WASP, foot, title


def fig_diagnostics():
    ex = json.loads((ROOT / "results" / "exploratory.json").read_text())
    sc = pd.read_parquet(DER / "scored.parquet")
    r = pd.read_parquet(DER / "repeat.parquet").merge(sc[["obs_id", "species", "W"]], on="obs_id")
    r["a"] = r.W - r.groupby("species").W.transform("mean")
    r["b"] = r.W2 - r.groupby("species").W2.transform("mean")
    fig = plt.figure(figsize=(16, 8.2))

    ax = fig.add_axes([0.05, 0.13, 0.26, 0.54])
    ax.scatter(r.a, r.b, s=9, color=WASP, alpha=0.45, lw=0)
    lim = 6
    ax.plot([-lim, lim], [-lim, lim], color=EDGE, lw=1)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("first photo (score minus species mean)")
    ax.set_ylabel("second photo of the same fly")
    ax.set_title(f"Same fly, two photos\nr = {ex['repeat']['r_within_species']:.2f}  (n = {ex['repeat']['n']})",
                 loc="left", fontsize=12, color=INK)

    ax2 = fig.add_axes([0.38, 0.13, 0.26, 0.54])
    me = {int(k): v for k, v in ex["season"]["month_effect_vs_july"].items()}
    ms = sorted(me)
    ax2.plot(ms, [me[k] for k in ms], color=WASP, lw=2.5, marker="o", ms=6,
             path_effects=[pe.Stroke(linewidth=8, foreground=WASP, alpha=0.18), pe.Normal()])
    ax2.axhline(0, color=EDGE, lw=1)
    lo, hi = RES["H1"]["ci"]
    ax2.axhspan(2 * lo, 2 * hi, color=FLY, alpha=0.25, lw=0)
    ax2.text(12.3, -0.66, "blue band: the most that going from\nfew wasps to many (2 SD) could move it",
             color=FLY, fontsize=9, ha="right", va="bottom")
    ax2.set_xticks(ms); ax2.set_xticklabels(list("JFMAMJJASOND"))
    ax2.set_ylabel("wasp-likeness vs July")
    ax2.set_title("Same species, different months\ncold-season flies score lower", loc="left", fontsize=12, color=INK)

    ax3 = fig.add_axes([0.73, 0.13, 0.23, 0.54])
    v = ex["variance"]
    parts = [("species", v["species_share"], WASP), ("month", v["month_share"], HORN),
             ("2° cell", v["cell_share"], FLY), ("fly and photo", v["leftover_share"], DIM)]
    for i, (lab, sh, c) in enumerate(parts[::-1]):
        ax3.barh(i, sh * 100, color=c, alpha=0.85, height=0.62)
        ax3.text(sh * 100 + 1.5, i, f"{sh * 100:.1f}%", va="center", fontsize=11, color=INK)
    ax3.set_yticks(range(4)); ax3.set_yticklabels([p[0] for p in parts[::-1]], fontsize=11, color=INK)
    ax3.set_xlim(0, 75); ax3.set_xlabel("share of all variation in the score (%)")
    ax3.set_title("Where the variation lives\nplace explains half a percent", loc="left", fontsize=12, color=INK)
    for a in (ax, ax2, ax3):
        for s_ in a.spines.values():
            s_.set_color(EDGE)
    title(fig, "Can the score see a fly at all?",
          "Checks run after the results, to tell a blind instrument from a real null. Two photos of one fly agree, "
          "and the score follows the seasons.\nSo it does see individuals. It just finds almost nothing that depends on place.",
          y=0.965)
    foot(fig, "Exploratory, not pre-registered. Month effects come from the main model (species, temperature, wasp share and cell held fixed).\n"
              "The seasonal swing fits cold-season darkening, known in several of these species, but sex ratio or lighting by season could also contribute.")
    fig.savefig(FIG / "07_diagnostics.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_diagnostics()
    print("done fig_diagnostics")
