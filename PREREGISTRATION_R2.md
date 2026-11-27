# Mimic Map round 2: pre-registration

Written 2026-11-20, after round 1 was complete and before any round 2 number linked to a place was computed. Round 1 is in [PREREGISTRATION.md](PREREGISTRATION.md) and the README.

## Why a round 2

Round 1 found no link between how wasp-like hoverflies look and how common wasps are. But its known-answer check (K1, *Volucella bombylans* forms tracking bumblebee tails) also failed, so the round 1 null cannot be told apart from a blunt instrument. Round 2 makes three changes and keeps everything else the same.

1. **A more reliable score per fly.** Round 1 used one photo per observation. Two photos of the same fly agreed only at r = 0.55, and the lowest scores were mostly side views. Round 2 averages several photos per observation and favours top-down views.
2. **A finer scale.** 1° squares (about 110 by 70 km in central Europe) instead of 2°. The published K1 effect came from site-level comparisons within Britain.
3. **Residents vs migrants.** Local adaptation needs flies to stay local. Some of these hoverflies cross Europe every year, so their genes mix over very long distances. The new main test asks whether resident species track their models while migrants do not.

What is known going in, stated so it can be judged: round 1 per-species slopes were seen before this split was chosen. The species placed in the resident group below leaned *negative* in round 1 (*Chrysotoxum bicinctum* -0.34, *C. cautum* -0.20, *Xanthogramma pedissequum* -0.17). The split was set from published migration evidence, not from those slopes, and if anything it works against the hypothesis.

## The score, round 2

- **Same wasp probe as round 1.** The logistic probe trained on BioCLIP centre-crop embeddings of yellowjackets vs plain flies, same training photos, same settings. Plain flies keep their cross-fitted scores.
- **Pose probe.** I labelled 300 random round 1 mimic photos as a good top-down view or not (abdomen pattern clearly visible, fly at least about a quarter of the frame), from numbered contact sheets that showed no score, species or place. 55% were good. A logistic probe on the same embeddings separates them with 5-fold cross-validated AUC 0.82 (`data/labels/pose_labels.csv`).
- **Observation score.** Up to 3 open-licence photos per observation are embedded. The observation's W is the mean W over its photos with pose probability at least 0.5. If none reach 0.5, the single photo with the highest pose probability is used.
- **G1 reliability (reported, does not block).** Among observations with 2 or more good-view photos, the within-species correlation between two of their photos (r1). Projected reliability of an observation score with k photos is k·r1 / (1 + (k-1)·r1). Target: at least 0.70 at the median k. This is measured before any place-linked number.

## Data and units

- Same 20 wasp mimics, 4 plain flies and *V. bombylans* as round 1, re-downloaded with every open-licence photo per observation.
- Counts per 1° square are binned from downloaded records (any licence, research grade): yellowjackets (genera *Vespula* + *Dolichovespula*), red-tailed bumblebees (*B. lapidarius*, *B. pratorum*, *B. ruderarius*), white-tailed bumblebees (*B. terrestris*, *B. lucorum* complex, *B. hortorum*). Insect totals per square come from the iNaturalist count API.
- Temperature: June to August mean 2015 to 2024, ERA5 via Open-Meteo, at the mean observation location of each square.
- Sampling: at most 15 observations per species per square and 5 per observer, seed 2026. A species-square enters only with at least 10 scored observations.
- Model and bootstrap unchanged: `W ~ species + month + T + share + (1 | square)`, exact REML solver (`ri_fit`), 1,000 block-bootstrap draws over 6° blocks.

## Species groups

Migration evidence: Wotton et al. 2019 (*Current Biology*, radar over southern Britain) and Doyle et al. 2020 (*Proc. R. Soc. B*).

- **Migrants (core):** *Episyrphus balteatus, Eupeodes corollae, Scaeva pyrastri*.
- **Residents:** *Chrysotoxum festivum, C. cautum, C. bicinctum, Xanthogramma pedissequum, X. citrofasciatum, Temnostoma vespiforme, Sericomyia silentis, Spilomyia diophthalma, Volucella inanis, Dasysyrphus albostriatus*. No migration reports known to me.
- **Unclassified:** *Syrphus ribesii, S. torvus, Eupeodes luniger, Sphaerophoria scripta, Helophilus pendulus, Myathropa florea, Didea fasciata*. Their genera include migrants, or the evidence is unclear. They are left out of H5 and H6, and added to the migrants in one sensitivity run.

## Gate

**K1-R2.** Share of red-tailed *V. bombylans* (forms *bombylans* + *haemorrhoidalis*) per 1° square, regressed on log((red-tailed + 0.5) / (white-tailed + 0.5)) bumblebee records, weighted by observations, squares with at least 10 observations. Form = observer label where given (2,136 observations), otherwise the round 1 style form probe trained on labelled observations (must reach 90% CV accuracy). **Passes if the slope's 95% block-bootstrap CI is above zero.**

**K1-GB (secondary).** The same within Great Britain and Ireland (49.8 to 59° N, 8° W to 2° E) at 0.5° squares, closest to the original study. Reported, not a gate.

If K1-R2 fails, every hypothesis below is still run and reported, but labelled uninformative.

## Hypotheses

- **H5 (main).** Residents: `share` slope > 0, CI above zero.
- **H6.** Residents minus core migrants: slope difference > 0, CI above zero (paired draws).
- **H1-R2.** All 20 mimics at 1°: slope > 0 (round 1's test at the finer scale).
- **Control.** Plain flies at 1°: CI includes zero, and residents minus plain flies > 0. If plain flies show the effect too, H5 is counted as failed.
- **Sensitivity (reported, no pass rule).** H6 with the unclassified species added to the migrants.

Collinearity rule as round 1: if |r| between share and temperature across squares exceeds 0.7, the share tests are uninformative.

## Deviations

Dated entries below if anything changes after the first round 2 place-linked number is seen.

**2026-11-20, before any scoring.** The 15-per-square cap left only 1,996 *V. bombylans* observations for K1-R2, fewer than round 1 used, which defeats the point of the rerun. K1 is exempted from the per-square cap (the 5-per-observer cap stays). No place-linked number had been computed.

**2026-11-22, after the place-linked results.** The share vs temperature correlation in `analysis_r2.py` read `mc.T`, which in pandas is the table's transpose, not the temperature column. It printed +0.52. Fixed to `mc["T"]`: the correct value is -0.34 over the 557 squares in the mimic analysis. This number only feeds the collinearity rule (|r| > 0.7) and is under the line either way. No slope or interval changed, and the bootstrap was not rerun.

**2026-11-22, exploratory, after the results.** H1-R2 came out negative with a CI below zero. Checks added after seeing that, none of them pre-registered: adding the best pose probability per fly as a covariate (-0.065), good-view flies only (-0.076), adding latitude and longitude (-0.025), dropping Britain and the Low Countries (-0.047). Point estimates only, in `results/round2/exploratory_pose.json` and `exploratory_geo.json`.
