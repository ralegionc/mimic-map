# Mimic Map: pre-registration

Written 2026-11-14, before any photo of a mimic was scored against geography. The pilot (`src/pilot.py`) only checks that the wasp-likeness score behaves as a score should: wasps high, plain flies low, mimics in between. It never looks at where a photo was taken.

## Question

Harmless hoverflies copy the yellow and black of stinging wasps. Birds learn to avoid that pattern by getting stung, so the copy should only pay where wasps are common enough for birds to have learned. Does a hoverfly species look more like a wasp in places where wasps are common?

## Data

- **Mimics:** research-grade iNaturalist observations in Europe (place 97391) with an open-licence photo, for 20 wasp-mimicking hoverfly species: *Episyrphus balteatus, Syrphus ribesii, Syrphus torvus, Eupeodes corollae, Eupeodes luniger, Scaeva pyrastri, Sphaerophoria scripta, Dasysyrphus albostriatus, Didea fasciata, Chrysotoxum festivum, Chrysotoxum cautum, Chrysotoxum bicinctum, Xanthogramma pedissequum, Xanthogramma citrofasciatum, Temnostoma vespiforme, Sericomyia silentis, Helophilus pendulus, Myathropa florea, Spilomyia diophthalma, Volucella inanis*.
- **Hornet mimics (secondary):** *Volucella zonaria, Milesia crabroniformis*.
- **Plain flies (negative control):** *Calliphora vicina, Lucilia sericata, Musca domestica, Mesembrina meridiana*.
- **Models:** *Vespula vulgaris, Vespula germanica, Dolichovespula media, Dolichovespula saxonica* (yellowjackets); *Vespa crabro* (hornet).
- **Effort and abundance counts:** research-grade observations per cell, any photo licence: Insecta (effort), genera *Vespula* + *Dolichovespula* (yellowjacket share), *Vespa crabro* (hornet share), the 20 mimics combined (mimic ratio), and bumblebees for K1.
- **Climate:** mean June to August air temperature 2015 to 2024 (ERA5 via Open-Meteo) at the mean location of each cell's observations.

Photos are streamed and discarded. Only numbers are kept.

## Units and sampling

- Cells are 2 by 2 degree squares.
- At most 60 observations per species per cell and 5 per observer per species per cell, chosen at random with seed 2026. This stops one keen photographer or one country from dominating.
- A species-cell enters the analysis only with at least 10 scored photos.

## The score

**Wasp-likeness (W)** is the logit of a logistic regression trained on BioCLIP image embeddings to tell yellowjacket photos from plain-fly photos (L2 penalty, C chosen by 5-fold CV on the training set). Wasps and plain flies occur in every cell, so the training set cannot be kept geographically apart. Instead the probe is trained on a fixed random 50% of wasp and plain-fly observations and those species are only ever scored on the other 50%. Mimics are never in training.

The pilot picks between whole-frame and centre-crop embeddings by one rule: the variant with the higher held-out AUC for wasp vs plain fly. Ties within 0.005 go to the centre crop.

**Pilot outcome (2026-11-14, 1,050 photos, no locations used).** Held-out AUC wasp vs plain fly: whole frame 0.9999, centre crop 1.000, so by the rule the centre crop is used and only it is computed from here on. Held-out centre-crop means: yellowjackets +3.2 to +3.4, *Chrysotoxum festivum* +1.5, *Episyrphus balteatus* +1.1, *Volucella bombylans* (a bumblebee mimic) -1.7, plain flies -3.4 to -3.5. Within-species SD for the mimics is about 0.6, so there is spread to explain.

## Hypotheses

Let `share` = log of (yellowjacket observations / Insecta observations) in the cell, `ratio` = log of (mimic observations / yellowjacket observations), `T` = summer temperature. All standardised.

The model, fitted to every scored mimic photo:

```
W ~ species + month + T + share + (1 | cell)
```

Confidence intervals come from a block bootstrap over 6 by 6 degree blocks (1,000 draws), so neighbouring cells are not counted as independent evidence.

- **H1 (main).** The `share` slope is positive and its 95% CI excludes zero.
- **H1-control.** The same model fitted to plain flies has a `share` slope whose CI includes zero, and the mimic slope minus the plain-fly slope has a CI above zero. If plain flies also look more wasp-like where wasps are common, the effect is about how people photograph insects in those places, not about evolution, and H1 is counted as failed.
- **H2 (Batesian frequency dependence).** With `ratio` in place of `share`, the slope is negative and the CI excludes zero. Mimics should be poorer copies where they outnumber their models.
- **H3 (species agree).** In a model with a separate `share` slope per species, more than half of the species with at least 15 cells have a positive slope (sign test, one-sided p < 0.05).
- **H4 (hornets, secondary).** Hornet-likeness (a second probe, hornet vs plain fly) of *V. zonaria* and *M. crabroniformis* rises with hornet share.

## Known-answer checks

These must pass before the hypotheses mean anything.

- **K1 (Volucella bombylans).** This bumblebee mimic comes in a red-tailed form that copies *Bombus lapidarius* and a white-tailed form that copies white-tailed bumblebees. Edmunds & Reader (2014) found the red-tailed form is commoner where red-tailed bumblebees are commoner. Pipeline version: classify each photo's form, then regress the red-tailed share per cell on the log ratio of *B. lapidarius* to (*B. terrestris* + *B. lucorum* + *B. hortorum*) observations, using cells with at least 10 photos. Passes if the slope is positive with a block-bootstrap CI above zero. The pilot showed iNaturalist observers already identify some photos to form (*V. b. bombylans*, red tail; *V. b. plumata*, white tail; *V. b. haemorrhoidalis*, yellow bands and red tail). Those observer labels train a logistic probe on the same embeddings (red tail = *bombylans* + *haemorrhoidalis*, white tail = *plumata*), which then labels the rest. The probe must reach at least 90% accuracy on held-out observer-labelled photos (5-fold CV) before it is used. Observer-labelled photos keep their own label.
- **K2 (species ranking).** Species-mean W should rank like the expert similarity scores of Leavey et al. (2021) for the species both studies share. Passes if Spearman rho > 0 with one-sided p < 0.05. Skipped and reported as skipped if those per-species scores cannot be obtained.
- **K3 (thermal colour).** Several of these hoverflies are darker when they develop in the cold. W should rise with `T` in the H1 model. This is a sensitivity check: it shows W can see within-species change at all.

## What would make the test uninformative

- If |correlation| between `share` and `T` across cells exceeds 0.7, the two cannot be separated and H1 is reported as uninformative, whatever its sign.
- If K1 fails, a null H1 is reported as "pipeline could not detect a known mimicry map", not as evidence against the hypothesis.

## Changes made before any results (2026-11-14)

Scoring 107,632 photos would take about 10 hours on this CPU, so before any photo was scored:

- The per-species-per-cell cap drops from 60 to 30 (the per-observer cap stays at 5).
- Species-cells with fewer than 10 sampled photos are not scored, since they could never enter the analysis.
- The yellowjacket and hornet pools are cut to 4,000 random photos each, still split 50/50 into training and held-out.
- K2 is skipped: Dryad now refuses scripted downloads, and the author chose to skip it rather than fetch the file by hand.

That leaves 56,808 photos: 37,332 mimics, 4,375 hornet mimics, 4,961 plain flies, 2,140 *V. bombylans*, 4,000 yellowjackets and 4,000 hornets.

## Changes after this point

Anything changed after the first geography-linked number is seen goes in a dated "Deviations" section below, with the reason.

## Deviations

**2026-11-14, dry run on scrambled locations.** Before the real run, the whole pipeline was run on the first 13,824 scored photos with each photo's cell shuffled within its role (`MIMIC_DRYRUN=1`), to find bugs without seeing real results. It found two:

1. **Fly control was starved.** Only the held-out half of plain flies was scored, and with at most 30 photos per cell almost no fly species-cell kept 10. Fix: a mirror probe trained on the other half scores the training-half flies, so every fly gets an out-of-sample score (cross-fitting). Mimics still use the pre-registered probe. With full data this gives 3,323 fly photos in 83 cells.
2. **K1 was not scrambled.** The K1 code read photo locations straight from the sample file, so the dry run showed one real-location K1 number on about a quarter of the data: slope -0.05, CI -0.25 to +0.21, 15 cells. This is a known-answer check, not a hypothesis, and nothing was changed in response to it, but it is reported here because it was seen. The code now scrambles K1 in dry runs too.

The form classifier for K1 reached 96.5% cross-validated accuracy on 200 observer-labelled photos in the dry run, above the 90% bar.

**2026-11-15, solver replaced after the first real run.** The first real run gave point estimates near zero but absurdly wide intervals (H1 share slope -0.031, CI -0.34 to +0.65; fly control CI -1.6 to +2.9). Checking 40 resamples by hand showed why: on about three quarters of block-bootstrap resamples, statsmodels' `mixedlm` optimiser collapsed the cell variance to zero and returned slopes up to 20 times larger than an ordinary regression on the same resample. The H2 point estimate (1e-13) was the same failure. An earlier `try/except` had also been hiding that `mixedlm` raised a singular-matrix error on the synthetic test data, so those tests had been checking the fallback, not the model.

Fix: the same model, `W ~ species + month + T + share + (1 | cell)` by REML, is now fitted by an exact solver (`ri_fit` in `src/analysis.py`). With a single random intercept the likelihood depends on one number, so it is found by a bounded one-dimensional search. Checks: it reproduces `mixedlm` on the full real data, where `mixedlm` did converge (share -0.0306, T +0.0203, variance ratio 0.00802 in both); it matches a brute-force dense-matrix GLS and REML calculation in the tests; and it recovers planted slopes and a planted variance ratio. The model, the data, the bootstrap scheme and the pass rules are unchanged. The first run's output is kept in `results/first_run_broken_solver/`.

Because the point estimates were seen before this fix, the fix was judged only on numerical grounds (agreement with the reference fits above), not on what it does to the conclusions.
