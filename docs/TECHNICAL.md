# Mimic Map: technical write-up

For a plain-language introduction, start with the [README](../README.md).

**Do hoverflies look more like wasps in places where wasps are common? I pre-registered the test twice, scored about 109,000 photos, and the answer is no both times. Round 2 asked whether stay-at-home species track their wasps while migrants do not. They do not either.**

![Mimic Map](../figures/01_mimic_map.png)

Interactive version (round 1, 2° squares): open `docs/index.html` through a local server (`python -m http.server --directory docs`) and hover over any square.

## The idea

Many harmless hoverflies wear the yellow and black of stinging wasps. Birds learn to leave that pattern alone by getting stung. So the disguise should only pay where wasps are common enough for the local birds to have learned the lesson. Where wasps are rare, a good copy protects nobody, and selection for it should relax.

That gives a prediction you can test with a map: within one hoverfly species, flies should look more wasp-like in places where wasps make up a bigger share of the insects.

Published work has scored how good each hoverfly *species* is as a mimic (Taylor et al. 2016, Leavey et al. 2021). I could not find a test of whether a species varies from place to place with its model.

## What I did

1. **Photos.** Every research-grade iNaturalist record in Europe with an open-licence photo for 20 wasp-mimicking hoverflies, 2 hornet mimics, 5 wasp species, 4 plain flies and one bumblebee mimic: about 300,000 records. I capped the sample at 30 photos per species per 2° square and 5 per photographer, so no keen observer or country dominates. That left 56,805 photos.
2. **A wasp-likeness score.** A logistic probe on BioCLIP image embeddings learns to tell yellowjackets from plain flies (held-out AUC 0.9999). Its output for any other photo is the score: high means "looks like a wasp", low means "looks like a fly". Hoverflies were never in training.
3. **How common wasps are.** Yellowjacket records as a share of all insect records in each square, which corrects for how many people were looking.
4. **The test.** `score ~ species + month + summer temperature + wasp share + (1 | square)`, with confidence intervals from a block bootstrap over 6° blocks so neighbouring squares do not count as independent evidence.

The hypotheses, the model, the controls and the pass rules were written in [PREREGISTRATION.md](../PREREGISTRATION.md) before any photo was linked to a place. I also ran the whole pipeline once with photo locations shuffled, to catch bugs without seeing the answer.

## The score works as a ruler

![Ladder](../figures/02_ladder.png)

The probe only ever saw wasps and plain flies, yet it lines the hoverflies up between them in an order a hoverfly person would recognise: *Chrysotoxum*, *Temnostoma* and *Spilomyia* near the wasps, *Episyrphus* and *Scaeva* in the middle, and the bumblebee mimic *Volucella bombylans* down with the flies.

## Results

![Scorecard](../figures/04_scorecard.png)

| Test | Prediction | Result | 95% CI | Verdict |
|---|---|---|---|---|
| H1 wasp share | positive slope | -0.031 | -0.074 to +0.013 | failed |
| Plain flies, same test (control) | zero | +0.071 | -0.026 to +0.192 | zero, as it should be |
| H2 mimics per wasp | negative slope | -0.011 | -0.054 to +0.036 | failed |
| H3 species agree | most slopes positive | 5 of 18 | sign test p = 0.98 | failed |
| H4 hornet mimics vs hornets | positive slope | +0.021 | -0.080 to +0.088 | failed |
| K1 known answer: bumblebee forms | positive slope | -0.037 | -0.109 to +0.052 | failed |
| K2 known answer: species ranking | | | | skipped (data behind a login) |
| K3 known answer: warmth | positive slope | +0.020 | -0.019 to +0.074 | failed |

Slopes are in score units per standard deviation of the predictor. For scale, flies of one species differ from each other by about 1.8 units.

**Every prediction failed, and the main one failed tightly.** Going from a square with few wasps to one with many (two standard deviations) moves the average hoverfly by at most +0.03 units. That is under 2% of the ordinary difference between two flies of the same species. Wasp share and temperature correlate at -0.52 across squares, below the 0.7 line I set for calling the test uninformative.

The species-by-species picture leans the wrong way if anything: 13 of 18 species have a negative slope, led by three of the best mimics (*Chrysotoxum bicinctum*, *C. cautum*, *Xanthogramma pedissequum*). That is not significant (two-sided p = 0.10) and I did not predict it.

![Species](../figures/05_species.png)

## The known-answer check failed too

![Volucella](../figures/03_volucella.png)

*Volucella bombylans* comes in a red-tailed form and a white-tailed form, each copying a different bumblebee. Edmunds & Reader (2014) found across 52 British sites that the red-tailed form is commoner where red-tailed bumblebees are commoner. I planned to use this as proof the pipeline can see a real mimicry map.

It could not. The form classifier is good (96% against 779 photos that iNaturalist users had already labelled by form), but across 90 squares the share of red-tailed flies does not follow the share of red-tailed bumblebees: slope -0.04, CI -0.11 to +0.05.

By the rule I set in advance, that changes how the main result reads. It is **"no signal found with this kind of data at this scale"**, not "hoverflies do not track their models". A 2° square is about 200 km across, the original study compared sites within one country, and record counts are a rough stand-in for what a bird meets in a hedge.

## Is the score blind, or is there nothing there?

These checks were run after seeing the results, so they are exploratory.

![Diagnostics](../figures/07_diagnostics.png)

- **Two photos of the same fly agree** (r = 0.55 after removing species, 700 flies). The score sees individuals, with a lot of photo noise on top.
- **The score follows the seasons.** Within a species, flies photographed in February score 0.65 units lower than July ones, and the curve is smooth across all twelve months. Several of these hoverflies are known to develop darker in the cold, which fits. The swing (0.78 units from February to September) is about 30 times the most that wasp share could explain.
- **Place barely matters.** Species explains 41% of the variation in the score. Which 2° square a fly was in explains 0.5%.

So the instrument can detect a within-species signal when there is one. What it finds is that a hoverfly in Portugal and one in Finland look alike once species and month are accounted for.

The gallery below shows why the photo noise is large. The lowest-scoring photos of one species are side views and odd angles. The highest are clean top-down shots. The score is partly a measure of how the fly was photographed.

![Gallery](../figures/06_gallery.png)

One caution on the seasonal curve: summer temperature across squares (K3) showed nothing, so the season effect is not simply "warm equals paler". Month could also carry sex ratio or lighting.

## Round 2: more photos per fly, finer squares, residents vs migrants

Round 1 left two loose ends: each fly was scored from one photo, and the known-answer check failed. So I wrote a second pre-registration ([PREREGISTRATION_R2.md](../PREREGISTRATION_R2.md)) before linking any new score to a place, and changed three things:

1. **Up to 3 photos per fly**, averaged, keeping only top-down views where possible. A second probe, trained on 300 photos I labelled by hand without seeing scores or places, picks out good views (cross-validated AUC 0.82).
2. **1° squares** instead of 2°, plus 0.5° squares in Britain, closer to the scale of the original bumblebee study.
3. **A new main test.** Local adaptation needs flies to stay local. *Episyrphus balteatus*, *Eupeodes corollae* and *Scaeva pyrastri* migrate across Europe every year (radar work by Wotton et al. 2019). Ten other mimics have no known migration. The prediction: residents look more wasp-like where wasps are common, migrants do not.

![Round 2 scorecard](../figures/08_r2_scorecard.png)

| Test | Prediction | Result | 95% CI | Verdict |
|---|---|---|---|---|
| G1 photo reliability | 0.70 or more | 0.59 | | target missed |
| K1-R2 bumblebee forms, Europe 1° (gate) | positive slope | +0.039 | -0.032 to +0.111 | failed |
| K1-GB same, Britain 0.5° | positive slope | -0.091 | see below | failed |
| H5 residents | positive slope | -0.052 | -0.136 to +0.052 | failed |
| Migrants (no prediction) | | -0.027 | -0.063 to +0.012 | |
| H6 residents minus migrants | positive | -0.025 | -0.107 to +0.073 | failed |
| H1-R2 all 20 mimics at 1° | positive slope | -0.064 | -0.105 to -0.023 | failed, wrong sign |
| Plain flies (control) | zero | +0.040 | -0.071 to +0.175 | zero, as it should be |
| Residents minus plain flies | positive | -0.092 | -0.250 to +0.068 | failed |
| Sensitivity: unclassified species counted as migrants | | +0.014 | -0.062 to +0.103 | |

**The extra photos barely helped.** Two good top-down photos of the same fly agree at r = 0.59, up from 0.55. But only 62% of flies have even one good view, and the typical fly has just one, so the score is about as noisy as before.

**The gate failed again**, so by the rule set in advance every hypothesis above is labelled uninformative. With all 3,557 bumblebee-hoverfly records kept and 1° squares, the red-tailed form is not commoner where red-tailed bumblebees are. In Britain the slope points the wrong way. The planned interval there (-0.59 to -0.05) cannot be trusted, because Britain falls into only 3 of the 6° bootstrap blocks. With 1° blocks (not planned) it is -0.31 to +0.06.

![Round 2 known answer](../figures/10_r2_volucella.png)

**Residents do not track wasps, and they do not differ from migrants.** Both groups sit near zero, slightly negative. Of the ten residents with enough squares, *Dasysyrphus albostriatus* and *Xanthogramma pedissequum* lean positive and *Chrysotoxum bicinctum* leans strongly negative, as it did in round 1.

![Residents vs migrants](../figures/09_r2_groups.png)

**All mimics together came out negative, with an interval below zero.** Taken at face value, hoverflies look slightly *less* wasp-like where wasps are a bigger share of the insects. Checks added after seeing this (exploratory, point estimates only):

- It is not photo angle. Adding each fly's best pose probability changes the slope from -0.064 to -0.065, and good-view flies alone give -0.076.
- It is mostly geography. Adding latitude and longitude shrinks it to -0.025, so the negative slope rides on a broad gradient across Europe that wasp share happens to follow.
- Dropping Britain and the Low Countries (28% of the flies) gives -0.047.

So I read it as a regional pattern in how the flies look, not as wasps making mimics worse.

One bug was found after the results: the share vs temperature correlation was printed from pandas' transpose of the table instead of the temperature column (+0.52). The correct value is -0.34. Nothing else used it, and it is logged in the round 2 pre-registration.

## What I think it means

After round 1 I thought migration might flatten the map: if genes and birds both mix over hundreds of kilometres, a species ends up with one pattern tuned to the average of Europe. Round 2 tested that directly, and the species that stay put look no more locally tuned than the ones that fly across the continent.

Two readings remain, and this data cannot pick between them. Either the selection is real but works at the scale of a hedge or a valley, far below anything record counts can measure. Or the method is too blunt: it also missed the one pattern that is known to exist, the bumblebee hoverfly forms, at both scales I tried. The fair summary is that wasp-likeness in European hoverflies does not follow wasps at the scale of 100 to 200 km, and that citizen-science photos are not yet sharp enough to say what happens below it.

## What went wrong along the way

- **A broken solver nearly produced a wrong report.** The first real run gave sensible point estimates with absurd intervals (H1: -0.34 to +0.65). On about three quarters of bootstrap resamples the statsmodels mixed-model optimiser collapsed and returned slopes up to 20 times too large. A `try/except` had also been hiding that it failed outright on my synthetic tests. I replaced it with an exact solver for the same model, checked against statsmodels on the full data (identical to four decimals) and against a brute-force matrix calculation. The first run is kept in `results/first_run_broken_solver/`.
- **The dry run caught two bugs**: the plain-fly control had almost no data, and the known-answer check was not being shuffled, so I saw one partial real number early. Both are logged in the pre-registration.
- **Sample size was cut before scoring** (cap 60 to 30 per species-square) because there is no GPU on this machine. Photos were streamed and discarded since the disk had under 5 GB free.

## Limits

- iNaturalist records are not abundance. Wasps are easy to notice and plain flies are not.
- Each fly is one to three photos from uncontrolled angles, and most flies have only one good view. The score is still about half fly, half photograph.
- The probe measures "wasp-like to a vision model", not "wasp-like to a bird".
- 2° squares may be too coarse for local selection and too fine for good counts.
- The centre crop was chosen by one rule in a 1,050-photo pilot. No other score was tried.

## Reproduce

```
pip install -r requirements.txt
python src/collect.py all      # metadata, counts, climate (about 5 hours, mostly waiting on the iNaturalist API)
python src/score.py            # stream and embed 56,808 photos (about 4 hours on CPU, resumable)
python src/analysis.py         # probes, checks, hypotheses, 1,000 bootstrap draws
python src/explore.py          # exploratory diagnostics
python src/figures.py && python src/fig_diag.py && python src/webpage.py
pytest tests

# round 2
python src/r2_fetch.py         # every open-licence photo per record, plus bumblebee and wasp records
python src/r2_score.py sample && python src/r2_score.py embed   # about 3.5 hours on CPU, resumable
python src/r2_cells.py         # 1 and 0.5 degree squares (Open-Meteo allows about 400 calls a day here)
python src/analysis_r2.py      # reliability only, no place-linked numbers
python src/analysis_r2.py --geo
python src/figures_r2.py
```

`MIMIC_DRYRUN=1` before `analysis.py` shuffles photo locations so the code can be tested blind.

The 18 tests include planted-effect recovery, a dense-matrix check of the solver, and the sampling caps.

## Sources

- Photos and counts: iNaturalist contributors, research-grade records, open licences. Photo credits for the gallery are in `figures/06_gallery_credits.txt`.
- BioCLIP: Stevens et al. 2024, `imageomics/bioclip`.
- Temperature: ERA5 via the Open-Meteo archive API.
- Coastlines: Natural Earth.
- Migration: Wotton et al. 2019, *Current Biology*; Doyle et al. 2020, *Proc. R. Soc. B*.
- Edmunds & Reader 2014, *Evolution* 68: 827. Taylor et al. 2016, *American Naturalist*. Leavey et al. 2021, *Evolution* 75: 2802.
