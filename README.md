# Mimic Map

A hoverfly can't sting. But many of them are yellow and black like a wasp, so birds leave them alone. It's a clever disguise.

It only works, though, if the birds have met real wasps before. So here's a prediction: **where there are more wasps, hoverflies should look more like wasps.** I tested it with about 109,000 photos from all over Europe. **I found no sign of it.**

![Where hoverflies look more or less like wasps](figures/01_mimic_map.png)

## How do you measure "looks like a wasp"?

**1. Photos.** On iNaturalist, people upload pictures of animals with the place and date. I took hoverflies, wasps and ordinary flies.

**2. A score.** An AI model that knows a lot about living things (BioCLIP) turns each photo into a list of numbers. Then I train a simple classifier to tell wasps from ordinary flies. It has never seen a hoverfly.

**3. Now show it hoverflies.** The more it thinks "wasp", the better the disguise.

The score makes sense: species that experts call good mimics come out close to the wasps.

![The order of species on the scale from fly to wasp](figures/02_ladder.png)

**4. Compare places.** I divided Europe into squares and worked out what share of all insects seen there were wasps. Shares are fairer than counts, because some regions simply have more people taking photos.

## What I found

**Nothing.** Between places with few and many wasps, the average hoverfly changes by less than 2% of the normal difference between two flies of the same species.

**Then I tried again, better.** Maybe hoverflies that migrate across Europe mix everything up? So I compared species that travel with species that stay. No difference there either.

## Why I'm careful with this result

I'd built in a check with a known answer. One hoverfly copies bumblebees and comes in two colours. A study in Britain had shown that each colour is more common where its own bumblebee lives. My method should be able to see that. **It couldn't,** in either round.

So I can't say "hoverflies don't adapt to their wasps". I can only say: with photos like these, and squares of 100 to 200 km, I don't see it. Maybe it happens at the scale of a single valley.

## Try it yourself

```bash
git clone https://github.com/ralegionc/mimic-map
cd mimic-map
pip install -r requirements.txt pytest
python -m http.server 8000 --directory docs
```

Then open http://localhost:8000 and move the mouse over the squares. To run the tests, use `python -m pytest tests`.

The full study needs many hours, because an AI model looks at every photo. The steps are in the technical write-up.

## What it can't tell you

- **A photo isn't what a bird sees.** Birds see other colours, and the fly is moving.
- **Photos are noisy.** Two pictures of the same fly don't get quite the same score.
- **People photograph what they like,** so the photos aren't a fair sample.

## Finding your way around the code

| File | What it does |
|---|---|
| `src/analysis.py` | The tests of the first round |
| `src/r2_score.py` | Gives photos their score |
| `src/r2_cells.py` | Divides Europe into squares |
| `src/analysis_r2.py` | The tests of the second round |
| `src/figures.py` | Draws the maps |

Start with `analysis.py`.

## Want the details?

The [technical write-up](docs/TECHNICAL.md) has both rounds, and [PREREGISTRATION.md](PREREGISTRATION.md) and [PREREGISTRATION_R2.md](PREREGISTRATION_R2.md) were written before each.
