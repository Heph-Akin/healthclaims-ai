# HealthClaims Intelligence

Ranks healthcare providers whose claims look unlike their peers'.

**Pipeline demonstration on synthetic data. It does not detect fraud, and no result here says anything about a real provider.**

## Question

With no fraud labels, can an unsupervised detector find providers whose billing was deliberately altered,
better than one simple rule on mean payment?

## Results

Outpatient claims, 1,079 held-out providers, 22 given a planted behaviour in each of 30 draws.

| Detector | Average precision | Precision in top 50 | Recall in top 100 |
| --- | --- | --- | --- |
| Local outlier factor (chosen on development providers) | 0.23 | 0.17 | 51% |
| Largest robust z | 0.16 | 0.14 | 40% |
| Payment rule (baseline) | 0.13 | 0.10 | 27% |
| PCA residual | 0.07 | 0.09 | 29% |
| Isolation forest | 0.07 | 0.08 | 32% |

Gain over the baseline: 0.10 average precision (95% range over draws 0.01 to 0.21). The range reflects which
providers were planted and how, not sampling of providers. With 22 planted, precision in the top 50 cannot exceed 0.44.

![Held-out comparison](docs/figures/outpatient/test_comparison.png)

Inpatient claims (242 held-out providers, only 5 planted per draw, so very noisy): local outlier factor 0.63
against 0.26 for the baseline (gain 0.37, range 0.04 to 0.70).

## Where it fails (outpatient, planted providers found in the top 50)

| Behaviour | Mild | Moderate | Strong |
| --- | --- | --- | --- |
| Inflated payments | 59% | 94% | 100% |
| Code stuffing | 4% | 30% | 98% |
| Extra visits | 4% | 16% | 31% |
| Duplicate claims | 7% | 11% | 25% |

Duplicate claims should be the easiest to spot: no development provider has any repeated claim. The scaler gives a
constant feature a scale of 1, so a large share of duplicates looks like a small change. This was noticed after the
held-out scores, so nothing was changed. A fix needs a fresh test.

## Data

[CMS 2008-2010 DE-SynPUF](https://www.cms.gov/data-research/statistics-trends-and-reports/medicare-claims-synthetic-public-use-files/cms-2008-2010-data-entrepreneurs-synthetic-public-use-file-de-synpuf/de10-sample-1),
Sample 1 inpatient and outpatient claims. Public synthetic data. Raw files are not committed.

## Method, fixed before scoring (`src/healthclaims/config.py`)

- One profile per provider: 13 volume, payment, coding and repetition features.
- Outpatient providers need 30 claims, inpatient 20. 30% of providers are held out by a hash of their number.
- Detectors are fitted on unaltered development providers. The one with the best average precision there is chosen.
- Four behaviours are planted at three strengths into a random 2% of providers. Held-out draws use new seeds.

## Run

```bash
pip install -e ".[dev]"
pytest
python -m healthclaims.run --outpatient <outpatient.csv> --inpatient <inpatient.csv>
Rscript r/validate_features.R <outpatient.csv> results/outpatient_test_features.csv   # independent check in R
```

See [MODEL_CARD.md](MODEL_CARD.md) and [DATA_CARD.md](DATA_CARD.md).

## AI assistance

Written with help from Claude (Anthropic).

## Licence

Code: MIT. The data are not part of this repository.
