# Replication report: coffee consumption and social stratification in China

This note records what the package reproduces, how far it matches the group's
submitted results, and where the two differ. All numbers below are printed by
`python run_all.py`.

## 1. Data and sample

- Source: China Health and Nutrition Survey (CHNS), waves 1993-2011.
- Analysis file: `data/chns_coffee_clean.csv`, produced by the group's
  data-cleaning member's original `clean_chns.py` (bundled as
  `src/clean_chns.py`) from the raw CHNS SAS files (not redistributed).
- Sample: 67,397 person-wave records (adults 18+, complete on outcome and all
  covariates), 1,691 coffee drinkers; overall consumption rate 2.51%
  (95% CI 2.39-2.63).
- Outcome: `coffee_use` (1 = drinks coffee, CHNS questionnaire item U37).
  `coffee_freq` (U38) and `coffee_cups` (U39) are observed among drinkers only.

## 2. What each script does

| Script | Outputs | Method |
| --- | --- | --- |
| `src/descriptive.py` | T01-T05, F01-F07 | Rates with Wilson 95% CIs by wave; frequency and cups distributions among drinkers; age composition and age-specific rates |
| `src/rq1_models.py` | T06, T06b | Logistic regressions M1-M3; standard errors clustered by community (COMMID); odds ratios with 95% CIs; four robustness checks |
| `src/rq2_heterogeneity.py` | T07-T09 | GLM (logit) age-group (18-34 / 35-54 / 55+) x social-gradient interaction model, likelihood-ratio test and joint Wald tests; stratified models per age group; joint descriptive rates |

## 3. Comparison with the submitted presentation

### Descriptive results: exact match

The wave-specific rates (1.23% in 1993 rising to 5.96% in 2011), the distribution
of drinking frequency among drinkers (86.05% one cup per day; 13.61% no cups in
the past 30 days), and the mean cups per drinking day (about 1.19, essentially
flat over time) reproduce the numbers shown on the group's slides to two
decimals.

### RQ1: exact match on direction and magnitude

With cluster-robust standard errors by community:

| Term | M1 OR | M2 OR | M3 OR |
| --- | --- | --- | --- |
| Log household income per capita | 2.56 | 1.72 | 1.56 |
| College or above (vs primary) | - | 12.61 | 5.17 |
| White-collar (vs agriculture) | - | 5.31 | 4.61 |
| Urban residence (vs rural) | - | - | 1.80 |
| Age (per year) | - | - | 0.96 |
| Female (vs male) | - | - | 1.07 (ns) |
| Wave 2011 (vs 1993) | - | - | 1.99 |

The attenuation of the income odds ratio as education and occupation enter the
model (2.56 -> 1.72 -> 1.56) matches the argument that cultural capital and
occupational position absorb much of the income gradient.

### RQ2: exact match (original member code)

The RQ2 model reproduces the group member's original `RQ2_analysis.py` exactly.
It is a generalised linear model with a logit link, standard errors clustered by
individual (IDind), controlling for wave, province (T1), sex and
group-mean-centred age; occupation is collapsed to five categories (1-4 kept,
5-8 -> "other / not working"). The reported statistics are recovered to two
decimals:

| Test | Submitted report | This package |
| --- | --- | --- |
| Overall likelihood-ratio test (14 interaction terms) | LR = 31.70, df = 14, p = .0044 | LR = 31.70, df = 14, p = .0044 |
| Urban x age group (joint Wald) | p = .0066 | p = .0066 |
| Occupation x age group (joint Wald) | p = .048 | p = .048 |
| Income x age group | p = .78 | p = .78 |
| Education x age group | p = .63 | p = .63 |

Stratified odds ratios (18-34 / 35-54 / 55+): income 1.48 / 1.64 / 1.72;
education 1.69 / 1.69 / 1.74; urban 1.47 / 1.87 / 2.22; white-collar vs manual
1.21 / 1.90 / 0.68; agriculture vs manual 0.31 / 0.38 / 0.35. The substantive
conclusion is unchanged: urban and occupational gradients differ across age
groups (the urban gradient is steepest at 55+, and occupational differences
narrow mainly at 55+), whereas the income and education gradients are
essentially the same in all three age groups.

## 4. Reproducibility notes

- Running `python run_all.py` regenerates every file in `outputs/` from the
  bundled CSV in about 20 seconds; no network access is needed.
- A fresh clone was tested on Windows 11 with Python 3.11.
- Random number generation is not used; results are deterministic.
