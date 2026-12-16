# CHNS Coffee Consumption and Social Stratification in China, 1993-2011

A reproducible Python replication package for an MSDA7005 group project that
asks how coffee consumption is socially distributed in China, and whether
those social gradients differ by age.

- **Research question 1 (RQ1).** Are income, education, occupation and urban
  residence associated with individual coffee consumption?
- **Research question 2 (RQ2).** Do these associations vary across age groups?

Everything in `outputs/` is regenerated from the bundled analysis file with a
single command; no manual steps or external downloads are needed.

---

## 1. How to install and run

Tested on Windows 11 with Python 3.11-3.14; it also runs on macOS and Linux.

```bash
# 1. Clone the repository (or download the ZIP and unzip it)
git clone https://github.com/YOUR-GITHUB-USERNAME/chns-coffee-replication.git
cd chns-coffee-replication

# 2. Create and activate a virtual environment (optional but recommended)
python -m venv .venv
# Windows (PowerShell / cmd):
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

# 3. Install dependencies
python -m pip install -r requirements.txt

# 4. Run the full replication (takes about 10-20 seconds)
python run_all.py
```

Expected final lines:

```
All done. Results are in ./outputs
  tables/  T01-T09 CSV files
  figures/ F01-F07 PNG files
  rq1_summary.txt, rq2_summary.txt
```

### Individual steps

```bash
python -m src.descriptive        # tables T01-T05 and figures F01-F07
python -m src.rq1_models         # T06 + outputs/rq1_summary.txt
python -m src.rq2_heterogeneity  # T07-T09 + outputs/rq2_summary.txt
python run_all.py                # all of the above in order
```

### Optional: rebuild the analysis file from the raw CHNS files

The raw CHNS SAS files are not redistributed. If you have them (see
`data/README.md`), put them under `data/raw/` and run:

```bash
python run_all.py --clean
```

The cleaning step needs the extra packages `pyreadstat` and `pyarrow`
(`pip install pyreadstat pyarrow`). Without the raw files, skip this step:
the cleaned analysis file is already included.

### Requirements

- Python 3.11 or newer
- `pandas>=2.0`, `numpy>=1.26`, `matplotlib>=3.8`, `scipy>=1.11`,
  `statsmodels>=0.14` (installed by `pip install -r requirements.txt`)

---

## 2. Repository structure

```
chns-coffee-replication/
├── README.md                     # this guide
├── requirements.txt
├── LICENSE                       # MIT (code only; CHNS data keeps its own terms)
├── run_all.py                    # one-command pipeline
├── data/
│   ├── README.md                 # data source, provenance and variable notes
│   └── chns_coffee_clean.csv     # analysis-ready person-wave file (67,397 x 45)
├── src/
│   ├── __init__.py
│   ├── chns_utils.py             # loading, recodes, Wilson interval
│   ├── clean_chns.py             # raw CHNS SAS files -> analysis file (optional)
│   ├── descriptive.py            # descriptive tables and figures
│   ├── rq1_models.py             # logistic models M1-M3, cluster-robust SE
│   └── rq2_heterogeneity.py      # interaction + stratified models by age
├── outputs/                      # generated results (tables, figures, summaries)
│   ├── tables/                   # T01-T09 .csv
│   ├── figures/                  # F01-F07 .png
│   ├── rq1_summary.txt
│   └── rq2_summary.txt
└── docs/
    └── replication_report.md     # short report (the submitted report is .docx)
```

---

## 3. Data

- **Source.** China Health and Nutrition Survey (CHNS), waves 1993, 1997,
  2000, 2004, 2006, 2009 and 2011 (public-use files distributed through the
  UNC Carolina Population Center; see <https://www.cpc.unc.edu/projects/china>).
- **Analysis file.** `data/chns_coffee_clean.csv` contains 67,397 person-wave
  records nested in 23,629 individuals, 8,252 households and 310 communities.
  It is the cleaned file produced by `src/clean_chns.py` and used for the
  group presentation.
- **Key variables.** `coffee_use` (1 = drinks coffee, from questionnaire item
  U37), `coffee_freq` (U38, past-30-day frequency, drinkers only),
  `coffee_cups` (U39, cups per day, drinkers only), `log_income` (log
  household income per capita), `edu` (1-4), `occup` (8 categories), `urban`
  (1 = urban), `age`, `female`, `WAVE`, `COMMID`, `age_group`.
- **Why 67,397?** The person-wave file keeps adults (18+) with non-missing
  outcome, income, education, occupation, urban residence, age and gender.
  Waves 1989, 1991 and 2015 are not used: U37 was not asked in those waves.
- **Ethics.** The bundled file contains only de-identified survey variables;
  no names or addresses are present. The data remain subject to the CHNS data
  use terms and are included solely for course replication.

---

## 4. What the code reproduces

| Script | Outputs | Content |
| --- | --- | --- |
| `src/descriptive.py` | T01-T05, F01-F07 | Consumption rate by wave with Wilson 95% CIs; frequency and cups among drinkers; drinkers vs mean cups over time; age composition and age-specific rates |
| `src/rq1_models.py` | T06, T06b | Logistic models M1-M3 with cluster-robust SE (COMMID) + 4 robustness checks |
| `src/rq2_heterogeneity.py` | T07-T09 | GLM (logit) age x social-gradient interaction model, LR and joint Wald tests, stratified models, joint descriptive rates |

All model code reproduces the original analysis scripts written by the group
members responsible for RQ1 and RQ2 (refactored only to the package's
`data/` -> `outputs/` layout and to a common `run()` entry point).

### Key results (all values printed by `run_all.py`)

**Descriptive**

- Overall consumption rate: **2.51%** (95% CI 2.39-2.63), 1,691 drinkers among
  67,397 person-wave records.
- By wave: **1.23%** in 1993 to **5.96%** in 2011 (about **4.9x**); drinkers
  rose from 96 to 753.
- Among drinkers: **86.05%** drink one cup per day, mean **1.32** cups/day;
  **13.61%** self-reported drinkers had none in the past 30 days.
- Mean cups per drinking day barely moved (1.19 in 1993 vs 1.17 in 2011):
  diffusion is extensive but shallow.
- Ageing sample: 18-34 share fell from 36.84% to 16.66%, 55+ rose from 22.15%
  to 41.85%. Rates by age group: 4.32% (18-34), 2.42% (35-54), 1.20% (55+);
  in 2011, 13.82% vs 2.74%.

**RQ1 (logistic odds ratios, cluster-robust SE)**

- Income (log) OR falls from **2.56** (M1) to **1.72** (M2) to **1.56** (M3).
- M3: college+ vs primary OR **5.17**; white-collar vs agriculture OR **4.61**;
  urban vs rural OR **1.80**; age OR 0.96 per year; female OR 1.07 (ns);
  2011 vs 1993 OR **1.99**.

**RQ2 (heterogeneity by age)**

- Overall likelihood-ratio test for the 14 interaction terms: **LR = 31.70,
  df = 14, p = .0044**.
- Joint Wald tests: urban x age **p = .0066**; occupation x age p = .048;
  income x age p = .783; education x age p = .633.
- Stratified odds ratios (18-34 / 35-54 / 55+): income 1.48 / 1.64 / 1.72;
  education 1.69 / 1.69 / 1.74; urban 1.47 / 1.87 / 2.22; white-collar vs
  manual 1.21 / 1.90 / 0.68; agriculture vs manual 0.31 / 0.38 / 0.35.

### Notes on fidelity to the original group analysis

- Every table and figure regenerates the numbers shown in the group's slides
  and report (to two decimals), because the RQ1 and RQ2 scripts are the
  group members' own code, reproduced here as-is (see above).
- The RQ2 model is a GLM with a logit link, standard errors clustered by
  individual (IDind), controlling for wave, province (T1), sex and
  group-mean-centred age; occupation is collapsed to five categories
  (1-4 kept, 5-8 -> "other / not working"). This specification yields exactly
  the reported LR = 31.70 (df = 14, p = .0044).

---

## 5. License and citation

- Code: MIT License (see `LICENSE`).
- Data: CHNS public-use data, subject to the CHNS data-use agreement; not
  covered by the MIT license.
- If you use this package, cite: China Health and Nutrition Survey (CHNS),
  Carolina Population Center, University of North Carolina at Chapel Hill,
  and the accompanying course project report.
