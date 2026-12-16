# Simulation-based Bayesian inference for diagnosis with language models

Code, data and an interactive demonstrator for *Language models as simulators for Bayesian diagnostic inference that updates with clinical evidence* (Mridul Sharma and Sreenath Madathil).

A language model is used as a simulator: given the name of a candidate diagnosis, it writes descriptions of patients with that diagnosis. Approximate Bayesian computation (ABC) then weights each candidate by an explicit prior and by how often its simulated descriptions fall close to the observed case in a text-embedding space. The result is a posterior over the diagnostic panel, and the acceptance tolerance measures how well the best candidate fits the case.

**Interactive demonstrator:** https://sharmam-dev.github.io/abc-diagnosis/ (an illustration of the sampler with a small template simulator; it does not run a language model).

## Contents

| Path | Description |
|---|---|
| `src/msmc.py` | M-SMC: sequential Monte Carlo ABC over diagnostic labels |
| `src/dsmc.py` | D-SMC: sequential Monte Carlo ABC over class-probability vectors (Dirichlet prior) |
| `src/abi.py` | ABI: amortised Dirichlet posterior trained on simulations only |
| `data/olb300/olb300.csv` | OLB-300: 300 expert-reviewed oral-lesion vignettes, 100 per class |
| `experiments/prior_misspecification/` | Informative and misspecified priors on MultiCare (Supplementary Note 6): priors on the true diagnosis, a random wrong diagnosis or the look-alike; per-report posteriors in `results/` |
| `experiments/common/` | Data loading and the M-SMC settings shared by the experiments |
| `figures/` | Figure scripts in the style of the paper; `source_data/` holds the plotted values |
| `docs/` | The interactive demonstrator, served with GitHub Pages |

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10 or later. The experiments used pyabc 0.13.1.

## Running the methods

Each script reads a per-class cache of embedded simulated descriptions and embedded observed cases for one simulator, for example

```bash
python src/msmc.py --data_dir <embedding cache> --out_dir results/msmc
```

`--prior_probs` sets a non-uniform prior over the classes; with a non-uniform prior use `--posterior weighted`, which returns the importance-weighted final population. Run any script with `--help` for its options.

## Data

- **OLB-300** is included. Each vignette was reviewed by an oral pathologist, who scored completeness and correctness (1-5) and listed three differential diagnoses. Columns: `id`, `label`, `diagnosis`, `completeness`, `correctness`, `differential_1`-`differential_3`, `vignette`.
- **Symptom-to-Diagnosis** and **MultiCaRe** are public datasets; see the paper for sources and the case selection.
- **Embeddings and simulated descriptions** are not yet in this repository because of their size. The experiment scripts expect them under `data/embeddings/` or the directory given by the environment variable `ABC_EMBEDDINGS`.

## Prior experiment

```bash
python experiments/prior_misspecification/run_prior_msmc.py 8   # M-SMC for every prior setting and simulator
python experiments/prior_misspecification/summarise.py           # summary.csv, summary_per_simulator.csv
python figures/supp_fig3_prior.py                                # Supplementary Fig. 3
```

The per-report posteriors (`results/`), the look-alike diagnosis of every report (`nearest_wrong_<simulator>.csv`) and the summaries are included, so the figure and tables can be reproduced without rerunning the sampler.

## Known issue

In `src/dsmc.py` the logistic-normal transition density is evaluated in centred log-ratio coordinates without the factor 1/prod(theta) that maps it to the simplex. Against exact rejection ABC at the same tolerance this over-concentrates the D-SMC posterior slightly (about +0.045 on the leading class on OLB-300 with Mistral-7B). The D-SMC results in the paper were produced with the code as released here.

## Licence

Code: MIT (see `LICENSE`).
