# AIFilter-OLM

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25629872.svg)](https://doi.org/10.5281/zenodo.25629872)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Non-Safety Online-Aid AI Adaptive Filtering for Nuclear Instrument Channels:
Calibrated Risk, Fallback Gating and SCADE Implementation**

This repository contains the code, model weights, evaluation scripts and summary
results behind the manuscript of the same title. It implements a **non-safety
online-aid** (online-monitoring support, not a safety-grade protection function)
single-channel filter that combines:

1. a five-member causal CNN-LSTM deep ensemble,
2. a closed-form noise-adaptive shrinkage layer,
3. a calibrated bad-point risk score (HistGBDT; closed-form logistic regression
   in the SCADE model),
4. split-conformal intervals (pooled, block-level, weighted, and streaming ACI),
5. a risk-driven accept / hold / fallback gate.

The SCADE 2020 R2 dataflow model (ensemble + repair + shrinkage + closed-form
logistic risk + risk fallback gate) was verified against the NumPy float64
reference at full precision: 48/48 pointwise cases and all 576 test blocks
(1,838,880 samples), with zero gate-flag disagreements. This demonstrates
model-driven implementation feasibility only; it is **not** a safety-grade
qualification.

> **Scope note.** The proposed filter is an online-monitoring aid. It does not
> implement reactor protection or alarm functions, and the lumped-parameter PWR
> simulator included here is a prescribed-power thermal-hydraulic model built
> for controlled instrument-channel tests, not a licensing-grade plant
> simulator. It does not solve point kinetics.

---

## 1. Repository layout

```
AIFilter-OLM/
├── code/                     # experiment, analysis, figure and SCADE scripts
│   ├── aifilter/             # CNN-LSTM model, config, simulator helpers
│   ├── pur1.py, noise.py     # PUR-1 loader/splits, noise conditions C0-C7
│   ├── npp.py, npp_sim.py    # prescribed-power lumped-parameter PWR simulator
│   ├── fastfilter*.py        # NumPy streaming mirrors of the ensemble / v3 model
│   ├── uncertainty_v2.py     # shrinkage, 14 features, risk models, gate
│   ├── calibrate_v2.py, calibrate_v3.py, v3_score_cache.py
│   ├── run_*.py              # benchmark runners (PUR-1, simulator, baselines)
│   ├── aggregate_v3.py, run_stats_v3.py, stats_v4.py
│   ├── conformal_v4.py, conformal_v5.py, decision_v6.py
│   ├── tuned_baselines.py, tune_kalman_fix.py
│   ├── analysis_v6.py, fa_block_actual.py, time_v2_pur1.py
│   ├── gen_scade_model_v3.py, prep_scade_v3.py, verify_scade_v3.py,
│   │   verify_scade_full.py, check_torch_numpy.py
│   └── make_figs_v3.py, make_figs_v6.py
├── module/                   # packaged inference module + fitted artifacts
│   ├── aifilter_v2.py        # entry point: UncertaintyAwareAIFilter
│   ├── models_pur1_seed*/    # 5-member ensembles retrained on PUR-1 (3 seeds)
│   ├── models_npp_seed*/     # 5-member ensembles retrained on the simulator
│   ├── artifacts_pur1_seed*/ # shrinkage, risk models, thresholds, conformal q
│   └── source_domain/        # frozen source-domain models (delivered baseline)
├── data/
│   ├── npp_sim/              # 40 reference transient trajectories of the simulator
│   └── README.md             # how to obtain the third-party PRIMaL data
├── results/
│   ├── tables/, tables_v3/, tables_v4/, tables_v6/   # summary tables (CSV/JSON)
│   ├── scade_verify/         # 48-case SCADE verification JSON (3 seeds)
│   └── *.csv, *.json         # benchmark and analysis outputs
├── figures_v3/               # final figures (PNG + PDF)
├── scade_verify/seed{0,1,2}/
│   ├── AIFilter_SCADE2020/   # AIFilter.scade, AIFilter.etp, model report .htm
│   ├── tools/                # build_scade.py, aifilter_ref.py, weight I/O
│   └── source/               # model source used for code generation
├── CITATION.cff, .zenodo.json
├── requirements.txt
└── LICENSE
```

### What is *not* in this repository

| Not included | Why | How to get / regenerate |
|---|---|---|
| `data/raw/real_dataset_normalized.csv` (PRIMaL CSV) | third-party dataset file; not redistributed here | download `real_dataset_normalized.csv` directly from Dahm et al.'s GitHub repository [Nuclear-data-TS-forecasting](https://github.com/zachdahm/Nuclear-data-TS-forecasting) (see Section 3 and `data/README.md`). Note: Zenodo DOI [10.5281/zenodo.20496459](https://doi.org/10.5281/zenodo.20496459) distributes `PRIMaL_22.zip`, not this CSV. |
| `results/cache*`, `results/v3_cache` | regenerable per-block caches (about 100 MB of `.npz`) | rerun the `run_*.py` and `calibrate_*.py` stages below |
| `results/scade_full*` | 576-block SCADE simulation dumps (about 615 MB) | rerun `code/verify_scade_full.py` with SCADE 2020 R2 |
| `scade_verify/*/AIFilter_SCADE2020/Simulation/`, `*.dll`, `*.exe`, `*.o` | ANSYS SCADE KCG generated code and runtime wrappers; redistribution is governed by the ANSYS license | regenerate from `AIFilter.scade` with SCADE 2020 R2 (`tools/build_scade.py`) |
| Manuscript `.docx` files and their HTML builders | not needed to reproduce the numbers; kept out of the code archive | available from the authors / journal |

---

## 2. Requirements

Tested with Python 3.13 on Windows 11 (CPU only; no GPU is required).

```bash
pip install -r requirements.txt
```

`numpy>=2.0`, `scipy>=1.14`, `pandas>=2.2`, `scikit-learn>=1.5`, `torch>=2.6`,
`matplotlib>=3.9`. SCADE regeneration and verification additionally require
ANSYS SCADE 2020 R2 (KCG code generator and the SCADE simulation harness); no
SCADE license is needed to read the `.scade` model or to run everything else.

All scripts are run from the repository root, e.g. `python code/aggregate_v3.py`.
Paths are resolved relative to the repository, no environment variables are
required.

---

## 3. Data setup

1. Download `real_dataset_normalized.csv` directly from Dahm et al.'s companion
   GitHub repository (`https://github.com/zachdahm/Nuclear-data-TS-forecasting`),
   associated with the PRIMaL v1.0 dataset (Richards, Dahm, Vasili et al., Zenodo,
   2026, DOI 10.5281/zenodo.20496459). Note that this Zenodo record distributes
   `PRIMaL_22.zip`, whereas the code reads `real_dataset_normalized.csv`.
2. Place `real_dataset_normalized.csv` at `data/raw/real_dataset_normalized.csv`.
   No other file from the dataset is read by the code. From the repository root
   you can download it (use `curl.exe` instead of `curl` in Windows PowerShell)
   and verify the checksum:

   ```bash
   mkdir -p data/raw
   curl -L "https://raw.githubusercontent.com/zachdahm/Nuclear-data-TS-forecasting/main/real_dataset_normalized.csv" -o data/raw/real_dataset_normalized.csv
   python -c "import hashlib; p='data/raw/real_dataset_normalized.csv'; print(len(open(p,'rb').read()), hashlib.sha256(open(p,'rb').read()).hexdigest())"
   ```

   Expected output: size `14300553` and SHA-256
   `b8c7dbf46d1ba25fd5b806cb471660d7c99c980d5a1213c452574b2636c56046`.
   Download the raw file directly via HTTP rather than a Git checkout that may
   convert CRLF line endings to LF, so this exact checksum is preserved.
3. The released CSV contains only a row index (the 200,000 samples are one
   continuous record with an index marking run restarts, 39 runs) and no
   timestamp column; as in the manuscript, all second-based quantities assume
   a 10 Hz sampling rate.

The simulator dataset (`data/npp_sim/npp_transients.npz`, `npp_meta.json`) is
generated by `code/npp_sim.py` and is included for convenience.

---

## 4. Quick start (inference only)

```python
import sys
sys.path.insert(0, "module")
from aifilter_v2 import UncertaintyAwareAIFilter

f = UncertaintyAwareAIFilter.from_domain("module", seed=0)   # PUR-1 domain
out = f.filter_sequence(raw)        # raw: 1-D array in fraction of full span

out["value"]           # final output (holds last accepted value when gated)
out["estimate"]        # shrunk estimate mu_tilde
out["uncertainty"]     # ensemble spread sigma
out["risk"]            # calibrated bad-point risk P(|e| > 2% FS)
out["ci95_lo"], out["ci95_hi"]
out["degraded"], out["accepted"], out["low_confidence"], out["escalate"]
```

`module/README.md` documents the outputs and the three seed-specific threshold
sets. No reference signal is used at run time; all features use only current
and past observations.

---

## 5. Full reproduction pipeline

Commands are listed in dependency order. Seeds default to `0 1 2` where a script
accepts a seed list; the default reproduces the paper. Each stage caches its
outputs under `results/`.

### 5.1 PUR-1 benchmark

```bash
python code/train_pur1.py                    # 5-member ensembles, 3 seeds -> module/models_pur1_seed*
python code/run_aifilter_pur1.py 0           # (repeat for seeds 1, 2; caches -> results/cache)
python code/run_classical_pur1.py            # classical baselines -> results/bench_classical_pur1.csv
python code/train_learn_baselines.py tcn 0   # learning baselines TCN/GRU/DAE (arch, seed)
python code/run_learn_baselines.py tcn 0
python code/run_kalman_shrink_v3.py          # fair Kalman-CV + shrinkage baseline
python code/run_ablation_pur1.py             # structural ablations -> results/ablation_pur1.csv
python code/calibrate_v3.py pur1             # fit/calibrate -> module/artifacts_pur1_seed*
python code/v3_score_cache.py                # per-sample scores -> results/v3_cache
```

### 5.2 Tables and statistics

```bash
python code/run_stats_v3.py                  # -> results/bench_all_pur1_v3.csv, tables_v3/*stats*
python code/aggregate_v3.py                  # -> results/tables_v3/p_*.csv, n_*.csv
python code/stats_v4.py                      # run-level tests -> results/tables_v4/*
python code/tuned_baselines.py               # tuned classical baselines (grid on FIT runs)
python code/tune_kalman_fix.py               # tuned Kalman-CV -> results/bench_tuned_pur1.csv
python code/conformal_v4.py                  # pooled/block/weighted/ACI -> conformal_v4_*.csv
python code/conformal_v5.py                  # streaming ACI -> tables_v6/v6_aci_stream_summary.csv
python code/decision_v6.py                   # gate rules -> tables_v6/p_decision_v6.csv, p_decision_tests_v6.csv
python code/analysis_v6.py                   # mechanism, reliability bins, C0 sensitivity
python code/fa_block_actual.py               # measured per-block alarm share
python code/time_v2_pur1.py                  # runtime -> tables_v6/v6_runtime.csv
python code/make_figs_v3.py                  # fig1..fig6 -> figures_v3/
python code/make_figs_v6.py                  # fig1/2/4 and protocol figS1 -> figures_v3/
```

### 5.3 Simulator (PWR transient model)

```bash
python code/npp_sim.py                       # regenerate data/npp_sim (shipped pre-generated)
python code/train_npp.py                     # simulator ensembles -> module/models_npp_seed*
python code/run_aifilter_npp.py 0            # (seeds 0, 1, 2)
python code/run_classical_npp.py
python code/calibrate_npp.py                 # -> module/artifacts_npp_seed*
python code/npp_fault_eval.py 0              # fault-detection cases (seeds 0, 1, 2)
python code/npp_transient_eval_v3.py         # transient / setpoint metrics
python code/aggregate_npp.py                 # -> results/tables/npp_*.csv, tables_v3/n_*.csv
python code/summarize_npp_extra.py           # -> results/tables/npp_table_fault/setpoint/transient*
```

### 5.4 SCADE model (needs ANSYS SCADE 2020 R2 for code generation)

```bash
python code/prep_scade_v3.py                 # copy 9-digit closed-form risk constants into the stage
python code/gen_scade_model_v3.py            # emit AIFilter.scade / AIFilter.etp
#   open the project in SCADE 2020 R2 and run KCG (or use scade_verify/seed0/tools/build_scade.py)
python code/verify_scade_v3.py 0             # 48-case full-precision check (seed 0/1/2)
python code/verify_scade_full.py             # all 576 test blocks -> tables_v6/v6_scade_full_*
python code/check_torch_numpy.py             # PyTorch float32 vs NumPy float64 forward check
```

The shipped `.scade` project is the model described in the paper. Generated C
code, DLL/EXE binaries and SCADE simulation logs are deliberately not
redistributed (see `scade_verify/README.md`).

---

## 6. Where each paper item comes from

| Paper item (main text) | Script(s) | Output file(s) |
|---|---|---|
| Table 1, Fig 2 (PUR-1 RMSE, 18 methods) | `run_stats_v3.py`, `aggregate_v3.py`, `make_figs_v6.py` | `results/tables_v3/p_main_rmse.csv`, `figures_v3/fig2_rmse_conditions.*` |
| Table 2, Fig 3 (uncertainty quality, reliability) | `calibrate_v3.py`, `aggregate_v3.py`, `analysis_v6.py`, `make_figs_v3.py` | `results/tables_v3/p_uncertainty.csv`, `tables_v6/v6_reliability_bins.csv`, `figures_v3/fig3_uncertainty.*` |
| Table 3 (conformal constructions, streaming ACI) | `conformal_v4.py`, `conformal_v5.py` | `results/conformal_v4_summary.csv`, `conformal_v5_blocks.csv`, `tables_v6/v6_aci_stream_summary.csv` |
| Table 4, Fig 4 (gate factorisation) | `decision_v6.py`, `make_figs_v6.py` | `results/tables_v6/p_decision_v6.csv`, `p_decision_tests_v6.csv`, `figures_v3/fig4_gate.*` |
| Fig 1 (example block) | `make_figs_v6.py` | `figures_v3/fig1_example.*` |
| Fig S1 (protocol) | `make_figs_v6.py` | `figures_v3/figS1_protocol.png` |
| Tuned classical baselines (Table S1b/S1) | `tuned_baselines.py`, `tune_kalman_fix.py` | `results/bench_tuned_pur1.csv`, `tables_v6/v6_tuned_{params,stats}.csv` |
| Per-seed / run-level tests (Tables S2b, S3b, S4b, S5) | `stats_v4.py`, `run_stats_v3.py` | `results/tables_v4/*.csv`, `results/tables_v3/*stats*.csv` |
| Mechanism, C0 sensitivity, conditional ECE (S13a, S4d) | `analysis_v6.py` | `results/tables_v6/v6_mechanism.csv`, `v6_c0_sensitivity.csv`, `v6_cond_ece.csv`, `v6_badrate_cond.csv` |
| Simulator RMSE, fault detection, transients (Tables S7-S10) | `run_aifilter_npp.py`, `run_classical_npp.py`, `calibrate_npp.py`, `npp_fault_eval.py`, `npp_transient_eval_v3.py`, `aggregate_npp.py`, `summarize_npp_extra.py`, `make_figs_v3.py` | `results/tables_v3/n_*.csv`, `figures_v3/fig5_npp_fault.*`, `fig6_transient.*` |
| SCADE 48-case / 576-block verification (Tables S11a, S11b, S11c) | `verify_scade_v3.py`, `verify_scade_full.py`, `scade_metrics.py` | `results/scade_verify/verification_v3_seed*.json`, `results/scade_metrics.json`, `tables_v6/v6_scade_full_*` |
| PyTorch vs NumPy consistency | `check_torch_numpy.py` | `results/tables_v6/v6_torch_numpy_consistency.json` |

The "v3 / v4 / v6" tags on result directories and script names are internal
analysis-round labels kept for exact traceability to the files that produced
the manuscript; they are not versions of the paper or of the method. The method
itself has two variants in the paper: **v1** (sigma-based gate) and **v2**
(calibrated-risk gate), each with hold / fallback semantics.

---

## 7. Conventions worth knowing

- **Statistical unit.** The independent unit is a *run* (PUR-1: 13 distinct test
  runs across the three seeds; simulator: 21). Seeds are repeated measures
  averaged within a run; bootstrap uses 4,000 run-cluster resamples.
- **Bad point.** `|estimate - reference| > 0.02` (2% of full span, FS). The
  gate evaluation (`decision_v6.py`) uses one common bad-point set defined on
  the shrunk estimate so that capture rates are comparable across rules.
- **C0 reference.** C0 has no artificial perturbation; its reference is the
  recorded signal itself, so Raw scores 0 by definition and C0 RMSE measures
  deviation from the recording, not denoising. C1-C7 add perturbations on top
  of the unperturbed recorded signal (natural fluctuations remain).
- **Aggregation.** `results/tables_v3/p_main_rmse.csv` averages per-block RMSEs;
  `tables_v6` mechanism tables report pooled sample-level RMSE, which is why
  the C0 value differs slightly (0.0047 vs 0.0060). Both drop the 64-sample
  warm-up.
- **10 Hz.** Assumed for all second-based quantities (the public CSV has no
  timestamp column).

---

## 8. License and third-party notices

- Code, model weights, simulator data and summary results in this repository
  are released under the MIT License (see `LICENSE`).
- The PRIMaL `real_dataset_normalized.csv` file used here is **not** redistributed
  in this repository; it is available from Dahm et al.'s GitHub repository
  (<https://github.com/zachdahm/Nuclear-data-TS-forecasting>) under its own terms.
  The associated PRIMaL v1.0 Zenodo record (DOI 10.5281/zenodo.20496459)
  distributes the full 22-parameter `PRIMaL_22.zip` archive.
- ANSYS SCADE generated code and runtime files are **not** redistributed; the
  `.scade` project is provided for inspection and regeneration with a licensed
  SCADE installation.

## 9. Citation

If you use this repository, please cite the archived release and the
companion manuscript (once published):

```
Gong, C. (2026). AIFilter-OLM: Non-Safety Online-Aid AI Adaptive Filtering for
Nuclear Instrument Channels - Calibrated Risk, Fallback Gating and SCADE
Implementation (v1.0.0) [Computer software]. Zenodo.
https://doi.org/10.5281/zenodo.25629872
```

- Version DOI (v1.0.0): `10.5281/zenodo.25629872`
- Concept DOI (all versions): `10.5281/zenodo.25629871`
- Repository: <https://github.com/cq1528/AIFilter-OLM>

Machine-readable metadata are in `CITATION.cff` and `.zenodo.json`.
