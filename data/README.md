# Data

## 1. PUR-1 benchmark data (third-party, not redistributed)

The PUR-1 experiments use the public **Purdue Reactor Integrated Machine
Learning (PRIMaL) Dataset, v1.0** (Richards, Dahm, Vasili et al., Zenodo,
2026):

- DOI: [10.5281/zenodo.20496459](https://doi.org/10.5281/zenodo.20496459)
- File used by this repository: `real_dataset_normalized.csv`
  (14.3 MB, SHA-256 `b8c7dbf46d1ba25fd5b806cb471660d7c99c980d5a1213c452574b2636c56046`)
- Header: `index,nfd-1-cps,nfd-1-cr,rr-active-state,rr-position,ss1-active-state,ss1-position,ss2-active-state,ss2-position`
- 200,000 rows, 39 run segments marked by restarts of the `index` column.

Download it from the Zenodo record above and place it at:

```
data/raw/real_dataset_normalized.csv
```

No other file of the PRIMaL archive is read by the code. The dataset is not
included in this repository because it has its own DOI and license; please
cite the original record when using it.

**Sampling rate.** The released CSV has only a row index and no timestamp
column. As stated in the manuscript, all second-based quantities assume 10 Hz
(so a 1,200-sample evaluation block corresponds to 120 s). This assumption
affects absolute-time quantities (drift rates, transient delays, filter
cut-off frequencies) but not any sample-indexed comparison between methods.

**Splits.** `code/pur1.py` builds a length/type-stratified split per seed:
8 of the 39 runs are held out for testing, 8 for calibration (4 FIT + 4
CONFORMAL), the remaining 23 for training. Across the three seeds the 24 test
slots correspond to 13 distinct runs, which is why the paper uses the run as
the independent statistical unit (n = 13).

## 2. Simulator data (included)

`npp_sim/` contains the reference trajectories of the prescribed-power,
two-node lumped-parameter PWR thermal-hydraulic simulator:

- `npp_transients.npz` - 40 runs (8 transient types x 5 replicates), 6 channels
  (`power`, `tavg`, `pzr_press`, `pzr_level`, `sg_level`, `rcs_flow`),
  1,200 samples each at 10 Hz.
- `npp_meta.json` - channel names, full-span ranges, transient types.

The simulator is regenerated deterministically by `code/npp_sim.py`. It is a
prescribed-power thermal-hydraulic model for controlled instrument-channel
tests, **not** a licensing-grade plant simulator, and it does not solve point
kinetics. Equations and parameter values are listed in Table S0b of the
Supplementary Material.
