# Empirical Benchmarking Protocol — BCI Pipeline

This document defines **how frequency passband, channel subset, and CSP `n_components` are selected empirically** before finalizing `src/tpv/config.py`, `train.py`, `predict.py`, and the custom `CSP` implementation (`csp.py`).

Writing this protocol before locking parameters avoids post-hoc cherry-picking and provides a minimal, reproducible harness (`scripts/benchmark.py`) that stays simple and easy to re-run.

---

## 1. Objective & Constraints

- **Goal:** Empirically select the `(freq_band, channel_set, n_components)` combination that maximizes unseen-recording classification accuracy across all 6 experiments.
- **Target Metric:** Mean binary classification accuracy across the 6 experiments on unseen recordings (project mandatory threshold: **$\ge 60\%$** across all 109 subjects).
- **Library Constraints:** `MNE` (parsing, filtering, reference `CSP`), `scikit-learn` (pipelines, LDA, cross-validation), `numpy`/`scipy`. No deep learning; no `mne-realtime`.
- **Fixed Controls:**
  - Filter family: zero-phase FIR Hamming bandpass applied to continuous recordings **before** epoching (to avoid trial-edge ringing artifacts).
  - Epoch window: `t ∈ [0.0 s, 4.0 s]` relative to cue onset; `T0` rest discarded; `T1`/`T2` mapped to `{1, 2}`.
  - Pipeline estimator: `mne.decoding.CSP(n_components=k, log=True, norm_trace=False)` + `LinearDiscriminantAnalysis()`.

---

## 2. Motivation from Raw Spectral Discovery

The unfiltered frequency-band discovery plots (`make visualize`, `n = 22` dev subjects, no pre-filtering) motivate testing frequency passbands as a parameter rather than hardcoding `8–30 Hz`:

- **[`plots/raw_psd_vs_discriminability.png`](../plots/raw_psd_vs_discriminability.png):** Shows the classic $1/f$ low-frequency drift power and a sharp `60 Hz` mains spike. While motor execution/imagery tasks (Exp 0–3) show discriminability peaks in the $\mu$ (`8–12 Hz`) and $\beta$ (`13–30 Hz`) ranges, real vs. imagined tasks (Exp 4–5) also show elevated separability below `8 Hz` and above `30 Hz`.
- **[`plots/raw_channel_freq_r2_heatmaps.png`](../plots/raw_channel_freq_r2_heatmaps.png):** Shows that Exp 0–3 separability concentrates in sensorimotor $\mu$/$\beta$ bands, whereas Exp 4–5 exhibit strong frontal `< 8 Hz` activity (consistent with ocular/slow-drift differences) and peripheral/broadband `> 30 Hz` activity (consistent with EMG/muscle differences), plus the `60 Hz` line-noise artifact.

Because different bands trade off genuine sensorimotor signal against non-cortical artifacts, we evaluate five candidate passbands directly with cross-validation (all capped at `≤ 40 Hz` to stay well below the `60 Hz` powerline spike and the `64 Hz` Nyquist limit of the `128 Hz` subjects).

---

## 3. The 6 Experiments & Data Loading

Each PhysioNet subject completed 12 active motor runs (Runs 3–14; Runs 1–2 are resting baselines with no `T1`/`T2` motor cues). The 6 classification experiments are:

| Exp ID | Task Description | Runs Used | Binary Label Mapping (`{1, 2}`) | Unseen Holdout Groups (`LeaveOneGroupOut`) |
| :---: | :--- | :---: | :--- | :--- |
| **0** | Real Left vs. Right Fist | `[3, 7, 11]` | `T1 -> 1`, `T2 -> 2` | 3 groups: `R03`, `R07`, `R11` |
| **1** | Imagined Left vs. Right Fist | `[4, 8, 12]` | `T1 -> 1`, `T2 -> 2` | 3 groups: `R04`, `R08`, `R12` |
| **2** | Real Both Fists vs. Both Feet | `[5, 9, 13]` | `T1 -> 1`, `T2 -> 2` | 3 groups: `R05`, `R09`, `R13` |
| **3** | Imagined Both Fists vs. Both Feet | `[6, 10, 14]` | `T1 -> 1`, `T2 -> 2` | 3 groups: `R06`, `R10`, `R14` |
| **4** | Real vs. Imagined (Hands) | `[3, 7, 11]` vs. `[4, 8, 12]` | Active trials in `[3,7,11] -> 1`, `[4,8,12] -> 2` | 3 chronological blocks: `(R03,R04)`, `(R07,R08)`, `(R11,R12)` |
| **5** | Real vs. Imagined (Fists/Feet) | `[5, 9, 13]` vs. `[6, 10, 14]` | Active trials in `[5,9,13] -> 1`, `[6,10,14] -> 2` | 3 chronological blocks: `(R05,R06)`, `(R09,R10)`, `(R13,R14)` |

- **Experiments 0–3:** ~45 active trials per subject (~15 per run).
- **Experiments 4–5:** ~90 active trials per subject (~30 per chronological real+imagined block).

---

## 4. Subject Split & 128 Hz Edge Cases

To avoid overfitting parameters to the full 109-subject dataset:

- **Development subset (`dev`, default):** 22 evenly spaced subjects — `range(1, 110, 5)` (`S001, S006, S011, ..., S106`).
- **128 Hz edge-case check (`edge`):** Subjects `S088`, `S092`, and `S100` are recorded at **128.0 Hz** instead of **160.0 Hz** (Nyquist `64 Hz`). Run this explicitly to verify zero filter/covariance errors and finite CV scores across all passbands.
- **Confirmation pass (`all`):** The remaining 87 subjects stay untouched during selection. Once defaults are locked in `src/tpv/config.py`, run a single confirmation pass across all 109 subjects.

---

## 5. Cross-Validation Methodology

- `cross_val_score` is called on the **entire `Pipeline`** (`CSP` + `LinearDiscriminantAnalysis`) so spatial filters are fitted strictly inside each training fold with zero data leakage.
- **Scheme:** `LeaveOneGroupOut` over whole recording runs (Exp 0–3) or chronological real+imagined blocks (Exp 4–5), holding out 1 unseen group while training on the other 2.
- **Why:** Mirrors real BCI deployment (predicting a recording never seen during calibration) and aligns with **Policy C1** for `train.py` / `predict.py`.

---

## 6. Experimental Grid & Usage

A single combined 3D grid evaluates **5 × 3 × 4 = 60 configurations** (defined in `src/tpv/config.py`):

- **`FREQ_BANDS` (5 candidates, Hz):**
  - `8-13`: `(8.0, 13.0)` — $\mu$ only
  - `13-30`: `(13.0, 30.0)` — $\beta$ only
  - `8-30`: `(8.0, 30.0)` — classic $\mu + \beta$
  - `4-30`: `(4.0, 30.0)` — $\theta + \mu + \beta$
  - `8-40`: `(8.0, 40.0)` — $\mu + \beta$ + low-$\gamma$ (below `60 Hz` mains hum and `64 Hz` Nyquist)
- **`CHANNEL_SETS` (3 candidates):**
  - `all_64`: all 64 EEG electrodes.
  - `motor_21`: 21 sensorimotor strip electrodes (`FC5..FC6`, `C5..C6`, `CP5..CP6`).
  - `motor_core_9`: 9 central motor electrodes (`FC3, FCz, FC4, C3, Cz, C4, CP3, CPz, CP4`).
- **`N_COMPONENTS_GRID` (4 candidates, even values only):**
  - `(2, 4, 6, 8)` — preserves symmetric spatial filter pairs for the two classes (Ramoser et al., 2000).

**Speed optimization:** `scripts/benchmark.py` loads each subject's 12 raw EDF runs **once** in memory, filters a copy per frequency band, and slices `X[:, ch_indices, :]` across all `(channel_set, n_components)` pairs.

### Commands

Each run saves the sorted results to `results/benchmark_<arg>.csv`.

```bash
# Default: 22 dev subjects × 60 configs
make benchmark

# 128 Hz edge-case check (S088, S092, S100)
uv run python scripts/benchmark.py edge

# Full 109-subject confirmation
uv run python scripts/benchmark.py all

# Quick single-subject check
uv run python scripts/benchmark.py 1
```

---

## 7. Selection Criteria & Post-Decision Steps

1. **Primary criterion:** Highest **6-experiment mean accuracy** under `LeaveOneGroupOut` on the 22-subject development set.
2. **Tie-breaker:** If multiple configurations are within $\le 0.5\%$ of the top mean accuracy, pick the one with:
   1. Lower standard deviation across subjects.
   2. Fewer `n_components`.
   3. Fewer channels.
3. **Note on `4-30` and `8-40`:** If a wider band wins solely due to Exp 4–5 while degrading Exp 0–3, review the per-experiment columns in the table before locking `L_FREQ` / `H_FREQ` to ensure the gain comes from valid motor signal rather than EOG/EMG artifacts.
4. **After locking parameters:**
   - Update `L_FREQ` and `H_FREQ` in `src/tpv/config.py`.
   - Run `make visualize-filter` to generate before-vs-after time-domain and PSD verification plots (`raw_vs_filtered_time.png`, `raw_vs_filtered_psd.png`).
   - Proceed with `train.py` / `predict.py` (Policy C1: train and cross-validate on the 2 sibling runs, keeping the target run untouched for chronological playback).

---

## 8. Results Log *(To Be Populated After Reviewing Benchmark Output)*

### Development Set Summary (22 Dev Subjects — `LeaveOneGroupOut`)

| Band (Hz) | Channel Set | `n_components` | Exp 0 | Exp 1 | Exp 2 | Exp 3 | Exp 4 | Exp 5 | **6-Exp Mean** | Std (Subjects) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *TBD* | *TBD* | *TBD* | — | — | — | — | — | — | — | — |

### 128 Hz Edge-Case Verification (`S088`, `S092`, `S100`)

- **Status:** *Pending*

### Chosen Configuration & Rationale

- **Selected `freq_band`:** *TBD*
- **Selected `channel_set`:** *TBD*
- **Selected `n_components`:** *TBD*
- **Notes:** *TBD*
