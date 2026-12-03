# Empirical Benchmarking Protocol — Baseline BCI Pipeline

This document defines **how pipeline design parameters are selected empirically** before finalizing `train.py`, `predict.py`, and the custom CSP implementation (`csp.py`).

Writing this protocol *before* running experiments prevents post-hoc cherry-picking and provides a reproducible evaluation harness that will also be reused later to validate our custom `CSP` against `mne.decoding.CSP`.

---

## 1. Objective & Constraints

- **Goal:** Empirically select the channel subset and number of CSP spatial filters (`n_components`) in **Stage 1**, and optionally evaluate classifiers, covariance regularization, and epoch/band windows in **Stage 2**.
- **Target Metric:** Mean binary classification accuracy across the 6 experiments on unseen recordings (subject mandatory threshold: **$\ge 60\%$** across all 109 subjects).
- **Library Constraints:** `MNE` (parsing/filtering/reference CSP), `scikit-learn` (pipelines, classifiers, cross-validation), `numpy`/`scipy`. No deep learning; no `mne-realtime`.
- **Fixed Phase 1 Controls:**
  - Bandpass filter: zero-phase FIR Hamming `8.0–30.0 Hz` applied to continuous recordings before epoching (Pfurtscheller & Lopes da Silva, 1999).
  - Epoch window: `t ∈ [0.0 s, 4.0 s]` relative to cue onset; `T0` rest discarded; `T1`/`T2` mapped to `{1, 2}`.
  - Baseline Stage 1 estimator: `mne.decoding.CSP(n_components=k, log=True, norm_trace=False)` + `LinearDiscriminantAnalysis()`.

---

## 2. The 6 Experiments & Data Loading

Each PhysioNet subject completed 12 active motor runs (Runs 3–14; Runs 1–2 are resting baselines with no `T1`/`T2` motor cues). The 6 classification experiments are defined as:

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

## 3. Subject Selection & Anti-Overfitting Split

To avoid overfitting hyperparameters to the full 109-subject evaluation benchmark:

- **Development subset (for Stage 1 & Stage 2 selection):**  
  22 evenly spaced subjects: `list(range(1, 110, 5))` $\to$ `S001, S006, S011, ..., S106`.
- **Hardware edge-case check:**  
  Subjects `S088`, `S092`, and `S100` in PhysioNet EEGBCI are recorded at **128.0 Hz** instead of **160.0 Hz** (513 samples vs. 641 samples per 4s epoch). These 3 subjects are explicitly checked to confirm zero crashes and valid covariance estimation.
- **Confirmation set:**  
  The remaining 87 subjects remain untouched during parameter selection. Once defaults are locked, a single confirmation pass runs across all 109 subjects.

---

## 4. Cross-Validation Methodology

In all schemes, `cross_val_score` is called on the **entire `Pipeline`** (`CSP` + classifier) so spatial filters are fitted strictly inside each training fold with zero data leakage.

### Primary Metric — Unseen Whole-Run / Block Holdout (`LeaveOneGroupOut`)
- **How it works:** Holds out an entire recording run (Exp 0–3) or chronological real+imagined block (Exp 4–5) as the validation fold, training strictly on the other 2 runs/blocks.
- **Why primary:** Mirrors real BCI deployment (predicting a recording never seen during calibration) and prevents within-run temporal correlation from inflating scores. Directly aligns with **Policy C1** for `train.py` / `predict.py`.

### Secondary Diagnostic (Logged for Comparison)
- **Single-Run CV (Run 14 alone, `StratifiedShuffleSplit(n_splits=10, test_size=0.4, random_state=42)`):**  
  Measures small-sample behavior (~15 trials) when only a single recording is available.

---

## 5. Experimental Matrix

### Stage 1 — Combined Grid (`channel_set × n_components`)

Channel count and `n_components` interact directly through the $N_{\text{ch}} \times N_{\text{ch}}$ spatial covariance matrix, so they are evaluated as a combined 2D grid (**3 × 4 = 12 combinations**):

- **`channel_set` (3 candidates):**
  - `all_64`: all 64 EEG electrodes.
  - `motor_21`: 21 sensorimotor strip electrodes (`FC5, FC3, FC1, FCz, FC2, FC4, FC6, C5, C3, C1, Cz, C2, C4, C6, CP5, CP3, CP1, CPz, CP2, CP4, CP6` — indices `0..20` after MNE standardization).
  - `motor_core_9`: 9 central motor electrodes (`FC3, FCz, FC4, C3, Cz, C4, CP3, CPz, CP4`).
- **`n_components` (4 candidates — even values only):**
  - `[2, 4, 6, 8]` — even counts preserve symmetric spatial filter pairs ($m$ filters maximizing Class 1 variance + $m$ filters maximizing Class 2 variance, matching Ramoser et al., 2000).

**Implementation note for speed:** Load and bandpass-filter each `(subject, exp_id)` **once**, cache `(X, y, groups, ch_names)` in memory, and slice `X[:, ch_indices, :]` across all 12 configurations.

### Stage 2 *(Optional)* — Further CV Improvements

Using the top 1–2 `(channel_set, n_components)` winners from Stage 1, optionally test:
- **Classifiers:** `LinearDiscriminantAnalysis()`, `LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")`, `LogisticRegression(max_iter=1000)`, `LinearSVC(max_iter=5000)`.
- **CSP Covariance Regularization:** `reg ∈ [None, "ledoit_wolf", "oas"]`.
- **Epoch Time Window *(if needed)*:** `[0.0, 4.0]` vs. `[0.5, 3.5]` (skipping initial visual evoked response).

---

## 6. Selection Criteria

1. **Primary criterion:** Highest **6-experiment mean accuracy** under **unseen whole-run/block holdout (`LeaveOneGroupOut`)** on the 22-subject development set.
2. **Tie-breaker:** If two configurations are within $\le 0.5\%$ mean accuracy, prefer:
   1. Lower standard deviation across subjects (more consistent generalization).
   2. Simpler configuration (fewer components / fewer channels / no extra tuning knobs).
3. **Final train/predict policy (`train.py` — Policy C1):**  
   For `python mybci.py <subject> <run> train`, map `run` to its task runs, train and run `cross_val_score` strictly on the 2 sibling runs, and leave `run` completely untouched for `predict.py` to stream chronologically.

---

## 7. Results Log *(To Be Populated After Running `scripts/benchmark.py`)*

### Stage 1 Summary (22 Dev Subjects — Primary: `LeaveOneGroupOut`)

| Channel Set | `n_components` | Exp 0 | Exp 1 | Exp 2 | Exp 3 | Exp 4 | Exp 5 | **6-Exp Mean** | Std (Subjects) | Single-Run (R14) Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `all_64` | 2 | — | — | — | — | — | — | — | — | — |
| `all_64` | 4 | — | — | — | — | — | — | — | — | — |
| `all_64` | 6 | — | — | — | — | — | — | — | — | — |
| `all_64` | 8 | — | — | — | — | — | — | — | — | — |
| `motor_21` | 2 | — | — | — | — | — | — | — | — | — |
| `motor_21` | 4 | — | — | — | — | — | — | — | — | — |
| `motor_21` | 6 | — | — | — | — | — | — | — | — | — |
| `motor_21` | 8 | — | — | — | — | — | — | — | — | — |
| `motor_core_9` | 2 | — | — | — | — | — | — | — | — | — |
| `motor_core_9` | 4 | — | — | — | — | — | — | — | — | — |
| `motor_core_9` | 6 | — | — | — | — | — | — | — | — | — |
| `motor_core_9` | 8 | — | — | — | — | — | — | — | — | — |

### 128 Hz Edge-Case Verification (`S088`, `S092`, `S100`)

- Status: *Pending*

### Chosen Stage 1 Configuration & Rationale

- **Selected `channel_set`:** *TBD*
- **Selected `n_components`:** *TBD*
- **Notes:** *TBD*

### Stage 2 Summary *(Optional)*

- *TBD*
