# Total Perspective Vortex — EEG Brain-Computer Interface

A Brain-Computer Interface (BCI) machine learning pipeline for the 42 School project. Classifies 64-channel motor imagery and execution EEG recordings from the PhysioNet EEGBCI dataset using a custom Common Spatial Patterns (`CSP`) transformer integrated into a scikit-learn `Pipeline`.

## Architecture

```text
mybci.py               # Subject CLI: train / predict / full 6-experiment evaluation
preprocessing.py       # AWS S3 EDF loader, 8-30 Hz FIR filter, epoching, 6-experiment assembly
csp.py                 # Custom CSP(BaseEstimator, TransformerMixin) + LDA Pipeline factory
train.py               # cross_val_score on full pipeline, model fit/save, 109-subject evaluation
predict.py             # On-demand EDF playback stream with strict < 2.0s latency check
visualize.py           # Section V.1.1 raw vs. filtered time-domain & Welch PSD plots
scripts/
├── benchmark.py       # Empirical grid search (freq band × channels × CSP k)
└── final_decision.py  # Paired statistical comparison of top 2 finalists
docs/
├── benchmark_protocol.md  # Parameter selection methodology & logged dev results
└── csp_walkthrough.html   # Interactive 6-step visual explanation of CSP
results/               # Logged CSV outputs from parameter selection benchmarks
```

## Key Design Decisions

- **Data Ingestion:** EDF files are fetched directly on demand from the PhysioNet AWS S3 mirror using Python's stdlib `urllib.request` with atomic file replacement (zero extra dependencies, cached in MNE's standard `data/MNE-eegbci-data/...` layout).
- **Preprocessing & Parameters:** Empirically selected `8.0–30.0 Hz` zero-phase FIR Hamming bandpass filter ($\mu + \beta$ sensorimotor rhythms), all 64 channels (`colin27_1005` montage), `4.0 s` task cue epochs (`T1 -> 1`, `T2 -> 2`, `T0` rest discarded), and `CSP(n_components=8) + LinearDiscriminantAnalysis()` (see [docs/benchmark_protocol.md](docs/benchmark_protocol.md)).
- **Leakage-Free Training & Streaming Playback:** `train` fits and cross-validates exclusively on the 2 sibling runs (holding out the target run); `predict` opens the unseen EDF with `preload=False`, reads each `4.0 s` chunk on demand, filters each chunk independently (preventing future-epoch leakage), and classifies well under the `2.0 s` delay limit without `mne-realtime`.
- **Full Evaluation:** `python mybci.py` runs `LeaveOneGroupOut` cross-validation on the entire `Pipeline` across all 109 subjects and all 6 experiments (`66.21%` mean accuracy; all 6 experiments `> 61%`).

## Usage

```bash
# 1. Install dependencies (Python >= 3.10)
uv sync   # or: pip install mne scikit-learn numpy scipy matplotlib joblib

# 2. Visualize raw vs. 8-30 Hz filtered EEG (time domain & Welch PSD -> plots/)
python visualize.py --subject 1 --run 4

# 3. Train on sibling runs & cross-validate on the whole pipeline
python mybci.py 4 14 train

# 4. Predict on unseen run via simulated playback stream (< 2s per chunk)
python mybci.py 4 14 predict

# 5. Evaluate all 6 experiments across all 109 subjects
python mybci.py
```
