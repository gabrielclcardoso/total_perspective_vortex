# Total Perspective Vortex — EEG Brain-Computer Interface

A Brain-Computer Interface (BCI) machine learning pipeline developed for the 42 School project. The system classifies motor imagery and execution tasks (e.g., Left vs. Right fist) from 64-channel EEG recordings in the PhysioNet EEGBCI dataset.

---

## Development Milestones & Key Decisions

### 1. Data Acquisition & Montage Mapping

- **Parallel S3 Ingestion:** Created a multi-threaded downloader (`tpv.download`) fetching directly from the AWS PhysioNet mirror into MNE's standard cache directory.
- **10–10 Electrode Layout:** Mapped the 64 electrode channels onto the international 10–10 system (`colin27_1005` montage).

### 2. Zero-Phase Bandpass Filtering (Passband Selected Empirically)

- **Noise Rejection & Rhythm Isolation:** Zero-phase FIR Hamming bandpass filtering suppresses slow drift/ocular artifacts and high-frequency EMG/60 Hz line noise while preserving task-discriminative sensorimotor rhythms ($\mu$ and $\beta$, Pfurtscheller & Lopes da Silva, 1999).
- **Empirically Selected Defaults:** `8.0–30.0 Hz`, `all_64` channels, and CSP `n_components = 8` (achieving `67.14%` 6-experiment mean accuracy on the 22 development subjects) were selected via `scripts/benchmark.py` and verified with a paired finalist comparison in `scripts/final_decision.py` (see [docs/benchmark_protocol.md](docs/benchmark_protocol.md)).
- **Decision (Filter before Epoching):** Filtering is applied to continuous recordings _before_ trial slicing to prevent FIR filter boundary/edge ringing artifacts.

### 3. Trial Extraction & Labeling

- **Time Window:** Sliced 4.0-second epochs ($t \in [0.0\text{s}, 4.0\text{s}]$) locked to visual task cue onsets.
- **Decision (Discarding Rest):** Rest intervals (`T0`) are discarded; active cues (`T1` and `T2`) are remapped to binary target labels `{1, 2}` to match the subject's required classification format.

### 4. Visualization & Signal Exploration (Section V.1.1)

- Implemented `tpv.spectral`, `tpv.plots_discovery`, `tpv.plots_filter`, and `tpv.visualize` (`make visualize`) to generate the 2 raw frequency-band discovery figures in `plots/` across the 22 development subjects (unfiltered `1–75 Hz`):
  1. **Raw PSD vs. Discriminability (`raw_psd_vs_discriminability.png`):** Grand-average unfiltered raw PSD (showing $1/f$ drift and the `60 Hz` mains spike) aligned above 6-experiment top-6 channel $r^2(f)$.
  2. **Channel × Frequency Heatmaps (`raw_channel_freq_r2_heatmaps.png`):** Full 64-channel × `1–65 Hz` $r^2$ heatmaps separating cortical $\mu$/$\beta$ peaks from frontal EOG/drift and peripheral EMG.
- Once a passband is finalized, `make visualize-filter` (`python -m tpv.visualize --verify-filter`) generates before-vs-after filter verification figures (`raw_vs_filtered_time.png` and `raw_vs_filtered_psd.png`).

---

## Code Architecture

```
src/tpv/
├── config.py         # Global paths, hardware parameters, and benchmark grids
├── download.py       # High-speed AWS S3 parallel dataset downloader
├── preprocessing.py  # MNE loading, continuous filtering, and trial epoching
├── pipeline.py       # scikit-learn CSP + classifier pipeline factory
├── spectral.py         # Unfiltered Welch PSD and class-discriminability (r²) math
├── plots_discovery.py  # Multi-subject raw frequency-band discovery plots
├── plots_filter.py     # Post-decision raw vs. filtered verification plots
├── visualize.py      # Standalone CLI driver for Section V.1.1 ('make visualize')
└── cli.py            # CLI entrypoint for train and prediction
scripts/
├── benchmark.py      # Empirical grid benchmark ('make benchmark')
└── final_decision.py # Paired per-subject finalist comparison on dev subjects
docs/
└── benchmark_protocol.md  # Methodology and selection criteria
```

---

## Quickstart

```bash
# 1. Setup virtual environment and dependencies
make setup

# 2. Download sample data (Subject 1, Run 4) or all subjects
make download SUBJECT=1

# 3. Generate Section V.1.1 diagnostic figures into plots/
make visualize

# 4. Run empirical benchmark (freq_band × channel_set × n_components)
make benchmark
```

---

## References

- **Dataset & Protocol:** Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., & Wolpaw, J. R. (2004). *BCI2000: A General-Purpose Brain-Computer Interface (BCI) System.* IEEE Transactions on Biomedical Engineering, 51(6), 1034–1043.
- **Sensorimotor Rhythms ($\mu$ / $\beta$ ERD/ERS):** Pfurtscheller, G., & Lopes da Silva, F. H. (1999). *Event-related EEG/MEG synchronization and desynchronization: basic principles.* Clinical Neurophysiology, 110(11), 1842–1857.
- **Common Spatial Patterns (CSP):** Ramoser, H., Müller-Gerking, J., & Pfurtscheller, G. (2000). *Optimal spatial filtering of single trial EEG during imagined hand movement.* IEEE Transactions on Rehabilitation Engineering, 8(4), 441–446.
