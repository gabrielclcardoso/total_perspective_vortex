"""Project-wide configuration, paths, and signal-processing constants."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# Paths
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
PLOTS_DIR = ROOT_DIR / "plots"
RESULTS_DIR = ROOT_DIR / "results"

# Dataset dimensions and hardware specifications
N_SUBJECTS = 109
N_CHANNELS = 64
SFREQ = 160.0  # Hz
MONTAGE_NAME = "colin27_1005"  # Standard 10-10 electrode montage for PhysioNet EEGBCI

# Empirically selected defaults (22 dev subjects; see docs/benchmark_protocol.md & results/benchmark_dev.csv)
L_FREQ = 8.0  # Hz
H_FREQ = 30.0  # Hz
CHANNEL_SET = "all_64"
N_COMPONENTS = 8
FIR_DESIGN = "firwin"
FIR_WINDOW = "hamming"

# Epoching parameters
# 4.0-second task execution window starting at target cue onset (t = 0.0s)
T_MIN = 0.0  # seconds relative to cue onset
T_MAX = 4.0  # seconds relative to cue onset

# Event codes and target labels
# In PhysioNet EEGBCI:
# T0: Rest interval
# T1: Left fist (tasks 1, 2) or Both fists (tasks 3, 4) -> mapped to label 1
# T2: Right fist (tasks 1, 2) or Both feet (tasks 3, 4) -> mapped to label 2
REST_EVENT = "T0"
EVENT_IDS = {"T1": 1, "T2": 2}
TARGET_LABELS = (1, 2)

# Experimental task descriptions and run groupings
TASK_DESCRIPTIONS = {
    1: "Baseline, eyes open (60s)",
    2: "Baseline, eyes closed (60s)",
    3: "Task 1 (Real): Open/close left or right fist (T1=Left, T2=Right)",
    4: "Task 2 (Imagined): Imagine opening/closing left or right fist (T1=Left, T2=Right)",
    5: "Task 3 (Real): Open/close both fists or both feet (T1=Both Fists, T2=Both Feet)",
    6: "Task 4 (Imagined): Imagine opening/closing both fists or both feet (T1=Both Fists, T2=Both Feet)",
    7: "Task 1 (Real): Open/close left or right fist (T1=Left, T2=Right)",
    8: "Task 2 (Imagined): Imagine opening/closing left or right fist (T1=Left, T2=Right)",
    9: "Task 3 (Real): Open/close both fists or both feet (T1=Both Fists, T2=Both Feet)",
    10: "Task 4 (Imagined): Imagine opening/closing both fists or both feet (T1=Both Fists, T2=Both Feet)",
    11: "Task 1 (Real): Open/close left or right fist (T1=Left, T2=Right)",
    12: "Task 2 (Imagined): Imagine opening/closing left or right fist (T1=Left, T2=Right)",
    13: "Task 3 (Real): Open/close both fists or both feet (T1=Both Fists, T2=Both Feet)",
    14: "Task 4 (Imagined): Imagine opening/closing both fists or both feet (T1=Both Fists, T2=Both Feet)",
}

# Grouping runs by motor condition (12 task runs: 3 runs per condition)
TASK_RUNS = {
    1: (3, 7, 11),  # Task 1: Real left vs. right fist
    2: (4, 8, 12),  # Task 2: Imagined left vs. right fist
    3: (5, 9, 13),  # Task 3: Real both fists vs. both feet
    4: (6, 10, 14),  # Task 4: Imagined both fists vs. both feet
}

RUN_TO_TASK = {
    3: 1,
    7: 1,
    11: 1,
    4: 2,
    8: 2,
    12: 2,
    5: 3,
    9: 3,
    13: 3,
    6: 4,
    10: 4,
    14: 4,
}

# Real-time simulation and grading constraints
STREAM_DELAY_S = 2.0
ACCURACY_THRESHOLD = 0.60

# Active runs, development split, 128 Hz edge cases, and benchmark grids
ACTIVE_RUNS: tuple[int, ...] = tuple(range(3, 15))
DEV_SUBJECTS: tuple[int, ...] = tuple(range(1, N_SUBJECTS + 1, 5))
EDGE_CASE_128HZ_SUBJECTS: tuple[int, ...] = (88, 92, 100)

FREQ_BANDS: dict[str, tuple[float, float]] = {
    "8-13": (8.0, 13.0),
    "13-30": (13.0, 30.0),
    "8-30": (8.0, 30.0),
    "4-30": (4.0, 30.0),
    "8-40": (8.0, 40.0),
}
N_COMPONENTS_GRID: tuple[int, ...] = (2, 4, 6, 8)

CHANNEL_SETS: dict[str, tuple[str, ...] | None] = {
    "all_64": None,
    "motor_21": (
        "FC5",
        "FC3",
        "FC1",
        "FCz",
        "FC2",
        "FC4",
        "FC6",
        "C5",
        "C3",
        "C1",
        "Cz",
        "C2",
        "C4",
        "C6",
        "CP5",
        "CP3",
        "CP1",
        "CPz",
        "CP2",
        "CP4",
        "CP6",
    ),
    "motor_core_9": (
        "FC3",
        "FCz",
        "FC4",
        "C3",
        "Cz",
        "C4",
        "CP3",
        "CPz",
        "CP4",
    ),
}


@dataclass(frozen=True)
class ExperimentSpec:
    """Definition of one of the 6 binary classification experiments."""

    exp_id: int
    name: str
    mode: Literal["cue", "run_pair"]
    runs: tuple[int, ...]
    blocks: tuple[tuple[int, ...], ...]
    class1_runs: tuple[int, ...] = ()
    class2_runs: tuple[int, ...] = ()


EXPERIMENTS: dict[int, ExperimentSpec] = {
    0: ExperimentSpec(
        exp_id=0,
        name="Real Left vs. Right Fist",
        mode="cue",
        runs=(3, 7, 11),
        blocks=((3,), (7,), (11,)),
    ),
    1: ExperimentSpec(
        exp_id=1,
        name="Imagined Left vs. Right Fist",
        mode="cue",
        runs=(4, 8, 12),
        blocks=((4,), (8,), (12,)),
    ),
    2: ExperimentSpec(
        exp_id=2,
        name="Real Both Fists vs. Both Feet",
        mode="cue",
        runs=(5, 9, 13),
        blocks=((5,), (9,), (13,)),
    ),
    3: ExperimentSpec(
        exp_id=3,
        name="Imagined Both Fists vs. Both Feet",
        mode="cue",
        runs=(6, 10, 14),
        blocks=((6,), (10,), (14,)),
    ),
    4: ExperimentSpec(
        exp_id=4,
        name="Real vs. Imagined (Hands)",
        mode="run_pair",
        runs=(3, 4, 7, 8, 11, 12),
        blocks=((3, 4), (7, 8), (11, 12)),
        class1_runs=(3, 7, 11),
        class2_runs=(4, 8, 12),
    ),
    5: ExperimentSpec(
        exp_id=5,
        name="Real vs. Imagined (Fists/Feet)",
        mode="run_pair",
        runs=(5, 6, 9, 10, 13, 14),
        blocks=((5, 6), (9, 10), (13, 14)),
        class1_runs=(5, 9, 13),
        class2_runs=(6, 10, 14),
    ),
}
