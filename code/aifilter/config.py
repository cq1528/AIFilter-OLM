"""Global configuration for the AI adaptive filtering module.

All quantities are in normalised full-scale units (0..1 corresponds to the
sensor span, e.g. pressurizer / steam-generator level).  The simulation is
dimensionless but the alarm logic and tolerances are expressed in %FS so that
the results can be read directly as engineering numbers.
"""
from dataclasses import dataclass, asdict
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT_DIR = os.path.join(ROOT, "artifacts")
MODEL_DIR = os.path.join(ARTIFACT_DIR, "models")
RESULT_DIR = os.path.join(ROOT, "results")
for _d in (ARTIFACT_DIR, MODEL_DIR, RESULT_DIR):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------- signal ----
FS = 10.0                 # sampling rate, Hz
WINDOW = 64               # causal input window length (samples)
X_MEAN = 0.45            # fixed normalisation (no per-scene manual tuning)
X_STD = 0.25
ALARM_THRESHOLD = 0.62   # high-level alarm setpoint
ALARM_HYST = 0.004
ALARM_HOLD = 3           # debounce, consecutive samples
WARMUP = WINDOW          # samples excluded from metrics (filter warm-up)

# ----------------------------------------------------------------- model ----
N_ENSEMBLE = 5            # "多个去噪网络": deep ensemble size
EPOCHS = 14
BATCH_SIZE = 256
LR = 2.0e-3
STRIDE = 8                # training window stride

# ------------------------------------------------------------ uncertainty ----
TOL = 0.02                # 2%FS: error tolerance considered "close to truth"
TARGET_RISK = 0.05        # risk control: P(|err|>TOL | accepted) <= 5%
ANOMALY_PROB = 0.20       # anomaly head decision threshold (recall-oriented)
MAX_HOLD = 40             # 4 s maximum continuous hold before escalation flag


@dataclass
class ModelConfig:
    conv_ch: int = 24
    lstm_hidden: int = 32
    k1: int = 7
    k2: int = 5
    dropout: float = 0.05


@dataclass
class Calibration:
    """Parameters obtained ONCE on the validation set (no manual per-scene tuning)."""
    theta_flag: float = 0.02       # dispersion -> "low confidence" label
    theta_safe: float = 0.03       # dispersion -> safety tolerance / degradation
    a: float = 1.0                 # expected error = a*sigma + b
    b: float = 0.0
    tol: float = TOL
    target_risk: float = TARGET_RISK
    sigma_median: float = 0.01
    validation_risk: float = 0.0       # diagnostic on held-out validation set
    validation_coverage: float = 0.0

    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, path: str) -> "Calibration":
        with open(path, "r", encoding="utf-8") as f:
            return cls(**json.load(f))


def model_config_path() -> str:
    return os.path.join(ARTIFACT_DIR, "model_config.json")


def calibration_path() -> str:
    return os.path.join(ARTIFACT_DIR, "calibration.json")


def model_path(i: int) -> str:
    return os.path.join(MODEL_DIR, f"denoiser_{i}.pt")
