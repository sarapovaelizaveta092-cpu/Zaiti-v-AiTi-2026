"""User-editable paths/dates and v6 settings. No work is executed at import time."""
from dataclasses import dataclass, field
from pathlib import Path
import argparse
import hashlib
import json
import os

CH = ["Fc2", "Fc3", "Fc4", "Fтк4", "Fцс", "VoГГ"]
COND = ["T1", "Qtg", "N2", "T4ср"]
TEMPS = ["T606", "T638", "T600"]
FLOOR = dict(zip(CH+["V1", "V2"], [.1, .05, .08, .05, .05, 3., 1., 1.]))
GROUPS = {"КНД задняя": [0], "ТНД передняя": [1], "КВД передняя": [2, 3],
          "Суфлёр": [4], "Общая вибрация": [5]}
EVENTS = {"КС-1": "2021-01-05 14:08", "КС-2": "2022-01-16 22:41"}
# NOTE: EVENTS are unconfirmed references, NOT health/onset labels.
YEAR = int(os.getenv("V6_DATA_YEAR", os.getenv("V5_DATA_YEAR", "2024")))
TRAIN_RANGE = (f"{YEAR}-01-01", f"{YEAR+1}-01-01")  # exclude March below
CAL_RANGE = (f"{YEAR}-03-01", f"{YEAR}-03-18")      # [start,end)
TEST_RANGE = (f"{YEAR}-03-18", f"{YEAR}-04-01")

CALIBRATION_METHODS = ("max_evt_conformal", "evt", "conformal", "empirical")
CALIBRATION_POOLS = ("march_and_oof", "march")


@dataclass
class Config:
    normal_path: str = "data/normal.csv.gz"
    ks1_path: str = "data/КС-1.csv.gz"
    ks2_path: str = "data/КС-2.csv.gz"
    vendor_dir: str = "vendor"
    output_dir: str = "outputs_v6"
    train_range: tuple = TRAIN_RANGE
    cal_range: tuple = CAL_RANGE
    test_range: tuple = TEST_RANGE
    exclude_train_month: int = 3
    window_rows: int = 600
    baseline_rows: int = 60
    start_minute: int = 120  # one-based: first NN output is index119
    nn_min_window: int = 60
    nn_max_window: int = 180
    judge_window: int = 60
    warning_local_hold: int = 10
    judge_hold: int = 10
    event_merge_minutes: int = 30
    budgets_events_per_100h: dict = field(default_factory=lambda: {"warning": 2., "alarm": 1.})
    seed: int = 20261122
    nn_epochs: int = 12
    judge_epochs: int = 12
    batch_size: int = 128
    microbatch_size: int = 16  # gradient accumulation; effective batch stays batch_size
    learning_rate: float = .001
    samples_per_case: int = 8
    bootstrap_repeats: int = 500
    torch_threads: int = 1
    # --- v6: threshold calibration ---
    calibration_method: str = "max_evt_conformal"
    calibration_pool: str = "march_and_oof"   # March (final models) + OOF background of other months
    evt_min_peaks: int = 20                   # minimum declustered peaks above EVT base level u
    evt_base_quantile: float = .97            # starting minute quantile for u (lowered if few peaks)
    warning_local_share: float = .3           # share of warning budget given to the (weaker) local branch
    # --- v6: validation / monitoring ---
    val_samples_per_case: int = 4
    regime_envelope_quantiles: tuple = (.005, .995)
    drift_bins: int = 10
    use_mlflow: bool = True                   # used only if mlflow is installed

    def validate(self):
        if not (self.baseline_rows+self.nn_min_window <= self.start_minute
                <= self.window_rows):
            raise ValueError("start_minute must allow baseline + minimum history")
        if not (0 < self.nn_min_window <= self.nn_max_window):
            raise ValueError("Invalid NN window range")
        for key in ("nn_epochs", "judge_epochs", "batch_size", "microbatch_size",
                    "samples_per_case", "val_samples_per_case", "bootstrap_repeats",
                    "window_rows", "baseline_rows", "judge_window", "judge_hold",
                    "warning_local_hold", "torch_threads", "evt_min_peaks", "drift_bins"):
            if getattr(self, key) < 1:
                raise ValueError(f"{key} must be positive")
        if self.window_rows < self.start_minute+self.judge_window+self.judge_hold:
            raise ValueError("Blocks too short for judge warmup")
        if self.calibration_method not in CALIBRATION_METHODS:
            raise ValueError(f"calibration_method must be one of {CALIBRATION_METHODS}")
        if self.calibration_pool not in CALIBRATION_POOLS:
            raise ValueError(f"calibration_pool must be one of {CALIBRATION_POOLS}")
        if not 0 < self.evt_base_quantile < 1 or not 0 < self.warning_local_share < 1:
            raise ValueError("evt_base_quantile and warning_local_share must be in (0,1)")
        return self


def load_config(path):
    """Read a saved training_config.json, tolerating v5 configs (unknown keys dropped)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    known = Config.__dataclass_fields__
    cfg = Config(**{k: (tuple(v) if isinstance(v, list) and k.endswith(("range", "quantiles")) else v)
                    for k, v in raw.items() if k in known})
    return cfg.validate()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    default=str)+"\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def vendor_hashes(path):
    root = Path(path)
    if not root.is_dir():
        return {"status": "NOT_PROVIDED", "files": {}, "aggregate_sha256": None}
    files = {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*"))
             if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    encoded = json.dumps(files, sort_keys=True, ensure_ascii=False).encode()
    return {"status": "HASHED", "files": files,
            "aggregate_sha256": hashlib.sha256(encoded).hexdigest()}


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    for flag, default in [("normal", Config.normal_path), ("ks1", Config.ks1_path),
                          ("ks2", Config.ks2_path), ("vendor", Config.vendor_dir),
                          ("output", Config.output_dir)]:
        parser.add_argument("--"+flag, default=default)
    parser.add_argument("--calibration-method", default=Config.calibration_method,
                        choices=CALIBRATION_METHODS)
    parser.add_argument("--calibration-pool", default=Config.calibration_pool,
                        choices=CALIBRATION_POOLS)
    return parser.parse_args()


def from_args(args):
    return Config(normal_path=args.normal, ks1_path=args.ks1, ks2_path=args.ks2,
                  vendor_dir=args.vendor, output_dir=args.output,
                  calibration_method=args.calibration_method,
                  calibration_pool=args.calibration_pool).validate()
