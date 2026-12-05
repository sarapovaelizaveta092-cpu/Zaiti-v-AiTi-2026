"""Continuous (streaming) inference for one unit: one call per new minute.

v5/v6 scored fixed 600-minute blocks whose first 60 minutes were the baseline, and reset
every block. In a running plant that means 3 blind hours every 10 hours. Here every
minute is scored on a SLIDING VIRTUAL BLOCK: the last `block_minutes` valid minutes.
For the model this is exactly a training-type block whose current minute sits at
position `block_minutes` (inside the trained range 188..600), so no retraining is needed
and the result is bit-identical to the batch code on that block.

Baseline freeze: while warning/alarm is active the block start is held fixed (the block
grows up to window_rows=600), so a developing defect is not absorbed into the baseline.
It is released after `unfreeze_after` consecutive normal minutes.

History is reset only on a real interruption: a time gap, a bad-quality row (non-finite
or OPC UA Bad status, unit outside working regime, frozen vibration sensor). After a
reset the unit needs start_minute+judge_window+judge_hold-2 = 188 valid minutes before
the judge (alarm) is available again: this is the only warm-up left.
"""
from collections import deque
from dataclasses import dataclass, asdict
import time
import numpy as np
import pandas as pd
from .core.constants import GROUP_NAMES, COND, CH
from .core.data_quality import REQUIRED, VIB

DISPLAY_CHANNELS = list(REQUIRED)  # raw values passed through for the HMI (not used by the model here)


@dataclass
class EngineConfig:
    block_minutes: int = 360        # sliding virtual block length (188..600; >=310 for ONNX)
    freeze_on_warning: bool = True
    unfreeze_after: int = 30        # normal minutes before the baseline slides again
    max_gap_minutes: int = 1        # >1 minute between rows = interruption -> reset
    n2_min: float = 11000.          # working regime (same as data_quality.quality)
    t600_min: float = 30.
    frozen_sensor_minutes: int = 30


def health_index(judge_score):
    """0..100, 100 = no deviation. 100*(1-sigmoid(judge)); judge is trained on synthetic
    severity, so this is a model score for operators, not a calibrated probability."""
    if judge_score is None or not np.isfinite(judge_score):
        return None
    return float(100./(1.+np.exp(judge_score)))


class StreamingEngine:
    def __init__(self, bundle, unit="unit", cfg=None):
        self.bundle, self.unit = bundle, unit
        self.cfg = cfg or EngineConfig()
        m = bundle.cfg
        self.min_ready = m.start_minute+m.judge_window+m.judge_hold-2  # one-based minute 188
        if not self.min_ready <= self.cfg.block_minutes <= m.window_rows:
            raise ValueError(f"block_minutes must be in [{self.min_ready}, {m.window_rows}]")
        if bundle.backend == "onnx" and self.cfg.block_minutes < m.baseline_rows+m.nn_max_window+69:
            raise ValueError("ONNX backend needs block_minutes >= 309 (full NN history)")
        self.buffer = deque(maxlen=m.window_rows)
        self.prev_row, self.same_count = None, 0
        self.block_len = 0              # current virtual block length (<= len(buffer))
        self.frozen, self.normal_streak = False, 0
        self.last_dt = None
        self.resets = 0

    # ----------------------------------------------------------- quality (causal)
    def _quality(self, row, bad_tags):
        values = np.array([row.get(c, np.nan) for c in REQUIRED], dtype=float)
        if bad_tags or not np.isfinite(values).all():
            return "nonfinite_or_bad_status"
        same = self.prev_row is not None and \
            row["dt"]-self.prev_row["dt"] == pd.Timedelta(minutes=1) and \
            all(row[c] == self.prev_row[c] for c in VIB)
        self.same_count = self.same_count+1 if same else 0
        if row["N2"] <= self.cfg.n2_min:
            return "outside_working_regime"
        if row["T600"] <= self.cfg.t600_min:
            return "T600_outside_envelope"
        if self.same_count >= self.cfg.frozen_sensor_minutes:
            return "vibration_unchanged_30min"
        return "ok"

    def reset(self):
        self.buffer.clear()
        self.block_len, self.frozen, self.normal_streak = 0, False, 0
        self.resets += 1

    # ----------------------------------------------------------- one minute
    def step(self, row, bad_tags=()):
        """row: dict with 'dt' (Timestamp) and channel values. bad_tags: channels with
        OPC UA status Bad/Uncertain. Returns a flat dict of outputs for this minute."""
        t0 = time.perf_counter()
        row = dict(row)
        row["dt"] = pd.Timestamp(row["dt"])
        if self.last_dt is not None and row["dt"] <= self.last_dt:
            return None  # duplicate or out-of-order sample: ignored
        gap = self.last_dt is not None and \
            row["dt"]-self.last_dt > pd.Timedelta(minutes=self.cfg.max_gap_minutes)
        reason = self._quality(row, bad_tags)
        self.prev_row, self.last_dt = row, row["dt"]
        if gap and self.buffer:
            self.reset()
        if reason != "ok":
            if self.buffer:
                self.reset()
            return self._output(row, "unavailable", reason, t0)
        self.buffer.append(row)
        if self.frozen:
            self.block_len = min(self.block_len+1, len(self.buffer))
        else:
            self.block_len = min(len(self.buffer), self.cfg.block_minutes)
        n = self.block_len
        if n < self.bundle.cfg.start_minute:
            return self._output(row, "warming_up", "ok", t0, ready_in=self.min_ready-n)
        block = pd.DataFrame(list(self.buffer)[-n:])
        scored = self.bundle.score(block, tail=1).iloc[0]
        if bool(scored.alarm):
            state = "alarm"
        elif bool(scored.warning):
            state = "warning"
        elif not bool(scored.alarm_ready):
            state = "warming_up"
        else:
            state = "normal"
        self._update_freeze(state)
        return self._output(row, state, "ok", t0, scored=scored,
                            ready_in=max(0, self.min_ready-n) if state == "warming_up" else 0)

    def _update_freeze(self, state):
        if not self.cfg.freeze_on_warning:
            return
        if state in ("warning", "alarm"):
            self.frozen, self.normal_streak = True, 0
        elif self.frozen:
            self.normal_streak += 1
            if self.normal_streak >= self.cfg.unfreeze_after:
                self.frozen, self.normal_streak = False, 0

    def _output(self, row, state, reason, t0, scored=None, ready_in=None):
        out = {"unit": self.unit, "dt": row["dt"], "state": state, "quality": reason,
               "ready_in_min": ready_in, "block_minutes": self.block_len,
               "baseline_start": self.buffer[-self.block_len]["dt"] if self.block_len else None,
               "baseline_frozen": self.frozen, "resets": self.resets,
               "judge_score": None, "local_score": None, "nn_score": None,
               "health_index": None, "suspected_group": None, "nn_group": None,
               "regime_out_of_envelope": None, "vibration_out_of_envelope": None}
        env = self.bundle.envelope
        if env:
            def outside(cols):
                return bool(any(c in env and c in row and not env[c][0] <= row[c] <= env[c][1]
                                for c in cols))
            out["regime_out_of_envelope"] = outside(COND)
            out["vibration_out_of_envelope"] = outside(CH)
        if scored is not None:
            def f(x):
                return float(x) if x is not None and np.isfinite(x) else None
            out.update(judge_score=f(scored.judge_score), local_score=f(scored.local_score),
                       nn_score=f(scored.nn_score), health_index=health_index(scored.judge_score))
            lg, ng = int(scored.local_group_idx), int(scored.nn_group_idx)
            out["suspected_group"] = GROUP_NAMES[lg] if lg >= 0 else None
            out["nn_group"] = GROUP_NAMES[ng] if ng >= 0 else None
            for g in GROUP_NAMES:
                out[f"group_{g}"] = f(scored[f"group_{g}"])
        for c in DISPLAY_CHANNELS:
            v = row.get(c)
            out[f"ch_{c}"] = float(v) if v is not None and np.isfinite(v) else None
        out.update({k: v for k, v in self.bundle.thresholds.items()})
        out["judge_normal_median"] = self.bundle.judge_normal_median
        out["latency_ms"] = round((time.perf_counter()-t0)*1000, 2)
        return out


def replay(frame, bundle, unit="unit", cfg=None, every=1):
    """Feed a DataFrame minute by minute (offline replay / tests)."""
    engine = StreamingEngine(bundle, unit, cfg)
    rows = []
    for record in frame.to_dict("records"):
        out = engine.step(record)
        if out is not None:
            rows.append(out)
    return pd.DataFrame(rows)


def engine_config_dict(cfg):
    return asdict(cfg)
