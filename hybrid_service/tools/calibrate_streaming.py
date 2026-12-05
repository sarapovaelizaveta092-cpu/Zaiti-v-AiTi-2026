"""Re-calibrate the alarm/warning thresholds for CONTINUOUS (streaming) operation.

v5/v6 thresholds were frozen on non-overlapping 600-minute blocks. The streaming engine
scores every minute on a sliding window and covers more time, so the same thresholds give
more events. This tool replays assumed-normal data through the engine (baseline freeze
OFF, so scores do not depend on the thresholds), applies the v6 EVT/conformal selection
and checks the result on a later, untouched period with the full engine (freeze ON).

python tools/calibrate_streaming.py --model-dir models/v5 --normal data/normal.csv.gz \
    --cal 2024-03-01 2024-03-18 --test 2024-03-18 2024-04-01

Writes <model-dir>/streaming_thresholds.json. The service uses it automatically
(model.use_streaming_thresholds: true) and shows it in ModelVersion.
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.bundle import ModelBundle, sha256  # noqa: E402
from service.engine import replay, EngineConfig  # noqa: E402
from service.core.data_quality import read_data  # noqa: E402
from service.core.thresholds import (calibrate_level, event_intervals,  # noqa: E402
                                     poisson_upper, flatten_report)


class _Cfg:  # the subset of v6 Config the threshold functions need
    def __init__(self, merge, method, budgets, share):
        self.event_merge_minutes, self.calibration_method = merge, method
        self.budgets_events_per_100h, self.warning_local_share = budgets, share
        self.evt_base_quantile, self.evt_min_peaks = .97, 20


def chunks(stream, column, size=600):
    """Split a replay into contiguous pseudo-blocks (for conformal and event counting)."""
    s = stream.reset_index(drop=True)
    seg = (s.dt.diff() != pd.Timedelta(minutes=1)).cumsum()
    out = []
    for _, g in s.groupby(seg):
        v = g[column].astype(float).to_numpy()
        out += [v[i:i+size] for i in range(0, len(v), size)]
    return out


def count_events(stream, flag, merge):
    s = stream.reset_index(drop=True)
    seg = (s.dt.diff() != pd.Timedelta(minutes=1)).cumsum()
    return sum(len(event_intervals(flag[g.index].to_numpy(), merge)) for _, g in s.groupby(seg))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="models/v5")
    p.add_argument("--normal", required=True)
    p.add_argument("--cal", nargs=2, required=True, metavar=("START", "END"))
    p.add_argument("--test", nargs=2, required=True, metavar=("START", "END"))
    p.add_argument("--block-minutes", type=int, default=360)
    p.add_argument("--method", default="max_evt_conformal",
                   choices=["max_evt_conformal", "evt", "conformal", "empirical"])
    p.add_argument("--alarm-budget", type=float, default=1.)
    p.add_argument("--warning-budget", type=float, default=2.)
    a = p.parse_args()
    bundle = ModelBundle(a.model_dir, verify=True)
    merge = bundle.cfg.event_merge_minutes
    data = read_data(a.normal).drop(columns="row_id")
    cal = data[(data.dt >= a.cal[0]) & (data.dt < a.cal[1])]
    test = data[(data.dt >= a.test[0]) & (data.dt < a.test[1])]
    if not len(cal) or not len(test) or cal.dt.max() >= test.dt.min():
        raise SystemExit("cal and test must be non-empty and cal must end before test starts")
    print(f"replay calibration {a.cal} ({len(cal)} rows), freeze OFF ...", flush=True)
    cs = replay(cal, bundle, "cal", EngineConfig(block_minutes=a.block_minutes, freeze_on_warning=False))
    budgets = {"alarm": a.alarm_budget, "warning": a.warning_budget}
    cfg = _Cfg(merge, a.method, budgets, .3)
    judge, local = chunks(cs, "judge_score"), chunks(cs, "local_score")
    alarm, alarm_rep = calibrate_level(judge, budgets["alarm"], cfg)
    lw, lrep = calibrate_level(local, budgets["warning"]*cfg.warning_local_share, cfg)
    jw, jrep = calibrate_level(judge, budgets["warning"]*(1-cfg.warning_local_share), cfg)
    thresholds = {"thr_local_warn": float(lw), "thr_judge_warn": float(min(jw, alarm)),
                  "thr_judge_alarm": float(alarm)}
    print("new thresholds", thresholds, "| frozen block thresholds", bundle.thresholds, flush=True)
    rows = []
    for name, thr in (("block policy (v5/v6)", dict(bundle.thresholds)), ("streaming policy", thresholds)):
        bundle.thresholds = thr
        print(f"replay test {a.test} with {name}, freeze ON ...", flush=True)
        ts = replay(test, bundle, "test", EngineConfig(block_minutes=a.block_minutes))
        hours = ts.judge_score.notna().sum()/60
        for level, flag in (("alarm", ts.state == "alarm"), ("warning", ts.state.isin(["warning", "alarm"]))):
            n = count_events(ts, flag, merge)
            rows.append({"policy": name, "level": level, "test_hours": round(hours, 1), "events": n,
                         "events_per_100h": n/hours*100, "poisson95_upper": poisson_upper(n, hours),
                         "budget": budgets[level]})
    result = pd.DataFrame(rows)
    print(result.round(2).to_string(index=False))
    report = {"thresholds": thresholds, "method": a.method, "budgets_per_100h": budgets,
              "block_minutes": a.block_minutes, "calibration_period": a.cal, "test_period": a.test,
              "normal_file_sha256": sha256(a.normal), "policy_file": bundle.policy_path.name,
              "policy_sha256": sha256(bundle.policy_path),
              "calibration_hours": float(cs.judge_score.notna().sum()/60),
              "test": result.to_dict("records"),
              "alarm_threshold_report": flatten_report({"alarm": alarm_rep}).to_dict("records"),
              "note": "Calibrated on assumed-normal data with the final model; test period untouched."}
    Path(a.model_dir, "streaming_thresholds.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print("written", Path(a.model_dir, "streaming_thresholds.json"))


if __name__ == "__main__":
    main()
