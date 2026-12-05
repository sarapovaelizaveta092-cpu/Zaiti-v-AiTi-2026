"""Apply v6 threshold calibration to ALREADY COMPUTED v5 outputs (no PyTorch, no retraining).

What it can show with v5 files:
- judge alarm: v5 March-max threshold vs EVT / conformal on the same March blocks,
  and the realised events on the held-out March test blocks;
- local warning branch: v5 threshold applied to every month (OOF background),
  and leave-one-month-out transfer of each v6 method.
v5 has no out-of-fold judge scores, so the judge cannot be checked on other months here.

python tools/demo_on_v5.py --v5 "../hybrid_v5/outputs_v5_run_20261126" --out demo_on_v5
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import numpy as np
import pandas as pd
from src.config import load_config
from src.thresholds import (calibrate_level, rate_per_100h, poisson_upper,
                            leave_one_month_out, flatten_report)


def blocks_from_minutes(path, column):
    d = pd.read_csv(path, parse_dates=["dt"])
    return [(b, g[column].to_numpy(float), int(g.dt.iloc[0].month)) for b, g in d.groupby("block")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v5", required=True)
    parser.add_argument("--out", default="demo_on_v5")
    a = parser.parse_args()
    v5, out = Path(a.v5), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(v5/"training_config.json")
    old = json.loads((v5/"frozen_policy_v5.json").read_text(encoding="utf-8"))["thresholds"]
    merge = cfg.event_merge_minutes
    # ---- judge alarm on March (only place v5 has judge scores for normal data)
    cal = [s for _, s, _ in blocks_from_minutes(v5/"calibration_minutes.csv.gz", "judge_score")]
    test = [s for _, s, _ in blocks_from_minutes(v5/"test_minutes.csv.gz", "judge_score")]
    rows = []
    _, rep = calibrate_level(cal, cfg.budgets_events_per_100h["alarm"], cfg)
    flatten_report({"judge_alarm_march": rep}).to_csv(out/"judge_threshold_report.csv", index=False)
    for name, thr in [("v5 (максимум марта)", old["thr_judge_alarm"]),
                      ("v6 empirical (точная сетка)", rep["empirical"]["threshold"]),
                      ("v6 EVT", rep["evt"]["threshold"]),
                      ("v6 conformal", rep["conformal"]["threshold"]),
                      ("v6 max(EVT, conformal)", rep["chosen"]["threshold"])]:
        for split, blocks in (("calibration", cal), ("test", test)):
            rate, count, hours = rate_per_100h(blocks, thr, merge)
            rows.append({"policy": name, "threshold": thr, "split": split, "events": count,
                         "hours": round(hours, 1), "rate_per_100h": rate,
                         "poisson95_upper": poisson_upper(count, hours)})
    pd.DataFrame(rows).to_csv(out/"judge_alarm_march.csv", index=False)
    # ---- local warning branch: March (final local) + OOF months (fold locals)
    with np.load(v5/"oof_features.npz", allow_pickle=False) as z:
        kind, block, local = z["kind"], z["block"], z["local_held"]
    starts = pd.read_csv(v5/"block_manifest.csv").set_index("block").start
    pool = [{"block": b, "month": m, "local": s, "judge": s, "split": "calibration"}
            for b, s, m in blocks_from_minutes(v5/"calibration_minutes.csv.gz", "local_score")]
    for i in np.flatnonzero(kind == 0):
        pool.append({"block": str(block[i]), "month": int(pd.Timestamp(starts[str(block[i])]).month),
                     "local": local[i], "judge": local[i], "split": "train_oof"})
    per_month = []
    for m in sorted({p["month"] for p in pool}):
        s = [p["local"] for p in pool if p["month"] == m]
        rate, count, hours = rate_per_100h(s, old["thr_local_warn"], merge)
        per_month.append({"month": m, "blocks": len(s), "v5_thr_local_warn": old["thr_local_warn"],
                          "events": count, "hours": round(hours, 1), "rate_per_100h": rate})
    pd.DataFrame(per_month).to_csv(out/"local_v5_threshold_by_month.csv", index=False)
    target = cfg.budgets_events_per_100h["warning"]*cfg.warning_local_share
    cfg.budgets_events_per_100h = {**cfg.budgets_events_per_100h, "warning": target}
    lomo = leave_one_month_out(pool, cfg, "local", "warning")
    lomo.to_csv(out/"local_leave_one_month_out.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(per_month).round(2).to_string(index=False))
    print(lomo.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
