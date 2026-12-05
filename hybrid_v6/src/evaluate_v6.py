"""USER ENTRYPOINT (no PyTorch needed): compare the hybrid with simple baselines.

Works on any output folder that has oof_features.npz (v6, or v5 with fewer columns).
Every score is compared under identical rules: same folds, 10-minute hold,
thresholds set on OTHER folds' normal blocks, event-based metrics.

python src/evaluate_v6.py --output outputs_v6
"""
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import numpy as np
import pandas as pd
from src.config import Config, load_config, write_json
from src.local_branch import held
from src.baselines import oof_baseline_scores, available_methods, has
from src.metrics import minute_metrics, recall_at_false_rates, evaluate_cross_fold
from src.tracking import Tracker


def main():
    parser = argparse.ArgumentParser(description="Baselines and event metrics on OOF data")
    parser.add_argument("--output", default="outputs_v6")
    parser.add_argument("--methods", default=None, help="comma list, default: all available")
    parser.add_argument("--target", default="evaluation_v6", help="subfolder for results")
    args = parser.parse_args()
    out = Path(args.output)
    cfg = load_config(out/"training_config.json") if (out/"training_config.json").exists() \
        else Config().validate()
    res = out/args.target
    res.mkdir(exist_ok=True)
    with np.load(out/"oof_features.npz", allow_pickle=False) as z:
        oof = {k: z[k] for k in z.files}
    methods = args.methods.split(",") if args.methods else available_methods()
    print("Baselines:", methods, "| features:", "f26" if "f26" in oof else "local meta (v5 file)")
    scores = {"hybrid_nn": [held(s, cfg.judge_hold) for s in oof["nn_score"]],
              "hybrid_local": list(oof["local_held"])}
    if "judge_oof" in oof:
        scores["hybrid_judge"] = list(oof["judge_oof"])
    for m, s in oof_baseline_scores(oof, cfg, methods).items():
        scores[f"baseline_{m}"] = s
    ys, kinds, folds = list(oof["y"]), oof["kind"], oof["fold"]
    cross, minute, curves = [], [], []
    for name, s in scores.items():
        print("evaluating", name, flush=True)
        cross.append(evaluate_cross_fold(s, ys, kinds, folds, cfg, name, cfg.calibration_method))
        minute.append(minute_metrics(s, ys, kinds, name))
        curves.append(recall_at_false_rates(s, ys, kinds, cfg.event_merge_minutes, name=name))
    cross, minute, curves = (pd.concat(x, ignore_index=True) for x in (cross, minute, curves))
    cross.to_csv(res/"event_metrics_crossfold.csv", index=False)
    minute.to_csv(res/"minute_auc_ap.csv", index=False)
    curves.to_csv(res/"recall_at_false_rate.csv", index=False)
    summary = cross[cross.kind == -1][["score", "event_recall", "delay_median_min",
                                       "false_per_100h", "false_poisson95_upper"]].copy()
    auc = minute.groupby("score").minute_auc.mean().rename("mean_minute_auc")
    summary = summary.join(auc, on="score").sort_values("event_recall", ascending=False)
    summary.to_csv(res/"summary.csv", index=False)
    write_json(res/"evaluation_info.json", {
        "methods": methods, "features": "f26" if "f26" in oof else "local_meta_v5",
        "lightgbm": has("lightgbm"), "pyod": has("pyod"),
        "threshold_method": cfg.calibration_method,
        "judge_oof_available": "judge_oof" in oof,
        "note": "Synthetic faults only. Thresholds come from other folds' normal blocks."})
    with Tracker(out, "evaluate_baselines", cfg.use_mlflow, {"methods": methods}) as t:
        for _, r in summary.iterrows():
            t.metrics({"event_recall": r.event_recall, "false_per_100h": r.false_per_100h},
                      prefix=r.score+"/")
        t.artifact(res/"summary.csv")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
