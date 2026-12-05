"""USER ENTRYPOINT (needs PyTorch): calibrate, freeze, evaluate. Never run on import.

Changes against v5:
- thresholds by EVT (peaks-over-threshold) and/or split-conformal instead of a coarse
  201-point quantile grid whose top step was simply the March maximum;
- calibration pool = March blocks (final models) + OOF background blocks of the other
  months (fold models + cross-fitted judge), so the threshold sees seasonal variation;
- leave-one-month-out check of every threshold method;
- exact Poisson upper bound next to the bootstrap (zero events no longer reads as [0,0]);
- event-based metrics (recall, delay, false events/100h) on OOF synthetic faults at the
  frozen thresholds and with honest cross-fold thresholds;
- regime/vibration envelope flags in the episode output (domain-shift marker).
"""
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataclasses import asdict
import argparse
import json
import numpy as np
import pandas as pd
import torch
from src.config import GROUPS, EVENTS, CALIBRATION_METHODS, CALIBRATION_POOLS, \
    load_config, write_json, sha, vendor_hashes
from src.data_quality import (read_data, split_raw, make_blocks, assert_disjoint_blocks,
                              episode_segments, quality)
from src.local_branch import LocalResidualBranch
from src.neural_branch import GroupAwareNet5
from src.meta_judge import CalibratedMetaJudge, meta_features, cascade
from src.thresholds import (select_thresholds, flatten_report, leave_one_month_out,
                            event_intervals, poisson_upper, rate_per_100h)
from src.metrics import event_metrics, evaluate_cross_fold
from src.drift import regime_envelope, envelope_flags
from src.tracking import Tracker


def load_models(out, cfg):
    manifest = json.loads((out/"training_manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["artifacts"].items():
        if sha(out/name) != digest:
            raise ValueError(f"Artifact checksum mismatch: {name}")
    local = LocalResidualBranch.load(out/"local_branch.npz", cfg)
    net, judge = GroupAwareNet5(), CalibratedMetaJudge()
    net.load_state_dict(torch.load(out/"net6.pt", map_location="cpu", weights_only=True))
    judge.load_state_dict(torch.load(out/"judge6.pt", map_location="cpu", weights_only=True))
    return local, net.eval(), judge.eval()


def score_block(w, models, cfg):
    local, net, judge = models
    l = local.transform(w)
    n = net.infer(w, l, cfg, cfg.batch_size)
    j = judge.infer(meta_features(l, n), cfg, cfg.batch_size)
    return pd.DataFrame({
        "dt": w.dt.to_numpy(), "local_score": l["max_group_score"], "judge_score": j,
        "nn_score": n["nn_score"], "nn_group_idx": n["nn_group_idx"],
        "nn_history_ratio": n["nn_history_ratio"],
        "local_group_idx": l["top_group_idx"], "top_group_duration": l["top_group_duration"]})


def bootstrap_ci(counts, minutes, repeats, seed):
    counts, minutes = np.asarray(counts), np.asarray(minutes)
    if not len(counts) or minutes.sum() <= 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(counts), size=(repeats, len(counts)))
    denominator = minutes[idx].sum(axis=1)/60
    values = np.divide(counts[idx].sum(axis=1)*100, denominator,
                       out=np.full(repeats, np.nan), where=denominator > 0)
    return tuple(np.nanquantile(values, [.05, .95]).tolist())


def summarize(items, thresholds, cfg, split):
    rows, events = [], []
    for level in ("warning", "alarm"):
        counts, minutes, active = [], [], 0
        for bid, data in items:
            dec = cascade(data.judge_score, data.local_score, thresholds)
            ready, flag = dec[level+"_ready"], dec[level]
            intervals = event_intervals(flag, cfg.event_merge_minutes)
            counts.append(len(intervals))
            minutes.append(int(ready.sum()))
            active += int(flag.sum())
            for a, z in intervals:
                events.append({"split": split, "level": level, "block": bid,
                               "start": data.dt.iloc[a], "end": data.dt.iloc[z],
                               "active_minutes": int(flag[a:z+1].sum())})
        hours = sum(minutes)/60
        lo, hi = bootstrap_ci(counts, minutes, cfg.bootstrap_repeats,
                              cfg.seed+(0 if level == "warning" else 1))
        rate = sum(counts)/hours*100 if hours else np.nan
        rows.append({"split": split, "level": level, "monitoring_hours": hours,
                     "events": sum(counts), "events_per_100h": rate,
                     "bootstrap90_low": lo, "bootstrap90_high": hi,
                     "poisson95_upper_per_100h": poisson_upper(sum(counts), hours),
                     "active_minutes": active,
                     "within_budget": bool(rate <= cfg.budgets_events_per_100h[level]),
                     "status": "ASSUMED_NORMAL"})
    return rows, events


def infer_frame(df, models, cfg, thresholds, envelope=None):
    out = pd.DataFrame({"dt": df.dt.to_numpy(), "quality": quality(df).to_numpy()})
    float_cols = ["local_score", "judge_score", "nn_score", "nn_history_ratio",
                  "top_group_duration"]
    for c in float_cols:
        out[c] = np.nan
    out["nn_history_ratio"] = 0.
    out["top_group_duration"] = 0.
    for c in ("nn_group_idx", "local_group_idx"):
        out[c] = -1
    for c in ("warning", "alarm", "warning_ready", "alarm_ready"):
        out[c] = False
    lookup = pd.Index(df.dt)
    for bid, segment in episode_segments(df, cfg):
        scored = score_block(segment, models, cfg)
        decision = cascade(scored.judge_score, scored.local_score, thresholds)
        positions = lookup.get_indexer(scored.dt)
        for c in float_cols+["nn_group_idx", "local_group_idx"]:
            out.loc[positions, c] = scored[c].to_numpy()
        for c, v in decision.items():
            out.loc[positions, c] = v
    out["state"] = np.select([out.alarm, out.warning, ~out.warning_ready],
                             ["high_judge", "warning", "unavailable"],
                             default="no_threshold_exceedance")
    out["local_group"] = out.local_group_idx.map(dict(enumerate(GROUPS)))
    out["nn_group"] = out.nn_group_idx.map(dict(enumerate(GROUPS)))
    if envelope:
        regime, vib = envelope_flags(df, envelope)
        out["regime_out_of_train_envelope"] = regime
        out["vibration_out_of_train_envelope"] = vib
        # An alarm while the operating regime itself is unseen may be a domain shift.
        out["alarm_under_unseen_regime"] = out.alarm & out.regime_out_of_train_envelope
    return out


def build_pool(out, cfg, calibration):
    """March blocks scored by final models + (optionally) OOF kind-0 blocks of other months."""
    pool = [{"block": bid, "split": "calibration", "source": "march_final",
             "month": int(pd.Timestamp(d.dt.iloc[0]).month),
             "judge": d.judge_score.to_numpy(), "local": d.local_score.to_numpy()}
            for bid, d in calibration]
    if cfg.calibration_pool == "march_and_oof":
        with np.load(out/"oof_features.npz", allow_pickle=False) as z:
            oof = {k: z[k] for k in z.files}
        if "judge_oof" not in oof:
            raise ValueError("oof_features.npz has no judge_oof (v5 output?). "
                             "Retrain with train_v6.py or use --calibration-pool march")
        starts = pd.read_csv(out/"block_manifest.csv").set_index("block").start
        for i in np.flatnonzero(oof["kind"] == 0):
            b = str(oof["block"][i])
            pool.append({"block": b, "split": "train_oof", "source": "oof_train",
                         "month": int(pd.Timestamp(starts[b]).month),
                         "judge": oof["judge_oof"][i], "local": oof["local_held"][i]})
    return pool


def main():
    parser = argparse.ArgumentParser(description="USER RUN ONLY: calibrate, freeze and evaluate v6")
    parser.add_argument("--output", default="outputs_v6")
    for name in ("normal", "ks1", "ks2", "vendor"):
        parser.add_argument("--"+name, default=None)
    parser.add_argument("--calibration-method", default=None, choices=CALIBRATION_METHODS)
    parser.add_argument("--calibration-pool", default=None, choices=CALIBRATION_POOLS)
    parser.add_argument("--resume-frozen", action="store_true",
                        help="a previous run froze the policy and then crashed; recompute it "
                             "and continue only if it is byte-identical to the frozen one")
    args = parser.parse_args()
    out = Path(args.output)
    previous_digest = None
    if (out/"frozen_policy_v6.json").exists():
        if not args.resume_frozen:
            raise FileExistsError("Policy already frozen. Use a new trained output directory.")
        previous_digest = sha(out/"frozen_policy_v6.json")
    cfg = load_config(out/"training_config.json")
    cfg.output_dir = args.output
    for attr, value in [("normal_path", args.normal), ("ks1_path", args.ks1),
                        ("ks2_path", args.ks2), ("vendor_dir", args.vendor),
                        ("calibration_method", args.calibration_method),
                        ("calibration_pool", args.calibration_pool)]:
        if value is not None:
            setattr(cfg, attr, value)
    cfg.validate()
    manifest = json.loads((out/"training_manifest.json").read_text(encoding="utf-8"))
    if sha(cfg.normal_path) != manifest["normal_sha256"]:
        raise ValueError("Background file differs from training; do not silently reuse partitions")
    torch.set_num_threads(cfg.torch_threads)
    torch.use_deterministic_algorithms(True)
    tracker = Tracker(out, "calibrate_and_eval", cfg.use_mlflow,
                      {"calibration_method": cfg.calibration_method,
                       "calibration_pool": cfg.calibration_pool})
    models = load_models(out, cfg)
    raw = split_raw(read_data(cfg.normal_path), cfg)
    parts = {name: make_blocks(d, cfg, name)[0] for name, d in raw.items()}
    assert_disjoint_blocks(parts)
    calibration = [(bid, score_block(w, models, cfg)) for bid, w in parts["calibration"]]
    pool = build_pool(out, cfg, calibration)
    thresholds, report = select_thresholds(pool, cfg)
    flatten_report(report).to_csv(out/"threshold_report.csv", index=False)
    lomo = pd.concat([leave_one_month_out(pool, cfg, "judge", "alarm"),
                      leave_one_month_out(pool, cfg, "local", "warning")], ignore_index=True)
    lomo.to_csv(out/"leave_one_month_out.csv", index=False)
    train_ok = raw["train"].loc[quality(raw["train"]).eq("ok")]
    envelope = regime_envelope(train_ok, cfg.regime_envelope_quantiles)
    policy = {"config": asdict(cfg), "thresholds": thresholds,
              "threshold_method": cfg.calibration_method,
              "calibration_pool": cfg.calibration_pool,
              "calibration_pool_blocks": {s: sum(p["source"] == s for p in pool)
                                          for s in sorted({p["source"] for p in pool})},
              "regime_envelope": envelope,
              "normalizations": {"judge_center": models[2].center.tolist(),
                                 "judge_scale": models[2].scale.tolist(),
                                 "local_center": models[0].lcenter.tolist(),
                                 "local_mad": models[0].lmad.tolist(),
                                 "global_center": models[0].gcenter.tolist(),
                                 "global_mad": models[0].gmad.tolist()},
              "artifacts": manifest["artifacts"],
              "training_manifest_sha256": sha(out/"training_manifest.json"),
              "calibration_input_sha256": sha(cfg.normal_path),
              "vendor": vendor_hashes(cfg.vendor_dir),
              "alarm_rule": "finite(judge_score) AND judge_score > thr_judge_alarm",
              "warning_rule": "judge > thr_judge_warn OR local_held10 > thr_local_warn",
              "threshold_selection_uses_test_or_KS": False,
              "status": "RESEARCH_NOT_NEW_EXTERNAL_VALIDATION"}
    if previous_digest is not None:
        check = out/"frozen_policy_v6.recheck.json"
        write_json(check, policy)
        if sha(check) != previous_digest:
            raise RuntimeError("Recomputed policy differs from the frozen one; keep the frozen "
                               "policy and investigate (see frozen_policy_v6.recheck.json)")
        check.unlink()
    write_json(out/"frozen_policy_v6.json", policy)
    digest = sha(out/"frozen_policy_v6.json")
    (out/"frozen_policy_v6.sha256").write_text(digest+"\n", encoding="ascii")
    tracker.params(thresholds)
    # ---------------- nothing below may change the policy ----------------
    by_source = []
    groups = {("source", s): [p for p in pool if p["source"] == s] for s in {p["source"] for p in pool}}
    groups.update({("month", m): [p for p in pool if p["month"] == m] for m in {p["month"] for p in pool}})
    for (kind, key), items in sorted(groups.items(), key=lambda x: (x[0][0], str(x[0][1]))):
        for level, col, thr in (("alarm", "judge", thresholds["thr_judge_alarm"]),
                                ("warning_local", "local", thresholds["thr_local_warn"])):
            rate, count, hours = rate_per_100h([p[col] for p in items], thr, cfg.event_merge_minutes)
            by_source.append({"group_by": kind, "group": key, "level": level, "blocks": len(items),
                              "events": count, "hours": hours, "rate_per_100h": rate,
                              "poisson95_upper_per_100h": poisson_upper(count, hours),
                              "note": "IN-SAMPLE for calibration pool"})
    pd.DataFrame(by_source).to_csv(out/"calibration_by_source.csv", index=False)
    normal_rows, event_rows = [], []
    for split in ("calibration", "test"):
        items = calibration if split == "calibration" else [
            (bid, score_block(w, models, cfg)) for bid, w in parts[split]]
        metrics, events = summarize(items, thresholds, cfg, split)
        normal_rows.extend(metrics)
        event_rows.extend(events)
        details = [d.assign(block=bid, **cascade(d.judge_score, d.local_score, thresholds))
                   for bid, d in items]
        pd.concat(details, ignore_index=True).to_csv(out/f"{split}_minutes.csv.gz", index=False)
    for r in normal_rows:
        tracker.metrics({f"{r['split']}_{r['level']}_rate": r["events_per_100h"],
                         f"{r['split']}_{r['level']}_poisson95": r["poisson95_upper_per_100h"]})
    # Event-based metrics on OOF synthetic faults (judge is cross-fitted, never saw these).
    with np.load(out/"oof_features.npz", allow_pickle=False) as z:
        oof = {k: z[k] for k in z.files}
    em = event_metrics(list(oof["judge_oof"]), list(oof["y"]), oof["kind"],
                       thresholds["thr_judge_alarm"], cfg.event_merge_minutes, "judge_alarm_frozen")
    em.to_csv(out/"event_metrics_frozen_policy.csv", index=False)
    cross = pd.concat([evaluate_cross_fold(list(oof[k]), list(oof["y"]), oof["kind"], oof["fold"],
                                           cfg, name, "max_evt_conformal")
                       for k, name in (("judge_oof", "judge"), ("nn_score", "nn"),
                                       ("local_held", "local"))], ignore_index=True)
    cross.to_csv(out/"event_metrics_crossfold.csv", index=False)
    overall = em[em.kind == -1].iloc[0]
    tracker.metrics({"synthetic_event_recall": overall.event_recall,
                     "synthetic_delay_median": overall.delay_median_min})
    episode_rows = []
    for name, path in [("КС-1", cfg.ks1_path), ("КС-2", cfg.ks2_path)]:
        data = read_data(path)
        full = infer_frame(data, models, cfg, thresholds, envelope)
        n = min(300, len(data))
        prefix = infer_frame(data.iloc[:n].reset_index(drop=True), models, cfg, thresholds, envelope)
        pd.testing.assert_frame_equal(prefix, full.iloc[:n].reset_index(drop=True),
                                      check_exact=False, rtol=1e-5, atol=1e-5)
        full.to_csv(out/f"episode_{name}.csv", index=False)
        for level in ("warning", "alarm"):
            hit = full[level]
            where = full.loc[hit].iloc[0] if hit.any() else None
            first = pd.Timestamp(where["dt"]) if where is not None else pd.NaT
            episode_rows.append({
                "source": name, "level": level, "first": first,
                "local_group": where["local_group"] if where is not None else None,
                "nn_group": where["nn_group"] if where is not None else None,
                "lead_to_UNCONFIRMED_reference_min":
                    (pd.Timestamp(EVENTS[name])-first).total_seconds()/60 if hit.any() else np.nan,
                "active_minutes": int(hit.sum()), "ready_minutes": int(full[level+"_ready"].sum()),
                "share_alarm_under_unseen_regime":
                    float(full.alarm_under_unseen_regime[full.alarm].mean()) if full.alarm.any() else np.nan,
                "share_rows_regime_outside_envelope": float(full.regime_out_of_train_envelope.mean()),
                "status": "NO_CONFIRMED_ONSET_LABEL_PREVIOUSLY_INSPECTED"})
    pd.DataFrame(normal_rows).to_csv(out/"normal_metrics.csv", index=False)
    pd.DataFrame(event_rows, columns=["split", "level", "block", "start", "end",
                                     "active_minutes"]).to_csv(out/"normal_events.csv", index=False)
    pd.DataFrame(episode_rows).to_csv(out/"episode_metrics.csv", index=False)
    if sha(out/"frozen_policy_v6.json") != digest:
        raise RuntimeError("Policy changed after freeze")
    write_json(out/"evaluation_manifest.json", {
        "frozen_policy_sha256": digest, "prefix_n300_checks": "passed for both KS",
        "threshold_method": cfg.calibration_method, "calibration_pool": cfg.calibration_pool,
        "limits": ["Calibration pool mixes final-model (March) and fold-model (OOF) scores; "
                   "see calibration_by_source.csv for each part.",
                   "Event metrics use synthetic faults; real fault labels are unavailable.",
                   "Conformal guarantee assumes exchangeable normal blocks; seasons break it, "
                   "leave_one_month_out.csv shows by how much.",
                   "KS and March were already inspected; adaptive development comparison."]})
    for f in ("threshold_report.csv", "leave_one_month_out.csv", "event_metrics_crossfold.csv"):
        tracker.artifact(out/f)
    tracker.close()
    print("Calibration/evaluation finished. Next: evaluate_v6.py, drift_v6.py, export_v6.py")


if __name__ == "__main__":
    main()
