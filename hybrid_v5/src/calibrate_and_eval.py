"""USER ENTRYPOINT: calibration, freeze, bootstrap, evaluation and prefix checks.

None of these operations runs on import. Never run this file just to check code.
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
from src.config import Config, GROUPS, EVENTS, write_json, sha, vendor_hashes
from src.data_quality import (read_data, split_raw, make_blocks, assert_disjoint_blocks,
                              episode_segments, quality)
from src.local_branch import LocalResidualBranch
from src.neural_branch import GroupAwareNet5
from src.meta_judge import CalibratedMetaJudge, meta_features, cascade


def load_models(out, cfg):
    manifest = json.loads((out/"training_manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["artifacts"].items():
        if sha(out/name) != digest:
            raise ValueError(f"Artifact checksum mismatch: {name}")
    local = LocalResidualBranch.load(out/"local_branch.npz", cfg)
    net, judge = GroupAwareNet5(), CalibratedMetaJudge()
    net.load_state_dict(torch.load(out/"net5.pt", map_location="cpu", weights_only=True))
    judge.load_state_dict(torch.load(out/"judge5.pt", map_location="cpu", weights_only=True))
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


def event_intervals(flag, merge_minutes):
    """One continuous minute sequence only; never merge across blocks or gaps."""
    pos = np.flatnonzero(np.asarray(flag, dtype=bool))
    if not len(pos):
        return []
    cuts = np.flatnonzero(np.diff(pos) > merge_minutes+1)+1
    return [(int(p[0]), int(p[-1])) for p in np.split(pos, cuts)]


def event_count(flag, merge_minutes):
    p = np.flatnonzero(flag)
    return int(1+np.sum(np.diff(p) > merge_minutes+1)) if len(p) else 0


def threshold_grid(values, count):
    x = np.concatenate([np.asarray(v)[np.isfinite(v)] for v in values])
    if not len(x):
        raise ValueError("No finite calibration scores")
    return np.unique(np.r_[np.quantile(x, np.linspace(0, 1, count)),
                            np.nextafter(x.max(), np.inf)])


def select_thresholds(calibration, cfg):
    """No test or KS data argument. Count ALL events, not monotonic binary search."""
    if not calibration or any(not key.startswith("calibration_") for key, _ in calibration):
        raise ValueError("Calibration blocks only")
    js = [d.judge_score.to_numpy() for _, d in calibration]
    ds = [d.local_score.to_numpy() for _, d in calibration]
    judge_hours = sum(np.isfinite(v).sum() for v in js)/60
    warning_hours = sum((np.isfinite(j)|np.isfinite(d)).sum() for j, d in zip(js, ds))/60
    if min(judge_hours, warning_hours) <= 0:
        raise ValueError("No monitored calibration time")
    alarm_scan = []
    for threshold in threshold_grid(js, cfg.calibration_grid):
        count = sum(event_count(np.isfinite(j) & (j > threshold), cfg.event_merge_minutes) for j in js)
        alarm_scan.append({"stage": "alarm", "thr_judge_alarm": float(threshold),
                           "events": count, "hours": judge_hours,
                           "rate": count/judge_hours*100})
    feasible = [r for r in alarm_scan if r["rate"] <= cfg.budgets_events_per_100h["alarm"]]
    alarm = feasible[0]["thr_judge_alarm"]
    dg = threshold_grid(ds, cfg.warning_grid)
    jg = np.unique(np.r_[threshold_grid(js, cfg.warning_grid), alarm])
    jg = jg[jg <= alarm]
    warning_scan = []
    # Cache each branch's masks; avoids feature/model recomputation in the grid.
    dflags = [[np.isfinite(d) & (d > t) for d in ds] for t in dg]
    jflags = [[np.isfinite(j) & (j > t) for j in js] for t in jg]
    for a, dt in enumerate(dg):
        for z, jt in enumerate(jg):
            count = sum(event_count(d|j, cfg.event_merge_minutes)
                        for d, j in zip(dflags[a], jflags[z]))
            rate = count/warning_hours*100
            warning_scan.append({
                "stage": "warning", "thr_local_warn": float(dt),
                "thr_judge_warn": float(jt), "events": count, "hours": warning_hours,
                "rate": rate, "rank_cost": a/max(1, len(dg)-1)+z/max(1, len(jg)-1),
                "max_rank": max(a/max(1, len(dg)-1), z/max(1, len(jg)-1))})
    feasible = [r for r in warning_scan if r["rate"] <= cfg.budgets_events_per_100h["warning"]]
    if not feasible:
        raise ValueError("No warning threshold pair meets budget")
    chosen = min(feasible, key=lambda r: (r["rank_cost"], r["max_rank"],
                                         r["thr_local_warn"], r["thr_judge_warn"]))
    thresholds = {k: chosen[k] for k in ("thr_local_warn", "thr_judge_warn")}
    thresholds["thr_judge_alarm"] = alarm
    return thresholds, pd.DataFrame(alarm_scan+warning_scan)


def bootstrap_ci(counts, minutes, repeats, seed):
    """Block bootstrap conditional on observed blocks; not a guarantee for unseen faults."""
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
                     "active_minutes": active,
                     "within_budget": bool(rate <= cfg.budgets_events_per_100h[level]),
                     "status": "ASSUMED_NORMAL_PREVIOUSLY_INSPECTED_DEVELOPMENT"})
    return rows, events


def infer_frame(df, models, cfg, thresholds):
    out = pd.DataFrame({"dt": df.dt.to_numpy(), "quality": quality(df).to_numpy()})
    float_cols = ["local_score", "judge_score", "nn_score", "nn_history_ratio",
                  "top_group_duration"]
    for c in float_cols:
        out[c] = np.nan
    # Stable metadata even if a prefix ends before a segment is long enough.
    # Otherwise future completion of that segment would turn prior NaNs into 0s.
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
    return out


def main():
    parser = argparse.ArgumentParser(description="USER RUN ONLY: calibrate, freeze and evaluate v5")
    parser.add_argument("--output", default="outputs_v5")
    for name in ("normal", "ks1", "ks2", "vendor"):
        parser.add_argument("--"+name, default=None)
    args = parser.parse_args()
    out = Path(args.output)
    if (out/"frozen_policy_v5.json").exists():
        raise FileExistsError("Policy already frozen. Preserve it; use a new trained output directory.")
    cfg = Config(**json.loads((out/"training_config.json").read_text(encoding="utf-8"))).validate()
    cfg.output_dir = args.output
    for attr, value in [("normal_path", args.normal), ("ks1_path", args.ks1),
                        ("ks2_path", args.ks2), ("vendor_dir", args.vendor)]:
        if value is not None:
            setattr(cfg, attr, value)
    manifest = json.loads((out/"training_manifest.json").read_text(encoding="utf-8"))
    if sha(cfg.normal_path) != manifest["normal_sha256"]:
        raise ValueError("Background file differs from training; do not silently reuse partitions")
    torch.set_num_threads(cfg.torch_threads)
    torch.use_deterministic_algorithms(True)
    models = load_models(out, cfg)
    raw = split_raw(read_data(cfg.normal_path), cfg)
    parts = {name: make_blocks(d, cfg, name)[0] for name, d in raw.items()}
    assert_disjoint_blocks(parts)
    for name in parts:
        if not parts[name]:
            raise ValueError(f"No blocks in {name}")
    calibration = [(bid, score_block(w, models, cfg)) for bid, w in parts["calibration"]]
    thresholds, scan = select_thresholds(calibration, cfg)
    scan.to_csv(out/"calibration_grid.csv", index=False)
    policy = {"config": asdict(cfg), "thresholds": thresholds,
              "normalizations": {"judge_center": models[2].center.tolist(),
                                 "judge_scale": models[2].scale.tolist(),
                                 "local_center": models[0].lcenter.tolist(),
                                 "local_mad": models[0].lmad.tolist(),
                                 "global_center": models[0].gcenter.tolist(),
                                 "global_mad": models[0].gmad.tolist(),
                                 "local_sha256": sha(out/"local_branch.npz")},
              "artifacts": manifest["artifacts"],
              "training_manifest_sha256": sha(out/"training_manifest.json"),
              "calibration_input_sha256": sha(cfg.normal_path),
              "vendor": vendor_hashes(cfg.vendor_dir),
              "alarm_rule": "finite(judge_score) AND judge_score > thr_judge_alarm",
              "warning_rule": "judge > thr_judge_warn OR local_held10 > thr_local_warn",
              "threshold_selection_uses_test_or_KS": False,
              "status": "RESEARCH_NOT_NEW_EXTERNAL_VALIDATION"}
    write_json(out/"frozen_policy_v5.json", policy)
    digest = sha(out/"frozen_policy_v5.json")
    (out/"frozen_policy_v5.sha256").write_text(digest+"\n", encoding="ascii")
    # NO test/KS score has been computed above this freeze.
    normal_rows, event_rows = [], []
    for split in ("calibration", "test"):
        items = calibration if split == "calibration" else [
            (bid, score_block(w, models, cfg)) for bid, w in parts[split]]
        metrics, events = summarize(items, thresholds, cfg, split)
        normal_rows.extend(metrics)
        event_rows.extend(events)
        details = []
        for bid, d in items:
            details.append(d.assign(block=bid, **cascade(d.judge_score, d.local_score, thresholds)))
        pd.concat(details, ignore_index=True).to_csv(out/f"{split}_minutes.csv.gz", index=False)
    episode_rows = []
    for name, path in [("КС-1", cfg.ks1_path), ("КС-2", cfg.ks2_path)]:
        data = read_data(path)
        full = infer_frame(data, models, cfg, thresholds)
        # Explicit user-run-only prefix check; NOT executed by the code author.
        n = min(300, len(data))
        prefix = infer_frame(data.iloc[:n].reset_index(drop=True), models, cfg, thresholds)
        pd.testing.assert_frame_equal(prefix, full.iloc[:n].reset_index(drop=True),
                                      check_exact=False, rtol=1e-5, atol=1e-5)
        full.to_csv(out/f"episode_{name}.csv", index=False)
        for level in ("warning", "alarm"):
            hit = full[level]
            first = full.dt.loc[hit].iloc[0] if hit.any() else pd.NaT
            where = full.loc[hit].iloc[0] if hit.any() else None
            episode_rows.append({
                "source": name, "level": level, "first": first,
                "local_group": where.local_group if where is not None else None,
                "nn_group": where.nn_group if where is not None else None,
                "lead_to_UNCONFIRMED_reference_min":
                    (pd.Timestamp(EVENTS[name])-first).total_seconds()/60 if hit.any() else np.nan,
                "status": "NO_CONFIRMED_ONSET_LABEL_PREVIOUSLY_INSPECTED"})
    pd.DataFrame(normal_rows).to_csv(out/"normal_metrics.csv", index=False)
    pd.DataFrame(event_rows, columns=["split", "level", "block", "start", "end",
                                     "active_minutes"]).to_csv(out/"normal_events.csv", index=False)
    pd.DataFrame(episode_rows).to_csv(out/"episode_metrics.csv", index=False)
    if sha(out/"frozen_policy_v5.json") != digest:
        raise RuntimeError("Policy changed after freeze")
    write_json(out/"evaluation_manifest.json", {
        "frozen_policy_sha256": digest, "prefix_n300_checks": "passed for both KS",
        "artifacts_verified": True, "bootstrap_unit": "complete nonoverlapping blocks",
        "bootstrap_confidence": .90,
        "limits": ["Bootstrap all-zero samples can produce [0,0]; this is not a rare-event upper bound.",
                   "Actual normal health and fault-onset labels are unavailable.",
                   "KS and March were already inspected; adaptive development comparison.",
                   "No claim of mechanical diagnosis, safety or deployment reliability."]})
    print("Calibration/evaluation finished. Run export_v5.py explicitly.")


if __name__ == "__main__":
    main()
