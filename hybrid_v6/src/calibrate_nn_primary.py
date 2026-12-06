"""USER ENTRYPOINT (needs PyTorch): decision variant "нейросеть решает, судья — фильтр".

Причина: абляция (evaluation_v6/summary.csv) показала, что при рабочем бюджете
1 тревога / 100 ч одна нейросеть находит больше дефектов, чем решение мета-судьи.

Логика решения (все оценки удержаны 10 мин, как в v6):
- тревога-кандидат: nn_held > thr_nn_alarm;
- тревога: кандидат И судья подтверждает (judge > thr_judge_confirm);
  кандидат без подтверждения (или пока судья не готов) понижается до предупреждения;
- предупреждение: nn_held > thr_nn_warn ИЛИ local_held > thr_local_warn ИЛИ понижённая тревога.

Веса не переобучаются: используются net6.pt / judge6.pt / oof_features.npz из outputs_v6.
Замороженная политика v6 (frozen_policy_v6.json) не меняется; новая пишется в
outputs_v6/nn_primary/ со своей контрольной суммой ДО любой оценки на тесте и КС.
"""
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import numpy as np
import pandas as pd
import torch
from src.config import GROUPS, EVENTS, load_config, write_json, sha
from src.data_quality import read_data, split_raw, make_blocks, assert_disjoint_blocks, \
    episode_segments, quality
from src.local_branch import held
from src.thresholds import select_thresholds, calibrate_level, leave_one_month_out, \
    event_intervals, poisson_upper
from src.metrics import event_metrics
from src.calibrate_and_eval_v6 import load_models, score_block, bootstrap_ci


# ------------------------------------------------------------------ decision
def decide(nn_h, local_h, judge, thr):
    n, l, j = (np.asarray(x, float) for x in (nn_h, local_h, judge))
    nf, lf, jf = np.isfinite(n), np.isfinite(l), np.isfinite(j)
    cand = nf & (n > thr["thr_nn_alarm"])
    confirm = jf & (j > thr["thr_judge_confirm"])
    alarm = cand & confirm
    downgraded = cand & ~confirm
    warning = (nf & (n > thr["thr_nn_warn"])) | (lf & (l > thr["thr_local_warn"])) | downgraded | alarm
    return {"warning": warning, "alarm": alarm, "downgraded": downgraded,
            "warning_ready": nf | lf, "alarm_ready": nf}


def calibrate(pool, cfg):
    """pool items: nn (held), local (held), judge. Только блоки нормы."""
    base = [{"judge": p["nn"], "local": p["local"], "split": p.get("split", "")} for p in pool]
    t, report = select_thresholds(base, cfg)
    # судья-фильтр: мягкий порог на бюджете предупреждений — он лишь подтверждает
    jc, jrep = calibrate_level([p["judge"] for p in pool], cfg.budgets_events_per_100h["warning"], cfg)
    report["judge_confirm"] = jrep
    thr = {"thr_nn_alarm": t["thr_judge_alarm"], "thr_nn_warn": t["thr_judge_warn"],
           "thr_local_warn": t["thr_local_warn"], "thr_judge_confirm": float(jc)}
    return thr, report


def as_score(flag, ready):
    s = np.where(flag, 1., 0.)
    s[~ready] = np.nan
    return s


def summarize(items, thr, cfg, split):
    rows = []
    for level in ("warning", "alarm"):
        counts, minutes = [], []
        for _, d in items:
            dec = decide(d.nn_held, d.local_score, d.judge_score, thr)
            counts.append(len(event_intervals(dec[level], cfg.event_merge_minutes)))
            minutes.append(int(dec[level+"_ready"].sum()))
        hours = sum(minutes)/60
        lo, hi = bootstrap_ci(counts, minutes, cfg.bootstrap_repeats, cfg.seed+(level == "alarm"))
        rows.append({"split": split, "level": level, "monitoring_hours": hours,
                     "events": sum(counts), "events_per_100h": sum(counts)/hours*100 if hours else np.nan,
                     "poisson95_upper_per_100h": poisson_upper(sum(counts), hours),
                     "bootstrap90_low": lo, "bootstrap90_high": hi})
    return rows


def synthetic_metrics(oof, thr, cfg, name):
    """Событийные метрики на OOF-синтетике для итогового решения (тревога и любой сигнал)."""
    nn_h = [held(s, cfg.judge_hold) for s in oof["nn_score"]]
    out = []
    for level in ("alarm", "warning"):
        scores = []
        for i in range(len(nn_h)):
            dec = decide(nn_h[i], oof["local_held"][i], oof["judge_oof"][i], thr)
            scores.append(as_score(dec[level], dec[level+"_ready"]))
        m = event_metrics(scores, list(oof["y"]), oof["kind"], .5, cfg.event_merge_minutes,
                          f"{name}_{level}")
        out.append(m.assign(level=level))
    return pd.concat(out, ignore_index=True)


def cross_fold(oof, cfg):
    """Честные пороги: калибровка только на норме других фолдов."""
    nn_h = [held(s, cfg.judge_hold) for s in oof["nn_score"]]
    parts = []
    for f in sorted(set(oof["fold"].tolist())):
        pool = [{"nn": nn_h[i], "local": oof["local_held"][i], "judge": oof["judge_oof"][i]}
                for i in np.flatnonzero((oof["kind"] == 0) & (oof["fold"] != f))]
        thr, _ = calibrate(pool, cfg)
        idx = np.flatnonzero(oof["fold"] == f)
        sub = {k: (oof[k][idx] if k in ("kind", "fold", "y", "local_held", "judge_oof", "nn_score") else oof[k])
               for k in oof}
        m = synthetic_metrics(sub, thr, cfg, "nn_primary")
        parts.append(m.assign(fold=int(f), **{k: v for k, v in thr.items()}))
    allm = pd.concat(parts, ignore_index=True)
    rows = []
    for (level, kind), g in allm.groupby(["level", "kind"]):
        row = {"level": level, "kind": int(kind), "kind_name": g.kind_name.iloc[0],
               "cases": int(g.cases.sum()), "false_events": int(g.false_events.sum()),
               "normal_ready_hours": float(g.normal_ready_hours.sum())}
        row["false_per_100h"] = row["false_events"]/row["normal_ready_hours"]*100
        row["false_poisson95_upper"] = poisson_upper(row["false_events"], row["normal_ready_hours"])
        if kind != 0:
            row["event_recall"] = float((g.event_recall*g.cases).sum()/g.cases.sum())
            row["delay_median_min"] = float(np.nanmedian(g.delay_median_min))
        rows.append(row)
    return pd.DataFrame(rows), allm


def episode(df, models, cfg, thr):
    out = pd.DataFrame({"dt": df.dt.to_numpy(), "quality": quality(df).to_numpy()})
    for c in ("nn_held", "local_score", "judge_score"):
        out[c] = np.nan
    for c in ("warning", "alarm", "downgraded"):
        out[c] = False
    out["local_group_idx"] = -1
    out["nn_group_idx"] = -1
    lookup = pd.Index(df.dt)
    for _, seg in episode_segments(df, cfg):
        s = score_block(seg, models, cfg)
        s["nn_held"] = held(s.nn_score.to_numpy(), cfg.judge_hold)
        dec = decide(s.nn_held, s.local_score, s.judge_score, thr)
        pos = lookup.get_indexer(s.dt)
        for c in ("nn_held", "local_score", "judge_score", "local_group_idx", "nn_group_idx"):
            out.loc[pos, c] = s[c].to_numpy()
        for c in ("warning", "alarm", "downgraded"):
            out.loc[pos, c] = dec[c]
    out["local_group"] = out.local_group_idx.map(dict(enumerate(GROUPS)))
    out["nn_group"] = out.nn_group_idx.map(dict(enumerate(GROUPS)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="outputs_v6")
    for name in ("normal", "ks1", "ks2"):
        ap.add_argument("--"+name, default=None)
    args = ap.parse_args()
    out = Path(args.output)
    res = out/"nn_primary"
    res.mkdir(exist_ok=True)
    cfg = load_config(out/"training_config.json")
    for attr, v in [("normal_path", args.normal), ("ks1_path", args.ks1), ("ks2_path", args.ks2)]:
        if v is not None:
            setattr(cfg, attr, v)
    cfg.validate()
    torch.set_num_threads(cfg.torch_threads)
    torch.use_deterministic_algorithms(True)
    models = load_models(out, cfg)
    raw = split_raw(read_data(cfg.normal_path), cfg)
    parts = {k: make_blocks(d, cfg, k)[0] for k, d in raw.items()}
    assert_disjoint_blocks(parts)

    def scored(blocks):
        items = []
        for bid, w in blocks:
            d = score_block(w, models, cfg)
            d["nn_held"] = held(d.nn_score.to_numpy(), cfg.judge_hold)
            items.append((bid, d))
        return items

    print("[1/5] калибровочный пул", flush=True)
    calibration = scored(parts["calibration"])
    with np.load(out/"oof_features.npz", allow_pickle=False) as z:
        oof = {k: z[k] for k in z.files}
    starts = pd.read_csv(out/"block_manifest.csv").set_index("block").start
    pool = [{"nn": d.nn_held.to_numpy(), "local": d.local_score.to_numpy(),
             "judge": d.judge_score.to_numpy(), "split": "calibration",
             "month": int(pd.Timestamp(d.dt.iloc[0]).month)} for _, d in calibration]
    for i in np.flatnonzero(oof["kind"] == 0):
        pool.append({"nn": held(oof["nn_score"][i], cfg.judge_hold), "local": oof["local_held"][i],
                     "judge": oof["judge_oof"][i], "split": "train_oof",
                     "month": int(pd.Timestamp(starts[str(oof["block"][i])]).month)})
    thr, report = calibrate(pool, cfg)
    policy = {"variant": "nn_primary_judge_filter", "thresholds": thr,
              "alarm_rule": "nn_held > thr_nn_alarm AND judge > thr_judge_confirm",
              "downgrade_rule": "nn_held > thr_nn_alarm AND NOT confirmed -> warning",
              "warning_rule": "nn_held > thr_nn_warn OR local_held > thr_local_warn OR downgraded",
              "calibration_pool_blocks": len(pool),
              "base_policy_sha256": sha(out/"frozen_policy_v6.json"),
              "threshold_selection_uses_test_or_KS": False}
    write_json(res/"policy_nn_primary.json", policy)
    digest = sha(res/"policy_nn_primary.json")
    (res/"policy_nn_primary.sha256").write_text(digest+"\n", encoding="ascii")
    json.dump(report, open(res/"threshold_report.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=float)
    print("пороги:", thr, flush=True)
    # ------------- ниже политика не меняется -------------
    print("[2/5] норма: калибровка и тест", flush=True)
    rows = summarize(calibration, thr, cfg, "calibration")
    rows += summarize(scored(parts["test"]), thr, cfg, "test")
    pd.DataFrame(rows).to_csv(res/"normal_metrics.csv", index=False)
    print("[3/5] по месяцам", flush=True)
    npool = [{"judge": p["nn"], "local": p["local"], "month": p["month"]} for p in pool]
    pd.concat([leave_one_month_out(npool, cfg, "judge", "alarm").assign(score="nn"),
               leave_one_month_out(npool, cfg, "local", "warning")],
              ignore_index=True).to_csv(res/"leave_one_month_out.csv", index=False)
    print("[4/5] синтетика", flush=True)
    synthetic_metrics(oof, thr, cfg, "frozen").to_csv(res/"event_metrics_frozen.csv", index=False)
    cross, per_fold = cross_fold(oof, cfg)
    cross.to_csv(res/"event_metrics_crossfold.csv", index=False)
    per_fold.to_csv(res/"event_metrics_crossfold_by_fold.csv", index=False)
    print("[5/5] КС-1, КС-2", flush=True)
    ep_rows = []
    for name, path in [("КС-1", cfg.ks1_path), ("КС-2", cfg.ks2_path)]:
        full = episode(read_data(path), models, cfg, thr)
        full.to_csv(res/f"episode_{name}.csv", index=False)
        for level in ("warning", "alarm"):
            hit = full[level].to_numpy(bool)
            first = pd.Timestamp(full.dt[hit].iloc[0]) if hit.any() else pd.NaT
            row = full[hit].iloc[0] if hit.any() else None
            ep_rows.append({"source": name, "level": level, "first": first,
                            "lead_to_UNCONFIRMED_reference_min":
                                (pd.Timestamp(EVENTS[name])-first).total_seconds()/60 if hit.any() else np.nan,
                            "active_minutes": int(hit.sum()),
                            "events": len(event_intervals(hit, cfg.event_merge_minutes)),
                            "downgraded_minutes": int(full.downgraded.sum()),
                            "local_group": row["local_group"] if row is not None else None,
                            "nn_group": row["nn_group"] if row is not None else None})
    pd.DataFrame(ep_rows).to_csv(res/"episode_metrics.csv", index=False)
    if sha(res/"policy_nn_primary.json") != digest:
        raise RuntimeError("Policy changed after freeze")
    print("[done] nn_primary ->", res, flush=True)


if __name__ == "__main__":
    main()
