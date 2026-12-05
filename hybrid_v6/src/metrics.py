"""v6 event-based evaluation on synthetic OOF cases (known injected onset).

Definitions (one 600-minute case = one block):
- onset  = first minute with synthetic target y > 0 (kind 1..3 only);
- detected = an alarm minute at or after onset inside the block;
- delay  = first alarm at/after onset - onset (minutes). If the anomaly started
  before the detector was ready, delay includes that warm-up: it is honest latency;
- false event = merged alarm event that STARTS before onset (or any event in kind 0);
- false rate = false events / ready hours before onset (all ready hours for kind 0).
These are synthetic-fault metrics, not real fault detection performance.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
try:
    from .thresholds import event_intervals, poisson_upper
except ImportError:
    from thresholds import event_intervals, poisson_upper

KIND_NAMES = {0: "норма", 1: "локальный рост + импульсы", 2: "медленный дрейф",
              3: "общий рост + нагрев"}


def evaluate_case(score, y, threshold, merge):
    score, y = np.asarray(score, float), np.asarray(y, float)
    ready = np.isfinite(score)
    flag = ready & (score > threshold)
    active = np.flatnonzero(y > 0)
    onset = int(active[0]) if len(active) else None
    events = event_intervals(flag, merge)
    if onset is None:
        return {"onset": None, "detected": None, "delay": np.nan,
                "false_events": len(events), "normal_ready_minutes": int(ready.sum())}
    false = sum(1 for a, _ in events if a < onset)
    hits = np.flatnonzero(flag[onset:])
    return {"onset": onset, "detected": bool(len(hits)),
            "delay": float(hits[0]) if len(hits) else np.nan,
            "false_events": false, "normal_ready_minutes": int(ready[:onset].sum())}


def event_metrics(scores, ys, kinds, threshold, merge, name="score"):
    """Per-kind summary for one score type at one threshold."""
    rows, per_case = [], [evaluate_case(s, y, threshold, merge) for s, y in zip(scores, ys)]
    kinds = np.asarray(kinds)
    for kind in sorted(set(kinds.tolist())):
        cases = [c for c, k in zip(per_case, kinds) if k == kind]
        false = sum(c["false_events"] for c in cases)
        hours = sum(c["normal_ready_minutes"] for c in cases)/60
        row = {"score": name, "threshold": threshold, "kind": int(kind),
               "kind_name": KIND_NAMES.get(int(kind), str(kind)), "cases": len(cases),
               "false_events": false, "normal_ready_hours": hours,
               "false_per_100h": false/hours*100 if hours else np.nan,
               "false_poisson95_upper": poisson_upper(false, hours)}
        if kind != 0:
            det = [c for c in cases if c["onset"] is not None]
            delays = np.array([c["delay"] for c in det if c["detected"]])
            row.update({"event_recall": np.mean([c["detected"] for c in det]) if det else np.nan,
                        "delay_median_min": float(np.median(delays)) if len(delays) else np.nan,
                        "delay_p90_min": float(np.quantile(delays, .9)) if len(delays) else np.nan})
        rows.append(row)
    summary = pd.DataFrame(rows)
    abn = summary[summary.kind != 0]
    tp = float((abn.event_recall*abn.cases).sum())
    fp = float(summary.false_events.sum())
    total = float(abn.cases.sum())
    precision = tp/(tp+fp) if tp+fp else np.nan
    recall = tp/total if total else np.nan
    overall = {"score": name, "threshold": threshold, "kind": -1, "kind_name": "все дефекты",
               "cases": int(total), "event_recall": recall, "event_precision": precision,
               "event_f1": 2*precision*recall/(precision+recall) if precision and recall else np.nan,
               "false_events": int(fp), "normal_ready_hours": float(summary.normal_ready_hours.sum()),
               "false_per_100h": fp/summary.normal_ready_hours.sum()*100,
               "delay_median_min": float(np.nanmedian(
                   [c["delay"] for c, k in zip(per_case, kinds) if k != 0 and c["detected"]] or [np.nan]))}
    return pd.concat([summary, pd.DataFrame([overall])], ignore_index=True)


def minute_metrics(scores, ys, kinds, name="score", positive_level=.25):
    """Threshold-free per-minute AUC/AP: active synthetic minutes vs kind-0 minutes."""
    kinds = np.asarray(kinds)
    neg = np.concatenate([np.asarray(s, float) for s, k in zip(scores, kinds) if k == 0])
    neg = neg[np.isfinite(neg)]
    rows = []
    for kind in sorted(set(kinds.tolist())-{0}):
        pos = np.concatenate([np.asarray(s, float)[np.asarray(y) >= positive_level]
                              for s, y, k in zip(scores, ys, kinds) if k == kind])
        pos = pos[np.isfinite(pos)]
        if not len(pos) or not len(neg):
            continue
        label = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
        value = np.r_[neg, pos]
        rows.append({"score": name, "kind": int(kind), "kind_name": KIND_NAMES[int(kind)],
                     "minute_auc": roc_auc_score(label, value),
                     "minute_ap": average_precision_score(label, value),
                     "pos_minutes": len(pos), "neg_minutes": len(neg)})
    return pd.DataFrame(rows)


def recall_at_false_rates(scores, ys, kinds, merge, rates=(.5, 1., 2., 5.), name="score"):
    """Event recall when the threshold is set (on the SAME normal cases) to each false rate.

    Threshold-comparison curve for model selection; optimistic for absolute numbers.
    Use cross-fold thresholds (evaluate_cross_fold) for honest absolute numbers.
    """
    try:
        from .thresholds import empirical_threshold
    except ImportError:
        from thresholds import empirical_threshold
    kinds = np.asarray(kinds)
    normal = [s for s, k in zip(scores, kinds) if k == 0]
    rows = []
    for r in rates:
        t = empirical_threshold(normal, r, merge)["threshold"]
        m = event_metrics(scores, ys, kinds, t, merge, name)
        o = m[m.kind == -1].iloc[0]
        rows.append({"score": name, "target_false_per_100h": r, "threshold": t,
                     "event_recall": o.event_recall, "delay_median_min": o.delay_median_min})
    return pd.DataFrame(rows)


def evaluate_cross_fold(scores, ys, kinds, folds, cfg, name="score", method="conformal"):
    """Honest absolute numbers: threshold from OTHER folds' normal cases only."""
    try:
        from .thresholds import calibrate_level
    except ImportError:
        from thresholds import calibrate_level
    folds, kinds = np.asarray(folds), np.asarray(kinds)
    target = cfg.budgets_events_per_100h["alarm"]
    parts = []
    for f in sorted(set(folds.tolist())):
        normal = [s for s, k, g in zip(scores, kinds, folds) if k == 0 and g != f]
        t, _ = calibrate_level(normal, target, cfg, method)
        idx = np.flatnonzero(folds == f)
        m = event_metrics([scores[i] for i in idx], [ys[i] for i in idx], kinds[idx],
                          t, cfg.event_merge_minutes, name)
        parts.append(m.assign(fold=int(f)))
    allm = pd.concat(parts, ignore_index=True)
    # Pool folds: recompute rates from counts.
    rows = []
    for kind, g in allm.groupby("kind"):
        row = {"score": name, "method": method, "kind": int(kind),
               "kind_name": g.kind_name.iloc[0], "cases": int(g.cases.sum()),
               "false_events": int(g.false_events.sum()),
               "normal_ready_hours": float(g.normal_ready_hours.sum()),
               "thresholds_by_fold": ";".join(f"{t:.4g}" for t in g.threshold)}
        row["false_per_100h"] = row["false_events"]/row["normal_ready_hours"]*100 \
            if row["normal_ready_hours"] else np.nan
        row["false_poisson95_upper"] = poisson_upper(row["false_events"], row["normal_ready_hours"])
        if kind != 0:
            row["event_recall"] = float((g.event_recall*g.cases).sum()/g.cases.sum())
            row["delay_median_min"] = float(np.nanmedian(g.delay_median_min))
        rows.append(row)
    return pd.DataFrame(rows)
