"""USER ENTRYPOINT (PyTorch НЕ нужен): вариант решения «CUSUM поверх мета-судьи».

Работает на уже посчитанных оценках v6 — веса не переобучаются, модели не запускаются:
- outputs_v6/oof_features.npz        — OOF-оценки на синтетике и норме (кросс-валидация);
- outputs_v6/calibration_minutes.csv.gz, test_minutes.csv.gz — март, финальные модели;
- outputs_v6/episode_КС-1.csv, episode_КС-2.csv — эпизоды КС, финальные модели.

Порядок как в v6/nn_primary:
 1) честная кросс-валидация на синтетике (пороги — только по норме других фолдов);
 2) калибровка на пуле нормы (март-калибровка + OOF-норма) и ЗАМОРОЗКА политики с SHA-256;
 3) только после заморозки — тест марта, перенос на невиданный месяц, эпизоды КС.

python src/calibrate_cusum.py --output outputs_v6 [--k 1.0]
"""
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import numpy as np
import pandas as pd
from src.config import GROUPS, EVENTS, load_config, write_json, sha
from src.thresholds import calibrate_level, event_intervals, event_count, poisson_upper
from src.metrics import event_metrics, evaluate_case
from src.cusum import CUSUM_K_DEFAULT, calibrate, apply, cusum, decide

STRENGTH = (("слабые (< 1,5×)", 0., np.log2(1.5)), ("средние (1,5–2×)", np.log2(1.5), 1.),
            ("сильные (≥ 2×)", 1., 9.))


def as_score(flag, ready):
    s = np.where(flag, 1., 0.)
    s[~ready] = np.nan
    return s


def strength_of(y):
    m = float(np.max(y))
    for name, lo, hi in STRENGTH:
        if lo <= m < hi or (hi == 1. and m == 1. and name.startswith("сильн")):
            return name
    return STRENGTH[-1][0]


def blocks_from_minutes(path, split):
    d = pd.read_csv(path)
    out = []
    for bid, g in d.groupby("block", sort=True):
        out.append({"block": bid, "split": split, "judge": g.judge_score.to_numpy(float),
                    "local": g.local_score.to_numpy(float),
                    "month": int(pd.Timestamp(g.dt.iloc[0]).month)})
    return out


# ------------------------------------------------------------------ 1. кросс-валидация
def cross_fold(oof, cfg, k):
    rows, per_case = [], []
    for f in sorted(set(oof["fold"].tolist())):
        tr = np.flatnonzero((oof["kind"] == 0) & (oof["fold"] != f))
        pool = [{"judge": oof["judge_oof"][i], "local": oof["local_held"][i]} for i in tr]
        thr, _ = calibrate(pool, cfg, k)
        thr_base, _ = calibrate_level([oof["judge_oof"][i] for i in tr],
                                      cfg.budgets_events_per_100h["alarm"], cfg)
        te = np.flatnonzero(oof["fold"] == f)
        scores = {"cusum_alarm": [], "cusum_warning": [], "judge_threshold_alarm": []}
        for i in te:
            c, d = apply(oof["judge_oof"][i], oof["local_held"][i], thr)
            scores["cusum_alarm"].append(as_score(d["alarm"], d["alarm_ready"]))
            scores["cusum_warning"].append(as_score(d["warning"], d["warning_ready"]))
            scores["judge_threshold_alarm"].append(oof["judge_oof"][i])
        ys, kinds = [oof["y"][i] for i in te], oof["kind"][te]
        for name, s in scores.items():
            t = thr_base if name == "judge_threshold_alarm" else .5
            m = event_metrics(s, ys, kinds, t, cfg.event_merge_minutes, name)
            rows.append(m.assign(fold=int(f), **{kk: v for kk, v in thr.items()}, thr_judge_alarm_base=thr_base))
            for i, sc in zip(te, s):
                if oof["kind"][i] == 0:
                    continue
                r = evaluate_case(sc, oof["y"][i], t, cfg.event_merge_minutes)
                per_case.append({"variant": name, "fold": int(f), "kind": int(oof["kind"][i]),
                                 "strength": strength_of(oof["y"][i]), "detected": r["detected"],
                                 "delay": r["delay"]})
    allm = pd.concat(rows, ignore_index=True)
    out = []
    for (name, kind), g in allm.groupby(["score", "kind"]):
        row = {"variant": name, "kind": int(kind), "kind_name": g.kind_name.iloc[0],
               "cases": int(g.cases.sum()), "false_events": int(g.false_events.sum()),
               "normal_ready_hours": float(g.normal_ready_hours.sum())}
        row["false_per_100h"] = row["false_events"]/row["normal_ready_hours"]*100
        row["false_poisson95_upper"] = poisson_upper(row["false_events"], row["normal_ready_hours"])
        if kind != 0:
            row["event_recall"] = float((g.event_recall*g.cases).sum()/g.cases.sum())
            row["delay_median_min"] = float(np.nanmedian(g.delay_median_min))
        out.append(row)
    pc = pd.DataFrame(per_case)
    strength = (pc.groupby(["variant", "strength"])
                .agg(cases=("detected", "size"), event_recall=("detected", "mean"),
                     delay_median_min=("delay", "median")).reset_index())
    return pd.DataFrame(out), allm, strength


# ------------------------------------------------------------------ 3. проверки после заморозки
def normal_summary(items, thr, cfg, split):
    rows = []
    for level in ("warning", "alarm"):
        count, minutes = 0, 0
        for it in items:
            _, d = apply(it["judge"], it["local"], thr)
            count += len(event_intervals(d[level], cfg.event_merge_minutes))
            minutes += int(d[level+"_ready"].sum())
        hours = minutes/60
        rows.append({"split": split, "level": level, "monitoring_hours": hours, "events": count,
                     "events_per_100h": count/hours*100 if hours else np.nan,
                     "poisson95_upper_per_100h": poisson_upper(count, hours)})
    return rows


def leave_one_month_out(pool, cfg, k):
    rows = []
    for m in sorted({p["month"] for p in pool}):
        fit = [p for p in pool if p["month"] != m]
        held = [p for p in pool if p["month"] == m]
        thr, _ = calibrate(fit, cfg, k)
        thr_base, _ = calibrate_level([p["judge"] for p in fit], cfg.budgets_events_per_100h["alarm"], cfg)
        hours = sum(np.isfinite(p["judge"]).sum() for p in held)/60
        ev_c = sum(len(event_intervals(apply(p["judge"], p["local"], thr)[1]["alarm"],
                                       cfg.event_merge_minutes)) for p in held)
        ev_b = sum(event_count(np.isfinite(p["judge"]) & (p["judge"] > thr_base), cfg.event_merge_minutes)
                   for p in held)
        rows.append({"held_month": m, "held_blocks": len(held), "held_hours": hours,
                     "target_per_100h": cfg.budgets_events_per_100h["alarm"],
                     "cusum_h_alarm": thr["h_alarm"], "cusum_events": ev_c,
                     "cusum_rate_per_100h": ev_c/hours*100 if hours else np.nan,
                     "judge_thr_alarm": thr_base, "judge_events": ev_b,
                     "judge_rate_per_100h": ev_b/hours*100 if hours else np.nan})
    return pd.DataFrame(rows)


def episode(path, thr, cfg, frozen):
    e = pd.read_csv(path)
    e["dt"] = pd.to_datetime(e.dt)
    j, l = e.judge_score.to_numpy(float), e.local_score.to_numpy(float)
    c, d = apply(j, l, thr)
    out = pd.DataFrame({"dt": e.dt, "judge_score": j, "local_score": l, "cusum": c,
                        "cusum_to_alarm": c/thr["h_alarm"], "warning": d["warning"], "alarm": d["alarm"],
                        "judge_threshold_alarm": np.isfinite(j) & (j > frozen["thr_judge_alarm"])})
    if "local_group" in e:
        out["local_group"] = e.local_group
    if "nn_group" in e:
        out["nn_group"] = e.nn_group
    return out


def main():
    ap = argparse.ArgumentParser(description="CUSUM over the v6 meta-judge (no PyTorch)")
    ap.add_argument("--output", default="outputs_v6")
    ap.add_argument("--k", type=float, default=CUSUM_K_DEFAULT, help="допуск CUSUM в устойчивых сигмах нормы")
    args = ap.parse_args()
    out = Path(args.output)
    res = out/"cusum"
    res.mkdir(exist_ok=True)
    cfg = load_config(out/"training_config.json")
    with np.load(out/"oof_features.npz", allow_pickle=False) as z:
        oof = {k: z[k] for k in z.files}
    k = float(args.k)

    print("[1/4] кросс-валидация на синтетике (пороги по норме других фолдов)", flush=True)
    cross, by_fold, strength = cross_fold(oof, cfg, k)
    cross.to_csv(res/"event_metrics_crossfold.csv", index=False)
    by_fold.to_csv(res/"event_metrics_crossfold_by_fold.csv", index=False)
    strength.to_csv(res/"recall_by_strength.csv", index=False)

    print("[2/4] калибровка на пуле нормы и заморозка политики", flush=True)
    starts = pd.read_csv(out/"block_manifest.csv").set_index("block").start
    pool = blocks_from_minutes(out/"calibration_minutes.csv.gz", "calibration")
    for i in np.flatnonzero(oof["kind"] == 0):
        pool.append({"block": str(oof["block"][i]), "split": "train_oof",
                     "judge": oof["judge_oof"][i], "local": oof["local_held"][i],
                     "month": int(pd.Timestamp(starts[str(oof["block"][i])]).month)})
    thr, report = calibrate(pool, cfg, k)
    frozen = __import__("json").loads((out/"frozen_policy_v6.json").read_text(encoding="utf-8"))
    frozen_thr = frozen.get("thresholds", frozen)
    policy = {"variant": "cusum_over_judge", "thresholds": thr,
              "alarm_rule": "S > h_alarm, S_t = max(0, S_{t-1} + (judge_t - m0)/s0 - k), S=0 при отсутствии оценки",
              "warning_rule": "judge > thr_judge_warn OR local > thr_local_warn (как v6) OR alarm",
              "calibration_method": cfg.calibration_method,
              "budgets_events_per_100h": cfg.budgets_events_per_100h,
              "calibration_pool_blocks": len(pool),
              "base_policy_sha256": sha(out/"frozen_policy_v6.json"),
              "threshold_selection_uses_test_or_KS": False}
    write_json(res/"policy_cusum.json", policy)
    digest = sha(res/"policy_cusum.json")
    (res/"policy_cusum.sha256").write_text(digest+"\n", encoding="ascii")
    write_json(res/"threshold_report.json", report)
    print("    политика заморожена, SHA-256", digest[:16], flush=True)

    print("[3/4] норма: тест марта и перенос на невиданный месяц", flush=True)
    test = blocks_from_minutes(out/"test_minutes.csv.gz", "test")
    calib = [p for p in pool if p["split"] == "calibration"]
    normal = pd.DataFrame(normal_summary(calib, thr, cfg, "calibration (в пуле)") +
                          normal_summary(test, thr, cfg, "test"))
    normal.to_csv(res/"normal_metrics.csv", index=False)
    lomo = leave_one_month_out(pool, cfg, k)
    lomo.to_csv(res/"leave_one_month_out.csv", index=False)

    print("[4/4] эпизоды КС", flush=True)
    rows = []
    for name, ref in EVENTS.items():
        path = out/f"episode_{name}.csv"
        if not path.exists():
            continue
        ep = episode(path, thr, cfg, frozen_thr)
        ep.to_csv(res/f"episode_{name}.csv", index=False)
        ref_ts = pd.Timestamp(ref)
        for level, col in (("warning", "warning"), ("alarm", "alarm"), ("alarm_v6_threshold", "judge_threshold_alarm")):
            hit = ep.loc[ep[col].astype(bool)]
            first = hit.dt.iloc[0] if len(hit) else None
            rows.append({"source": name, "level": level, "first": first,
                         "lead_to_UNCONFIRMED_reference_min":
                             (ref_ts-first).total_seconds()/60 if first is not None else None,
                         "active_minutes": int(ep[col].astype(bool).sum()),
                         "max_cusum_to_alarm": float(np.nanmax(ep.cusum_to_alarm)),
                         "local_group": hit.local_group.iloc[0] if len(hit) and "local_group" in hit else None,
                         "status": "NO_CONFIRMED_ONSET_LABEL_PREVIOUSLY_INSPECTED"})
    episodes = pd.DataFrame(rows)
    episodes.to_csv(res/"episode_metrics.csv", index=False)

    write_report(res, policy, digest, cross, strength, normal, lomo, episodes)
    print("DONE:", res, flush=True)


def write_report(res, policy, digest, cross, strength, normal, lomo, episodes):
    def md(df):
        df = df.copy()
        for c in df.columns:
            if df[c].dtype.kind == "f":
                df[c] = df[c].round(3)
        cols = list(df.columns)
        lines = ["| "+" | ".join(map(str, cols))+" |", "|"+"---|"*len(cols)]
        lines += ["| "+" | ".join("" if pd.isna(v) else str(v) for v in r)+" |" for r in df.itertuples(index=False)]
        return "\n".join(lines)
    t = policy["thresholds"]
    total = cross[cross.kind == -1] if (cross.kind == -1).any() else None
    summ = (cross[cross.kind != 0].groupby("variant")
            .apply(lambda g: pd.Series({"event_recall": (g.event_recall*g.cases).sum()/g.cases.sum(),
                                        "delay_median_min": g.delay_median_min.median()}))
            .join(cross[cross.kind == 0].set_index("variant")[["false_per_100h", "false_poisson95_upper"]])
            .reset_index())
    text = f"""# Hybrid v6 — вариант «CUSUM поверх мета-судьи»

Веса v6 не переобучались: используются сохранённые оценки судьи и детектора.

## Политика

- S_t = max(0, S_(t-1) + (judge_t − m0)/s0 − k); m0 = {t['cusum_m0']:.4f}, s0 = {t['cusum_s0']:.4f}, k = {t['cusum_k']}
- тревога: S > h_alarm = {t['h_alarm']:.1f}
- предупреждение (правило v6): судья > {t['thr_judge_warn']:.4f} ИЛИ детектор > {t['thr_local_warn']:.4f} ИЛИ тревога
- метод порогов: {policy['calibration_method']}, пул: {policy['calibration_pool_blocks']} блоков нормы
- SHA-256 политики: `{digest}`

## Синтетика, честные пороги по другим фолдам

{md(summ)}

Найдено по силе дефекта:

{md(strength)}

## Ложные события на отложенной норме марта

{md(normal)}

## Перенос порога тревоги на невиданный месяц (leave-one-month-out)

{md(lomo)}

## Эпизоды КС

{md(episodes)}

## Ограничения

Дефекты для метрик синтетические, норма не подтверждена разметкой. КС уже изучались — это
подтверждение, а не независимое испытание. В КС-2 оценка судьи весь день выше медианы нормы 2024,
поэтому S растёт с первой минуты: тревога отражает сдвиг уровня всей записи (дефект или другой
агрегат/год — не различить), см. «CUSUM на КС.png». Оценки судьи в блоках по 600 минут начинаются заново,
поэтому S здесь не копится дольше блока; в потоковом сервисе S копится по непрерывному ряду —
перед включением проверить ложные события на длинной непрерывной норме.
"""
    (res/"Отчет_CUSUM.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
