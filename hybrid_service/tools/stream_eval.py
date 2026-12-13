"""Сравнение вариантов тревоги на ПОТОКОВЫХ оценках v6 (движок сервиса, непрерывный ряд).

Все варианты калибруются одинаково: тем же методом v6 (max EVT/conformal) под 1 тревогу/100 ч,
на потоковой норме. S считается по непрерывному ряду; для статистики порога ряд режется на
куски по 24 ч уже ПОСЛЕ расчёта (накопление через границы кусков не сбрасывается).
"""
import sys
from pathlib import Path
SVC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SVC.parent/"hybrid_v6"))
import numpy as np
import pandas as pd
from src.config import load_config
from src.thresholds import calibrate_level, event_intervals, poisson_upper

cfg = load_config(str(SVC.parent/"hybrid_v6"/"outputs_v6"/"training_config.json"))
MERGE, BUDGET, K = 30, 1.0, 1.0
THR_V6 = 1.538295030593872
ST = str(SVC/"stream_experiment")+"/"
OUTD = ST


def segments(df):
    """Непрерывные участки (шаг 1 мин). NaN-оценки внутри участка обнуляют накопление сами."""
    gap = df.dt.diff() != pd.Timedelta(minutes=1)
    return [g for _, g in df.groupby(gap.cumsum())]


def cusum(x, m, s0, k=K, lam=1.0):
    """m: число или массив (опора по минутам). lam<1 — забывание."""
    x = np.asarray(x, float)
    m = np.broadcast_to(np.asarray(m, float), x.shape)
    out = np.full(len(x), np.nan)
    acc = 0.
    for i in range(len(x)):
        if not (np.isfinite(x[i]) and np.isfinite(m[i])):
            acc = 0.
            continue
        acc = max(0., lam*acc+(x[i]-m[i])/s0-k)
        out[i] = acc
    return out


def lagged_median(x, lag_from, lag_to, min_valid=60):
    """Опора = медиана оценки за [t-lag_from, t-lag_to) минут внутри участка (только прошлое)."""
    s = pd.Series(np.asarray(x, float))
    width = lag_from-lag_to
    med = s.rolling(width, min_periods=min_valid).median().shift(lag_to)
    return med.to_numpy()


def chunks(series_list, size=1440):
    out = []
    for v in series_list:
        out += [v[i:i+size] for i in range(0, len(v), size) if np.isfinite(v[i:i+size]).any()]
    return out


def variant_scores(seg_judge, name, m0, s0):
    j = seg_judge
    if name == "v6_threshold":
        return j
    if name == "cusum_global":
        return cusum(j, m0, s0)
    if name.startswith("cusum_forget"):
        return cusum(j, m0, s0, lam=float(name.split("_")[-1]))
    if name.startswith("cusum_lag"):
        a, b = (int(v) for v in name.split("_")[-1].split("-"))
        return cusum(j, lagged_median(j, a*60, b*60), s0)
    raise ValueError(name)


VARIANTS = ["v6_threshold", "cusum_global", "cusum_forget_0.995", "cusum_forget_0.99",
            "cusum_lag_6-3", "cusum_lag_12-6"]


def calibrate_all(segs, m0, s0):
    thr = {}
    for v in VARIANTS:
        sc = [variant_scores(g.judge_score.to_numpy(float), v, m0, s0) for g in segs]
        thr[v], _ = calibrate_level(chunks(sc), BUDGET, cfg)
    return thr


def count(segs, v, t, m0, s0):
    ev, mins, durs = 0, 0, []
    for g in segs:
        sc = variant_scores(g.judge_score.to_numpy(float), v, m0, s0)
        fl = np.isfinite(sc) & (sc > t)
        iv = event_intervals(fl, MERGE)
        ev += len(iv)
        durs += [z-a+1 for a, z in iv]
        mins += int(np.isfinite(sc).sum())
    h = mins/60
    return ev, h, durs


def robust(segs):
    x = np.concatenate([g.judge_score.to_numpy(float) for g in segs])
    x = x[np.isfinite(x)]
    m0 = float(np.median(x))
    return m0, float(1.4826*np.median(np.abs(x-m0)))


def main():
    import glob
    norm = pd.concat([pd.read_csv(f, parse_dates=["dt"]) for f in sorted(glob.glob(ST+"pieces/norm_*.csv.gz"))])
    norm = norm.sort_values("dt").reset_index(drop=True)
    norm["month"] = norm.dt.dt.month
    test_mask = (norm.dt >= "2024-03-18") & (norm.dt < "2024-04-01")
    pool = segments(norm[~test_mask])
    test = segments(norm[test_mask])
    m0, s0 = robust(pool)
    print(f"потоковая норма: m0={m0:.3f} s0={s0:.3f}; пул {sum(np.isfinite(g.judge_score).sum() for g in pool)/60:.0f} ч, "
          f"тест марта {sum(np.isfinite(g.judge_score).sum() for g in test)/60:.0f} ч")
    thr = calibrate_all(pool, m0, s0)
    rows = []
    for v in VARIANTS:
        e, h, d = count(test, v, thr[v], m0, s0)
        ep, hp, dp = count(pool, v, thr[v], m0, s0)
        rows.append({"variant": v, "thr": thr[v], "pool_events": ep, "pool_hours": hp,
                     "pool_per100h": ep/hp*100, "test_events": e, "test_hours": h,
                     "test_per100h": e/h*100 if h else np.nan, "test_poisson95": poisson_upper(e, h),
                     "median_alarm_min_pool": float(np.median(dp)) if dp else np.nan})
    e, h, d = count(test, "v6_threshold", THR_V6, m0, s0)
    ep, hp, dp = count(pool, "v6_threshold", THR_V6, m0, s0)
    rows.append({"variant": "v6_threshold_frozen", "thr": THR_V6, "pool_events": ep, "pool_hours": hp,
                 "pool_per100h": ep/hp*100, "test_events": e, "test_hours": h, "test_per100h": e/h*100,
                 "test_poisson95": poisson_upper(e, h), "median_alarm_min_pool": float(np.median(dp)) if dp else np.nan})
    normal = pd.DataFrame(rows)

    # перенос на невиданный месяц: калибровка на остальных месяцах (без теста марта), счёт на месяце
    lomo = []
    allsegs = segments(norm[~test_mask])
    for mth in sorted(norm.month.unique()):
        fit = [g for g in allsegs if g.month.iloc[0] != mth]
        held = [g for g in allsegs if g.month.iloc[0] == mth]
        if not held:
            continue
        mm, ss = robust(fit)
        tt = calibrate_all(fit, mm, ss)
        row = {"held_month": int(mth)}
        for v in VARIANTS:
            e, h, _ = count(held, v, tt[v], mm, ss)
            row[v] = round(e/h*100, 2) if h else np.nan
            row["hours"] = round(h, 1)
        lomo.append(row)
    lomo = pd.DataFrame(lomo)

    # синтетика (дефекты в мартовском тесте, модель их не видела)
    synfiles = sorted(glob.glob(ST+"pieces/syn_*.csv.gz"))
    print("синтетических случаев:", len(synfiles))
    syn = pd.concat([pd.read_csv(f, parse_dates=["dt"]) for f in synfiles]) if synfiles else None
    per = []
    for (case, kind), g in (syn.groupby(["case", "kind"]) if syn is not None else []):
        g = g.sort_values("dt")
        y = g.y.to_numpy(float)
        on = int(np.flatnonzero(y > 0)[0])
        mx = y.max()
        strength = "слабые (< 1,5×)" if mx < np.log2(1.5) else ("средние (1,5–2×)" if mx < 1 else "сильные (≥ 2×)")
        for v in VARIANTS+["v6_threshold_frozen"]:
            vv = "v6_threshold" if v == "v6_threshold_frozen" else v
            t = THR_V6 if v == "v6_threshold_frozen" else thr[v]
            sc = variant_scores(g.judge_score.to_numpy(float), vv, m0, s0)
            fl = np.isfinite(sc) & (sc > t)
            iv = event_intervals(fl, MERGE)
            false = sum(1 for a, _ in iv if a < on)
            hits = np.flatnonzero(fl[on:])
            per.append({"variant": v, "case": case, "kind": kind, "strength": strength,
                        "detected": bool(len(hits)), "delay": float(hits[0]) if len(hits) else np.nan,
                        "false_before_onset": false, "ready_before_onset": bool(np.isfinite(sc[:on]).any())})
    per = pd.DataFrame(per)
    if per.empty:
        per = pd.DataFrame(columns=["variant","case","kind","strength","detected","delay","false_before_onset"])
    synth = per.groupby("variant").agg(found=("detected", "mean"), delay_median=("delay", "median"),
                                       false_before=("false_before_onset", "sum")).reset_index()
    by_kind = per.pivot_table(index="variant", columns="kind", values="detected", aggfunc="mean")
    by_str = per.pivot_table(index="variant", columns="strength", values="detected", aggfunc="mean")
    cnt_str = per[per.variant == VARIANTS[0]].strength.value_counts()

    # КС
    ks = pd.read_csv(ST+"pieces/ks_000.csv.gz", parse_dates=["dt"])
    ksr = []
    for src, g in ks.groupby("source"):
        g = g.sort_values("dt")
        for v in VARIANTS+["v6_threshold_frozen"]:
            vv = "v6_threshold" if v == "v6_threshold_frozen" else v
            t = THR_V6 if v == "v6_threshold_frozen" else thr[v]
            sc = variant_scores(g.judge_score.to_numpy(float), vv, m0, s0)
            fl = np.isfinite(sc) & (sc > t)
            ready = np.isfinite(sc)
            ksr.append({"source": src, "variant": v,
                        "first_alarm": g.dt[fl].iloc[0].strftime("%H:%M") if fl.any() else "нет",
                        "ready_from": g.dt[ready].iloc[0].strftime("%H:%M") if ready.any() else "не готов",
                        "max_score_to_thr": float(np.nanmax(sc)/t) if ready.any() and t > 0 else np.nan})
    ksr = pd.DataFrame(ksr)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n=== Норма: ложные тревоги (пороги подобраны на потоковой норме без теста марта) ===")
    print(normal.round(3).to_string(index=False))
    print("\n=== Перенос на невиданный месяц, ложных тревог / 100 ч ===")
    print(lomo.to_string(index=False))
    print("\n=== Синтетика в мартовском тесте (потоковый режим) ===")
    print(synth.round(3).to_string(index=False))
    print(by_kind.round(3).to_string())
    print(by_str.round(3).to_string())
    print(cnt_str.to_string())
    print("\n=== КС ===")
    print(ksr.round(2).to_string(index=False))
    for name, df in (("normal", normal), ("lomo", lomo), ("synth", synth), ("synth_cases", per), ("ks", ksr)):
        df.to_csv(OUTD+f"result_{name}.csv", index=False)


if __name__ == "__main__":
    main()
