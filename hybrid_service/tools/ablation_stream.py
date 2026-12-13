"""Абляция в ПОТОКОВОМ режиме (движок сервиса, окно 360 мин, непрерывные данные).

Все варианты: одна и та же потоковая норма для порогов (2024 без теста марта), метод v6
max(EVT, conformal), бюджет 1 тревога / 100 ч. Проверка: тест марта, перенос на невиданный месяц,
90 синтетических дефектов в тесте марта, КС-1/КС-2.
Подписи таблиц совпадают с презентацией (слайд 8, приложение А).
"""
import sys, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from stream_eval import (segments, cusum, chunks, robust, cfg, MERGE, BUDGET, ST)
from src.thresholds import calibrate_level, event_intervals, poisson_upper
from report_fmt import num, table

HOLD = 10
# Названия вариантов — как на слайде 8 «Абляция по типам дефектов, %»; одинаковые во всех таблицах
NAMES = {
    "local": "Детектор",
    "nn": "Детектор + нейросеть",
    "judge": "Детектор + нейросеть + судья",
    "nn_primary": "Сеть решает + судья + фильтр",
    "cusum": "CUSUM1",
    "cusum_f": "CUSUM2",
}
METHOD = NAMES
MONTHS = {4: "Апрель", 5: "Май"}


def held(x, n=HOLD):
    return pd.Series(np.asarray(x, float)).rolling(n, min_periods=n).min().to_numpy()


class Ref:
    """Параметры, которые подбираются на норме и общие для всех порогов варианта."""
    def __init__(self, segs):
        self.m0, self.s0 = robust(segs)
        judge = [g.judge_score.to_numpy(float) for g in segs]
        self.t_jc, _ = calibrate_level(chunks(judge), 2.0, cfg)  # судья-подтверждение (бюджет предупреждений)


def score(g, v, ref):
    j, l, n = (g[c].to_numpy(float) for c in ("judge_score", "local_score", "nn_score"))
    if v == "local":
        return l
    if v == "nn":
        return held(n)
    if v == "judge":
        return j
    if v == "nn_primary":
        nh = held(n)
        return np.where(np.isfinite(j) & (j > ref.t_jc), nh, np.where(np.isfinite(nh), -1e9, np.nan))
    if v == "cusum":
        return cusum(j, ref.m0, ref.s0)
    if v == "cusum_f":
        return cusum(j, ref.m0, ref.s0, lam=0.99)
    raise ValueError(v)


def calibrate(segs, ref, variants=NAMES):
    return {v: calibrate_level(chunks([score(g, v, ref) for g in segs]), BUDGET, cfg)[0] for v in variants}


def count(segs, v, t, ref):
    ev, mins, durs = 0, 0, []
    for g in segs:
        s = score(g, v, ref)
        iv = event_intervals(np.isfinite(s) & (s > t), MERGE)
        ev += len(iv); durs += [z-a+1 for a, z in iv]; mins += int(np.isfinite(s).sum())
    return ev, mins/60, durs


def load_norm(d):
    n = pd.concat([pd.read_csv(f, parse_dates=["dt"]) for f in sorted(glob.glob(d+"pieces/norm_*.csv.gz"))])
    n = n.sort_values("dt").reset_index(drop=True)
    n["month"] = n.dt.dt.month
    tm = (n.dt >= "2024-03-18") & (n.dt < "2024-04-01")
    return segments(n[~tm]), segments(n[tm])


def strength_of(mx):
    return "слабые" if mx < np.log2(1.5) else ("средние" if mx < 1 else "сильные")


def evaluate(v, thr, ref, pool, test, lomo_pool, lomo_eval, syn, ks):
    """Метрики одного варианта. lomo_pool — где подбирается порог без месяца, lomo_eval — где считаются ложные."""
    e, h, d = count(pool, v, thr, ref)
    et, _, _ = count(test, v, thr, ref)
    lomo = {}
    for mth in MONTHS:
        fit = [g for g in lomo_pool if g.month.iloc[0] != mth]
        r2 = Ref(fit); t2 = calibrate(fit, r2, [v])[v]
        e2, h2, _ = count([g for g in lomo_eval if g.month.iloc[0] == mth], v, t2, r2)
        lomo[mth] = e2/h2*100
    det, dly, kd, sd = [], [], {1: [], 2: [], 3: []}, {}
    for (case, kind), g in syn.groupby(["case", "kind"]):
        g = g.sort_values("dt")
        y = g.y.to_numpy(float); on = int(np.flatnonzero(y > 0)[0])
        s = score(g, v, ref); hit = np.flatnonzero((np.isfinite(s) & (s > thr))[on:])
        det.append(len(hit) > 0); kd[kind].append(len(hit) > 0)
        sd.setdefault(strength_of(y.max()), []).append(len(hit) > 0)
        if len(hit):
            dly.append(hit[0])
    ksres = {}
    for src, g in ks.groupby("source"):
        g = g.sort_values("dt"); s = score(g, v, ref); fl = np.isfinite(s) & (s > thr)
        ksres[src] = g.dt[fl].iloc[0].strftime("%H:%M") if fl.any() else "нет"
    return {"found": np.mean(det)*100, "delay": float(np.median(dly)), "false": e/h*100,
            "apr": lomo[4], "may": lomo[5], "dur": float(np.median(d)) if d else np.nan, "test": et,
            "ks1": ksres["КС-1"], "ks2": ksres["КС-2"], "n_syn": len(det),
            "kinds": {k: np.mean(x)*100 for k, x in kd.items()},
            "strength": {k: np.mean(x)*100 for k, x in sd.items()}}


def main():
    pool, test = load_norm(ST)
    ref = Ref(pool)
    thr = calibrate(pool, ref)
    syn = pd.concat([pd.read_csv(f, parse_dates=["dt"]) for f in sorted(glob.glob(ST+"pieces/syn_*.csv.gz"))])
    ks = pd.read_csv(ST+"pieces/ks_000.csv.gz", parse_dates=["dt"])
    R = {v: evaluate(v, thr[v], ref, pool, test, pool, pool, syn, ks) for v in NAMES}
    H = {"cusum_f": thr["cusum_f"]}

    ALL = NAMES

    hours = lambda segs: sum(np.isfinite(g.judge_score).sum() for g in segs)/60
    nstr = syn.groupby("case").y.max().map(strength_of).value_counts()
    print(f"Потоковый режим (движок сервиса, окно 360 мин): норма 2024 {hours(pool):.0f} ч для порогов, "
          f"тест марта {hours(test):.0f} ч,")
    print(f"90 синтетических дефектов в тесте марта, бюджет 1 тревога / 100 ч, пороги max(EVT, conformal)\n")

    table("СРАВНЕНИЕ ВАРИАНТОВ В ПОТОКОВОМ РЕЖИМЕ",
          ["Вариант", "Найдено, %", "Задержка, мин", "Ложных на 100 ч", "Длит. тревоги, мин"],
          [[ALL[v], num(r["found"]), num(r["delay"]), num(r["false"]), num(r["dur"])]
           for v, r in R.items()])

    table("АБЛЯЦИЯ ПО ТИПАМ ДЕФЕКТОВ, %",
          ["Метод", "Лок. рост", "Дрейф", "Общий рост"],
          [[METHOD[v], num(R[v]["kinds"][1]), num(R[v]["kinds"][2]), num(R[v]["kinds"][3])] for v in NAMES])

    table("НАЙДЕНО ПО ТИПУ И СИЛЕ ДЕФЕКТА, %",
          ["Вариант", "Лок. рост", "Дрейф", "Общий рост",
           f"Слабые (n = {nstr['слабые']})", f"Средние (n = {nstr['средние']})", f"Сильные (n = {nstr['сильные']})"],
          [[NAMES[v]]+[num(R[v]["kinds"][k]) for k in (1, 2, 3)]
           + [num(R[v]["strength"][k]) for k in ("слабые", "средние", "сильные")] for v in NAMES])

    table("ПЕРВАЯ ТРЕВОГА НА КС И ЛОЖНЫЕ СРАБАТЫВАНИЯ НА ТЕСТЕ  (отметки 14:08 и 22:41)",
          ["Вариант", "КС-1", "КС-2", "Ложных на тесте", "Порог h"],
          [[ALL[v], r["ks1"], r["ks2"], str(r["test"]), num(H[v], 0) if v in H else "—"] for v, r in R.items()])
    print("  CUSUM1 — CUSUM по судье без забывания; CUSUM2 — CUSUM по судье с забыванием 0,99 (итоговая модель)")

    pd.DataFrame([{"вариант": ALL[v], **{k: x for k, x in r.items() if k not in ("kinds", "strength")}}
                  for v, r in R.items()]).to_csv(ST+"ablation_stream.csv", index=False)


if __name__ == "__main__":
    main()
