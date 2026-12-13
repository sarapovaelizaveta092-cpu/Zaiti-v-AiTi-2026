"""Метрики итоговой модели: CUSUM с забыванием 0,99 по оценке мета-судьи v6 (потоковый режим, движок сервиса).

Тревога: S > h. Предупреждение: судья > thr_warn ИЛИ тревога. Порог предупреждения подбирается тем же
методом (max EVT/conformal, куски 24 ч) под бюджет 2 события / 100 ч для объединения с тревогой:
бюджет самого порога ужимается в 0,9 раза, пока объединение не уложится в 2.
Подписи таблиц совпадают с презентацией (слайды 6, 7, 8, 9 и приложение Б).
"""
import sys, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from ablation_stream import Ref, score, calibrate, load_norm, strength_of, ST
from stream_eval import chunks, cfg, MERGE
from src.thresholds import calibrate_level, event_intervals, poisson_upper
from report_fmt import num, table

V = "cusum_f"
WARN_BUDGET = 2.0
MN = {1: "Январь", 2: "Февраль", 3: "Март", 4: "Апрель", 5: "Май", 6: "Июнь"}
KIND = {1: "Локальный рост + импульсы", 2: "Медленный дрейф", 3: "Общий рост + нагрев"}
STR = {"слабые": "Слабые (< 1,5×)", "средние": "Средние (1,5–2×)", "сильные": "Сильные (≥ 2×)"}


def flags(g, ref, h, tw):
    """Минутные флаги (тревога, предупреждение) и признак готовности."""
    s = score(g, V, ref); j = g.judge_score.to_numpy(float)
    alarm = np.isfinite(s) & (s > h)
    warn = (np.isfinite(j) & (j > tw)) | alarm
    return alarm, warn, np.isfinite(s)


def events(segs, ref, h, tw, level):
    ev, mins, durs = 0, 0, []
    for g in segs:
        a, w, ok = flags(g, ref, h, tw)
        iv = event_intervals(a if level == "alarm" else w, MERGE)
        ev += len(iv); durs += [z-a_+1 for a_, z in iv]; mins += int(ok.sum())
    return ev, mins/60, durs


def fit_warning(segs, ref, h):
    """Порог предупреждения при заданной тревоге: бюджет порога ужимается, пока объединение ≤ 2 / 100 ч."""
    judge = [g.judge_score.to_numpy(float) for g in segs]
    for k in range(30):
        b = WARN_BUDGET*0.9**k
        tw, _ = calibrate_level(chunks(judge), b, cfg)
        e, hh, _ = events(segs, ref, h, tw, "warning")
        if e/hh*100 <= WARN_BUDGET:
            break
    return tw, b


def fit(segs):
    """m0, s0 и h тревоги; затем порог предупреждения под бюджет объединения."""
    ref = Ref(segs); h = calibrate(segs, ref, [V])[V]
    tw, b = fit_warning(segs, ref, h)
    return ref, h, tw, b


def main():
    pool, test = load_norm(ST)
    ref, h, tw, wb = fit(pool)
    print("Вариант: CUSUM по оценке мета-судьи v6 с забыванием (потоковый режим, движок сервиса, окно 360 мин)\n")
    print("  S_t = max(0, λ·S_(t-1) + (judge_t − m0)/s0 − k),  тревога: S > h;  предупреждение: судья > порог или тревога\n")

    ea, ha, da = events(pool, ref, h, tw, "alarm")
    ew, hw, dw = events(pool, ref, h, tw, "warning")
    table("ПАРАМЕТРЫ CUSUM С ЗАБЫВАНИЕМ", ["Параметр", "Значение"], [
        ["m0", num(ref.m0, 3)], ["s0", num(ref.s0, 3)], ["k", "1"], ["λ", "0,99"], ["h", num(h, 1)],
        ["Окно, мин", "360"], ["Порог предупреждения", num(tw, 4)], ["Потолок S", "100 · прирост"],
        ["Уровень судьи без тревоги", "< " + num(ref.m0+ref.s0*(1+h/100), 2)],
        ["Бюджет тревоги, на 100 ч", "1"], ["Бюджет порога предупреждения, на 100 ч", num(wb, 2)],
        ["Бюджет объединения, на 100 ч", num(ew/hw*100, 2)]], aligns=["l", "r"])

    table("ЛОЖНЫЕ СРАБАТЫВАНИЯ НА КАЛИБРОВОЧНОЙ ВЫБОРКЕ",
          ["Сигнал", "Часы", "Событий", "На 100 ч", "Медианная длительность, мин"],
          [["Предупреждение", num(hw, 0), str(ew), num(ew/hw*100, 2), num(np.median(dw), 0)],
           ["Тревога", num(ha, 0), str(ea), num(ea/ha*100, 2), num(np.median(da), 0)]])
    et, ht, _ = events(test, ref, h, tw, "alarm"); wt, _, _ = events(test, ref, h, tw, "warning")
    print(f"  Тест марта (отложен, {num(ht, 0)} ч): тревог {et}, предупреждений {wt}; "
          f"верхняя 95 % граница {num(poisson_upper(et, ht), 2)} на 100 ч\n")

    norm_months = sorted({g.month.iloc[0] for g in pool})
    rows = []
    for m in norm_months:
        fit_ = [g for g in pool if g.month.iloc[0] != m]; held_ = [g for g in pool if g.month.iloc[0] == m]
        # тревога: m0, s0 и h заново без месяца; предупреждение: тревога прежняя, порог судьи заново без месяца
        r2, h2, _, _ = fit(fit_)
        a2, hh2, _ = events(held_, r2, h2, tw, "alarm")
        tw2, _ = fit_warning(fit_, ref, h)
        w2, _, _ = events(held_, ref, h, tw2, "warning")
        rows.append([MN[m], num(hh2, 0), str(a2), num(a2/hh2*100, 2), str(w2), num(w2/hh2*100, 2)])
    table("ПЕРЕНОС НА МЕСЯЦ ВНЕ ОБУЧЕНИЯ  (порог подобран без этого месяца)",
          ["Месяц", "Часы", "Тревога: событий", "Тревога: на 100 ч", "Предупреждение: событий",
           "Предупреждение: на 100 ч"], rows)

    syn = pd.concat([pd.read_csv(f, parse_dates=["dt"]) for f in sorted(glob.glob(ST+"pieces/syn_*.csv.gz"))])
    R = []
    for (case, kind), g in syn.groupby(["case", "kind"]):
        g = g.sort_values("dt"); y = g.y.to_numpy(float); on = int(np.flatnonzero(y > 0)[0])
        a, w, _ = flags(g, ref, h, tw)
        ha_, hw_ = np.flatnonzero(a[on:]), np.flatnonzero(w[on:])
        R.append({"kind": kind, "st": strength_of(y.max()), "da": len(ha_) > 0, "dw": len(hw_) > 0,
                  "la": ha_[0] if len(ha_) else np.nan, "lw": hw_[0] if len(hw_) else np.nan,
                  "fa": bool(a[:on].any()), "fw": bool(w[:on].any())})
    R = pd.DataFrame(R)
    table("ОБНАРУЖЕНИЕ СИНТЕТИЧЕСКИХ ДЕФЕКТОВ  (90 дефектов в тесте марта)",
          ["Показатель", "Предупреждение", "Тревога"],
          [["Найдено, %", num(R.dw.mean()*100), num(R.da.mean()*100)],
           ["Задержка, мин", num(R.lw.median(), 0), num(R.la.median(), 0)],
           ["Ложных срабатываний до дефекта", str(int(R.fw.sum())), str(int(R.fa.sum()))]])

    table("ОБНАРУЖЕНИЕ ТРЕВОГОЙ ПО СИЛЕ ДЕФЕКТА", ["Сила дефекта", "n", "Найдено, %", "Задержка, мин"],
          [[STR[s], str(len(g)), num(g.da.mean()*100), num(g.la.median(), 0)]
           for s in ("слабые", "средние", "сильные") for g in [R[R.st == s]]])

    table("ОБНАРУЖЕНИЕ ПО ТИПУ ДЕФЕКТА",
          ["Тип дефекта", "n", "Найдено, %", "Задержка предупр., мин", "Задержка тревоги, мин"],
          [[KIND[k], str(len(g)), num(g.da.mean()*100), num(g.lw.median(), 0), num(g.la.median(), 0)]
           for k in (1, 2, 3) for g in [R[R.kind == k]]])

    ks = pd.read_csv(ST+"pieces/ks_000.csv.gz", parse_dates=["dt"])
    rows = []
    for src, mark in (("КС-1", "14:08"), ("КС-2", "22:41")):
        g = ks[ks.source == src].sort_values("dt"); a, w, _ = flags(g, ref, h, tw)
        fa, fw = g.dt[a].iloc[0], g.dt[w].iloc[0]
        lead = (pd.Timestamp(f"{fa:%Y-%m-%d} {mark}")-fa).total_seconds()/3600
        rows.append([src, f"{fw:%H:%M}", f"{fa:%H:%M}", mark, num(lead)])
    table("КОНТРОЛЬНЫЕ СЛУЧАИ", ["Запись", "Предупреждение", "Тревога", "Отметка", "Опережение, ч"], rows)


if __name__ == "__main__":
    main()
