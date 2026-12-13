"""Строки абляции для заморозки окна: вариант 6 (CUSUM, забывание 0,99) на оценках прогона С ЗАМОРОЗКОЙ.
7: пороги и m0/s0 прежние (подобраны на потоке без заморозки);
8: m0/s0 и h заново подобраны на норме прогона с заморозкой (тем же методом, бюджет 1/100 ч).
Перенос на месяц: для 7 — порог, подобранный без месяца на потоке без заморозки; для 8 — на потоке с заморозкой."""
import sys, glob
sys.path.insert(0, "/home/claude/an")
import numpy as np, pandas as pd
from stream_eval import segments, cusum, chunks, cfg, MERGE, BUDGET
from ablation_stream import Ref
from src.thresholds import calibrate_level, event_intervals

FZ = "/mnt/user-data/uploads/нейроооо/hybrid_service/stream_experiment_freeze/pieces/"
NF = "/mnt/user-data/uploads/нейроооо/hybrid_service/stream_experiment/pieces/"

def load_norm(d):
    n = pd.concat([pd.read_csv(f, parse_dates=["dt"]) for f in sorted(glob.glob(d+"norm_*.csv.gz"))]).sort_values("dt").reset_index(drop=True)
    n["month"] = n.dt.dt.month
    tm = (n.dt >= "2024-03-18") & (n.dt < "2024-04-01")
    return segments(n[~tm]), segments(n[tm])

def sc(g, r): return cusum(g.judge_score.to_numpy(float), r.m0, r.s0, lam=0.99)
def fit(segs):
    r = Ref(segs); h, _ = calibrate_level(chunks([sc(g, r) for g in segs]), BUDGET, cfg); return r, h
def count(segs, r, h):
    ev, mins, durs = 0, 0, []
    for g in segs:
        s = sc(g, r); iv = event_intervals(np.isfinite(s) & (s > h), MERGE)
        ev += len(iv); durs += [z-a+1 for a, z in iv]; mins += int(np.isfinite(s).sum())
    return ev, mins/60, durs

nf_pool, _ = load_norm(NF); fz_pool, fz_test = load_norm(FZ)
syn = pd.concat([pd.read_csv(f, parse_dates=["dt"]) for f in sorted(glob.glob(FZ+"syn_*.csv.gz"))])
ks = pd.read_csv(FZ+"ks_000.csv.gz", parse_dates=["dt"])
rows = []
for name, src in (("7. вариант 6 + заморозка, порог прежний", nf_pool), ("8. вариант 6 + заморозка, порог пересчитан", fz_pool)):
    r, h = fit(src)
    e, hh, d = count(fz_pool, r, h); et, _, _ = count(fz_test, r, h)
    lomo = {}
    for m in (4, 5):
        r2, h2 = fit([g for g in src if g.month.iloc[0] != m])
        e2, hh2, _ = count([g for g in fz_pool if g.month.iloc[0] == m], r2, h2); lomo[m] = e2/hh2*100
    det, dly = [], []
    for case, g in syn.groupby("case"):
        g = g.sort_values("dt"); y = g.y.to_numpy(float); on = int(np.flatnonzero(y > 0)[0])
        s = sc(g, r); hit = np.flatnonzero((np.isfinite(s) & (s > h))[on:])
        det.append(len(hit) > 0); dly += [hit[0]] if len(hit) else []
    k = {}
    for s_, g in ks.groupby("source"):
        g = g.sort_values("dt"); s = sc(g, r); fl = np.isfinite(s) & (s > h)
        k[s_] = g.dt[fl].iloc[0].strftime("%H:%M") if fl.any() else "нет"
    rows.append({"вариант": name, "найдено, %": np.mean(det)*100, "задержка, мин": float(np.median(dly)),
                 "ложных/100 ч": e/hh*100, "апрель": lomo[4], "май": lomo[5], "тревога, мин": float(np.median(d)),
                 "тест марта": et, "КС-1": k["КС-1"], "КС-2": k["КС-2"], "h": h, "m0": r.m0, "s0": r.s0, "n_syn": len(det)})
T = pd.DataFrame(rows); T.to_csv("/home/claude/stream/ablation_freeze.csv", index=False)
pd.set_option("display.width", 250)
print("Заморозка окна в потоке: вариант 6 на оценках прогона с заморозкой (синтетика: %d случаев)\n" % T.n_syn.iloc[0])
print(T[["вариант", "найдено, %", "задержка, мин", "ложных/100 ч", "апрель", "май", "тревога, мин"]].to_string(index=False, float_format=lambda x: f"{x:.1f}"))
print("\nКС, первая тревога; ложных на тесте марта; порог h\n")
print(T[["вариант", "КС-1", "КС-2", "тест марта", "h"]].to_string(index=False, float_format=lambda x: f"{x:.0f}"))
