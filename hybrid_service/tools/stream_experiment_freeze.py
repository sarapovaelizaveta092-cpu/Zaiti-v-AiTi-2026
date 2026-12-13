"""Эксперимент С ЗАМОРОЗКОЙ: потоковые оценки v6 (движок сервиса, окно 360 мин), база окна
замораживается по сигналу итогового правила (предупреждение: судья > THR_W ИЛИ тревога CUSUM),
отпускается после 30 минут нормы — как в сервисе.
на всей норме 2024, 90 синтетических дефектах в тесте марта и КС-1/КС-2.
Каждый кусок сохраняется сразу; при перезапуске готовые куски пропускаются.
Запуск из папки hybrid_service: python tools/stream_experiment.py WORKER NWORKERS"""
import sys, time, os
from pathlib import Path
SVC = Path(__file__).resolve().parents[1]
V6 = SVC.parent/"hybrid_v6"
sys.path.insert(0, str(SVC)); sys.path.insert(0, str(V6))
import numpy as np, pandas as pd
from service.bundle import ModelBundle
from service.engine import StreamingEngine, EngineConfig
import json
sys.path.insert(0, str(SVC.parent/"итоговая_модель_v6_cusum"))
from cusum_stream import load_policy, CusumForget
POL = load_policy()
THR_W = float(json.loads((SVC/"stream_experiment_freeze"/"warning_thr.json").read_text())["thr_judge_warn"])
UNFREEZE = 30
from service.core.data_quality import read_data, quality
COLS = ["dt", "state", "quality", "judge_score", "local_score", "nn_score", "suspected_group", "nn_group", "baseline_frozen", "block_minutes", "cusum", "rule_warning", "rule_alarm"]
W, NW = int(sys.argv[1]), int(sys.argv[2])
OUT = str(SVC/"stream_experiment_freeze"/"pieces"); os.makedirs(OUT, exist_ok=True)
b = ModelBundle(str(SVC/"models"/"v6"), backend="numpy", verify=True)
cfg = EngineConfig(freeze_on_warning=False)  # встроенная заморозка выключена: ей управляет итоговое правило


def replay(frame, b, unit, cfg):
    eng = StreamingEngine(b, unit, cfg)
    cus = CusumForget(POL)
    rows = []
    for rec in frame.to_dict("records"):
        out = eng.step(rec)
        if out is None:
            continue
        j = out["judge_score"]
        s, alarm = cus.step(j)
        warn = alarm or (j is not None and np.isfinite(j) and j > THR_W)
        if warn:
            eng.frozen, eng.normal_streak = True, 0
        elif eng.frozen:
            eng.normal_streak += 1
            if eng.normal_streak >= UNFREEZE:
                eng.frozen, eng.normal_streak = False, 0
        out["cusum"], out["rule_alarm"], out["rule_warning"] = s, bool(alarm), bool(warn)
        rows.append(out)
    return pd.DataFrame(rows)
norm = read_data(str(V6/"data"/"normal.csv.gz")).drop(columns="row_id").reset_index(drop=True)
jobs = []
# норма: непрерывные участки (по времени), склеенные в куски ~8000 минут без разрыва участков
gap = norm.dt.diff() != pd.Timedelta(minutes=1)
segid = gap.cumsum().to_numpy()
bounds, start, acc = [], 0, 0
for s in np.unique(segid):
    idx = np.flatnonzero(segid == s)
    if acc and acc+len(idx) > 8000:
        bounds.append((start, idx[0])); start, acc = idx[0], 0
    acc += len(idx)
bounds.append((start, len(norm)))
for i, (a, z) in enumerate(bounds):
    jobs.append(("norm", i, a, z))
jobs.append(("ks", 0, 0, 0))
# синтетика: 90 случаев по 1200 минут в тесте марта
from src.synthetic_faults import generate_anomaly
mt = norm[(norm.dt >= "2024-03-18") & (norm.dt < "2024-04-01")].reset_index(drop=True)
ok = quality(mt).eq("ok").to_numpy()
sg = np.cumsum(np.r_[True, (np.diff(mt.dt.values).astype("timedelta64[m]").astype(int) != 1) | ~ok[1:] | ~ok[:-1]])
starts = []
for s in np.unique(sg):
    idx = np.flatnonzero((sg == s) & ok)
    if len(idx) >= 1200:
        starts += list(range(idx[0], idx[-1]-1200+2, 60))
rng = np.random.default_rng(20261206)
cases = [(kind, int(rng.choice(starts)), 7000+kind*1000+i) for kind in (1, 2, 3) for i in range(30)]
for ci, c in enumerate(cases):
    jobs.append(("syn", ci) + c)
t0 = time.time()
for n, job in enumerate(jobs):
    if n % NW != W:
        continue
    f = f"{OUT}/{job[0]}_{job[1]:03d}.csv.gz"
    if os.path.exists(f):
        continue
    if job[0] == "norm":
        r = replay(norm.iloc[job[2]:job[3]].reset_index(drop=True), b, "n", cfg)[COLS]
    elif job[0] == "ks":
        parts = []
        for name, fn in (("КС-1", "ks1.csv.gz"), ("КС-2", "ks2.csv.gz")):
            d = read_data(str(V6/"data"/fn)).drop(columns="row_id")
            parts.append(replay(d, b, name, cfg)[COLS].assign(source=name))
        r = pd.concat(parts)
    else:
        _, ci, kind, st, seed = job
        w = mt.iloc[st:st+1200].reset_index(drop=True)
        x, y, g = generate_anomaly(w.iloc[600:].reset_index(drop=True), kind, np.random.default_rng(seed))
        w2 = w.copy(); w2.iloc[600:, :] = x.values
        r = replay(w2, b, "s", cfg)[COLS]
        r = r.merge(pd.DataFrame({"dt": w.dt, "y": np.r_[np.zeros(600), y]}), on="dt", how="left")
        r = r.assign(case=ci, kind=kind)
    r.to_csv(f + ".tmp", index=False, compression="gzip"); os.replace(f + ".tmp", f)
    print(job[0], job[1], round(time.time()-t0), flush=True)
print("worker done", W, flush=True)
