"""CUSUM-накопитель поверх оценки мета-судьи v6. Импорт ничего не обучает и не читает.

Идея: обычный порог срабатывает, только когда оценка 10 минут подряд выше порога.
Слабый, но долгий сдвиг (КС-2: судья час держится около порога) он пропускает.
CUSUM копит устойчивое превышение:

    z_t = (s_t - m0) / s0                    # оценка в устойчивых единицах нормы
    S_t = max(0, S_{t-1} + z_t - k)          # односторонний CUSUM Пейджа
    сигнал, если S_t > h

- m0, s0 — медиана и устойчивый разброс (1.4826*MAD) оценки на блоках НОРМЫ пула калибровки;
- k — допуск в единицах s0: меньшие отклонения не накапливаются. Фиксируется заранее (config);
- h — подбирается тем же методом, что пороги v6 (max EVT/conformal), под бюджет событий.

S обнуляется, когда оценки нет (прогрев, перерыв данных, плохое качество), — как и
история модели. Никаких будущих данных: S_t зависит только от s_1..s_t.
"""
import numpy as np
try:
    from .thresholds import calibrate_level, event_count, poisson_upper, select_thresholds
except ImportError:
    from thresholds import calibrate_level, event_count, poisson_upper, select_thresholds

CUSUM_K_DEFAULT = 1.0  # сдвиг в 1 устойчивую сигму нормы; выбран до просмотра КС, см. README


def robust_reference(scores):
    """Медиана и устойчивый разброс по всем готовым минутам блоков нормы."""
    x = np.concatenate([np.asarray(s, float)[np.isfinite(s)] for s in scores])
    if not len(x):
        raise ValueError("No finite calibration scores for CUSUM reference")
    m0 = float(np.median(x))
    s0 = float(1.4826*np.median(np.abs(x-m0)))
    if not np.isfinite(s0) or s0 <= 0:
        s0 = float(np.std(x)) or 1.
    return m0, s0


def cusum(score, m0, s0, k):
    """Односторонний CUSUM. NaN во входе -> NaN на выходе и сброс накопления."""
    x = np.asarray(score, float)
    out = np.full(len(x), np.nan)
    acc = 0.
    for i, v in enumerate(x):
        if not np.isfinite(v):
            acc = 0.
            continue
        acc = max(0., acc+(v-m0)/s0-k)
        out[i] = acc
    return out


def decide(cusum_score, judge, local, thr):
    """Решение варианта «CUSUM»:
    - тревога: S > h_alarm (накопленное устойчивое превышение оценки судьи);
    - предупреждение: правило v6 без изменений (судья > thr_judge_warn ИЛИ детектор >
      thr_local_warn) ИЛИ тревога. Быстрый сигнал обычного порога остаётся предупреждением.
    """
    c, j, l = (np.asarray(x, float) for x in (cusum_score, judge, local))
    cf, jf, lf = np.isfinite(c), np.isfinite(j), np.isfinite(l)
    alarm = cf & (c > thr["h_alarm"])
    warning = (jf & (j > thr["thr_judge_warn"])) | (lf & (l > thr["thr_local_warn"])) | alarm
    return {"warning": warning, "alarm": alarm, "warning_ready": cf | jf | lf, "alarm_ready": cf}


def calibrate(pool, cfg, k=CUSUM_K_DEFAULT):
    """pool: dicts с 'judge' и 'local' (удержанные оценки) только по блокам НОРМЫ.

    - h_alarm: тем же методом, что пороги v6 (cfg.calibration_method), под бюджет тревог;
    - пороги предупреждения судьи и детектора: select_thresholds v6 на том же пуле
      (т.е. ровно те же, что в замороженной политике v6, если пул тот же);
    - частота объединённого предупреждения проверяется и пишется в отчёт.
    """
    if not pool:
        raise ValueError("Empty calibration pool")
    if any(str(p.get("split", "")).startswith(("test", "КС", "KS")) for p in pool):
        raise ValueError("Test/KS blocks must never enter calibration")
    js = [np.asarray(p["judge"], float) for p in pool]
    ls = [np.asarray(p["local"], float) for p in pool]
    m0, s0 = robust_reference(js)
    cs = [cusum(j, m0, s0, k) for j in js]
    budgets = cfg.budgets_events_per_100h
    h_alarm, rep_alarm = calibrate_level(cs, budgets["alarm"], cfg)
    base, rep_base = select_thresholds([{"judge": j, "local": l} for j, l in zip(js, ls)], cfg)
    thr = {"cusum_k": float(k), "cusum_m0": m0, "cusum_s0": s0, "h_alarm": float(h_alarm),
           "thr_judge_warn": base["thr_judge_warn"], "thr_local_warn": base["thr_local_warn"],
           "thr_judge_alarm_v6": base["thr_judge_alarm"]}
    hours, count = 0., 0
    for c, j, l in zip(cs, js, ls):
        d = decide(c, j, l, thr)
        hours += d["warning_ready"].sum()/60
        count += event_count(d["warning"], cfg.event_merge_minutes)
    report = {"alarm_cusum": rep_alarm, "v6_thresholds": rep_base,
              "warning_union": {"events": count, "hours": hours, "rate_per_100h": count/hours*100,
                                "poisson95_upper_per_100h": poisson_upper(count, hours),
                                "budget_per_100h": budgets["warning"]}}
    return thr, report


def apply(judge, local, thr):
    """Полный расчёт для одного непрерывного ряда: CUSUM и решение."""
    c = cusum(judge, thr["cusum_m0"], thr["cusum_s0"], thr["cusum_k"])
    return c, decide(c, judge, local, thr)
