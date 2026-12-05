"""v6 data-drift checks: is an alarm a vibration change or a different machine/regime?

PSI, Kolmogorov-Smirnov and IQR-normalised median shift per channel, grouped into
regime (operating conditions), vibration and temperature. Evidently is optional:
when installed an HTML report is written as well; the numbers here do not depend on it.
"""
import numpy as np
import pandas as pd
from scipy import stats
try:
    from .config import CH, COND, TEMPS
except ImportError:
    from config import CH, COND, TEMPS

CHANNEL_GROUP = {**{c: "режим" for c in COND}, **{c: "вибрация" for c in CH},
                 **{c: "температура" for c in TEMPS}}


def psi(reference, current, bins=10):
    ref = np.asarray(reference, float)
    cur = np.asarray(current, float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if len(ref) < bins or len(cur) < bins:
        return np.nan
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins+1)))
    if len(edges) < 3:
        return 0. if np.allclose(cur, ref[0]) else np.inf
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0]/len(ref)
    q = np.histogram(cur, edges)[0]/len(cur)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return float(np.sum((q-p)*np.log(q/p)))


def channel_drift(reference, current, channels, bins=10, label="current"):
    rows = []
    for c in channels:
        ref = reference[c].to_numpy(float)
        cur = current[c].to_numpy(float)
        ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
        if len(ref) < 30 or len(cur) < 30:
            continue
        iqr = max(np.subtract(*np.quantile(ref, [.75, .25])), 1e-9)
        ks = stats.ks_2samp(ref, cur)
        value = psi(ref, cur, bins)
        lo, hi = np.quantile(ref, [.005, .995])
        rows.append({"comparison": label, "channel": c, "group": CHANNEL_GROUP.get(c, "прочее"),
                     "psi": value, "ks_stat": float(ks.statistic),
                     "median_shift_iqr": float((np.median(cur)-np.median(ref))/iqr),
                     "share_outside_ref_99": float(np.mean((cur < lo) | (cur > hi))),
                     "psi_level": "сильный" if value > .25 else "умеренный" if value > .1 else "нет",
                     "n_ref": len(ref), "n_cur": len(cur)})
    return pd.DataFrame(rows)


def interpret(table, month_prefix="train месяц", ratio_limit=2., floor=.25):
    """One verdict per comparison, calibrated against NATURAL month-to-month variability.

    PSI on a one-day episode vs half a year of data is almost always large (autocorrelation,
    seasonal ambient temperature), so the verdict uses the median shift in IQR units divided
    by the largest shift any train month shows against the other months (leave-one-out
    for the month rows themselves). A channel is unusual if that ratio > ratio_limit.
    """
    months = table[table.comparison.str.startswith(month_prefix)]
    rows = []
    for label, g in table.groupby("comparison", sort=False):
        ref = months[months.comparison != label]
        natural = ref.assign(a=ref.median_shift_iqr.abs()).groupby("channel").a.max()
        ratio = g.set_index("channel").median_shift_iqr.abs() / \
            natural.reindex(g.channel).fillna(0).clip(lower=floor).to_numpy()
        unusual = ratio > ratio_limit
        group = g.set_index("channel").group
        share = {grp: float(unusual[group == grp].mean()) if (group == grp).any() else np.nan
                 for grp in ("режим", "вибрация", "температура")}
        vib_up = [c for c in unusual.index[unusual] if group[c] == "вибрация"]
        regime, vib = share["режим"], share["вибрация"]
        if regime >= .5:
            verdict = "сдвиг режима работы сверх сезонного: перекалибровать порог перед выводами о дефекте"
        elif vib >= .8:
            verdict = ("уровень всех каналов вибрации сдвинут при обычном режиме: общий рост вибрации, "
                       "другой агрегат или калибровка датчиков; сравнить с нормой этого агрегата")
        elif vib > 0:
            verdict = f"отклонение отдельных каналов вибрации при обычном режиме ({', '.join(vib_up)}): похоже на локальный дефект или датчик"
        elif share["температура"] and share["температура"] > 0:
            verdict = "вибрация и режим в пределах сезонной изменчивости; отклоняются температуры"
        else:
            verdict = "существенного сдвига относительно сезонной изменчивости нет"
        rows.append({"comparison": label, "share_regime_unusual": regime,
                     "share_vibration_unusual": vib, "share_temperature_unusual": share["температура"],
                     "unusual_channels": ", ".join(unusual.index[unusual]),
                     "max_ratio_channel": ratio.idxmax() if ratio.notna().any() else None,
                     "max_ratio": float(ratio.max()) if ratio.notna().any() else np.nan,
                     "verdict": verdict})
    return pd.DataFrame(rows)


def regime_envelope(train_frame, quantiles=(.005, .995)):
    """Per-channel train envelope stored in the frozen policy (causal per-row check later)."""
    lo, hi = quantiles
    return {c: [float(train_frame[c].quantile(lo)), float(train_frame[c].quantile(hi))]
            for c in COND+CH if c in train_frame}


def envelope_flags(frame, envelope):
    """Row-wise, causal: True where a regime (COND) or vibration (CH) channel leaves the train envelope."""
    def outside(cols):
        cols = [c for c in cols if c in envelope and c in frame]
        if not cols:
            return np.zeros(len(frame), dtype=bool)
        x = frame[cols].to_numpy(float)
        lo = np.array([envelope[c][0] for c in cols])
        hi = np.array([envelope[c][1] for c in cols])
        return ((x < lo) | (x > hi)).any(axis=1)
    return outside(COND), outside(CH)


def evidently_report(reference, current, path):
    """Optional HTML report. Returns a status string; never raises."""
    try:
        try:  # evidently >= 0.7
            from evidently import Report
            from evidently.presets import DataDriftPreset
            snapshot = Report([DataDriftPreset()]).run(current_data=current, reference_data=reference)
            snapshot.save_html(str(path))
        except ImportError:  # evidently 0.4-0.6
            from evidently.report import Report
            from evidently.metric_preset import DataDriftPreset
            report = Report(metrics=[DataDriftPreset()])
            report.run(reference_data=reference, current_data=current)
            report.save_html(str(path))
        return "written"
    except ImportError:
        return "evidently not installed"
    except Exception as exc:  # pragma: no cover - API differences between versions
        return f"failed: {type(exc).__name__}: {exc}"
