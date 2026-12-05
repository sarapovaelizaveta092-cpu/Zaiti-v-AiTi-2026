"""Feature engineering and decision rule, copied VERBATIM from v5/v6 (torch-free).

feats3/features26/padded_history: hybrid_v6/src/neural_branch.py
meta_features/cascade:            hybrid_v6/src/meta_judge.py
Any change here breaks equivalence with the trained weights.
"""
import numpy as np
from .constants import CH, COND, FLOOR
from .local_branch import tau_series


def feats3(w, cfg):
    # NOTE: эквивалент feats3 из vendor/модель/hybrid.py.
    # Uses the same 21 channels; tau uses complete past five-minute slices.
    if len(w) < cfg.baseline_rows:
        return np.zeros((len(w), 21), dtype=np.float32)
    cols, vibration = [], []
    for c in CH:
        x = w[c].astype(float).clip(lower=FLOOR[c])
        med = x.rolling(15, min_periods=5).median()
        z = np.log(med/max(x.iloc[:cfg.baseline_rows].median(), FLOOR[c])).to_numpy()
        vibration.append(z)
        cols.append(z)
    for c in CH:
        x = w[c].astype(float).clip(lower=FLOOR[c])
        p = np.log(x.rolling(15, min_periods=5).max()/x.rolling(15, min_periods=5).median())
        cols.append((p-p.iloc[:cfg.baseline_rows].median()).to_numpy())
    for i, c in enumerate(COND):
        cols.append(((w[c].rolling(15, min_periods=5).median() -
                      w[c].iloc[:cfg.baseline_rows].median()) /
                     [10., 500., 200., 20.][i]).to_numpy())
    v = np.column_stack(vibration)
    # Avoid nanmean empty-slice warnings before the first median is available.
    count = np.isfinite(v).sum(axis=1)
    mean = np.divide(np.nansum(v, axis=1), count, out=np.zeros(len(v)), where=count > 0)
    cols.append(tau_series(mean))
    for c in ("V1", "V2"):
        x = w[c].astype(float).clip(lower=FLOOR[c])
        cols.append(np.log(x.rolling(15, min_periods=5).median()/
                           max(x.iloc[:cfg.baseline_rows].median(), FLOOR[c])).to_numpy())
    for c in ("T606", "T638"):
        cols.append(((w[c].rolling(15, min_periods=5).median() -
                      w[c].iloc[:cfg.baseline_rows].median())/5.).to_numpy())
    return np.nan_to_num(np.column_stack(cols), nan=0., posinf=0., neginf=0.).astype(np.float32)


def features26(w, local, cfg):
    return np.column_stack([feats3(w, cfg),
                            np.nan_to_num(local["group_residuals"], nan=0.)]).astype(np.float32)


def padded_history(features, endpoint, length, cfg):
    """endpoint is exclusive; valid suffix never includes baseline rows."""
    available = endpoint-cfg.baseline_rows
    if not cfg.nn_min_window <= length <= min(cfg.nn_max_window, available):
        raise ValueError("History length outside available past")
    x = np.zeros((cfg.nn_max_window, 26), dtype=np.float32)
    x[-length:] = features[endpoint-length:endpoint]
    return x


def meta_features(local, neural):
    g = local["group_residuals"]
    n = len(g)
    valid = np.isfinite(g).all(axis=1)
    ordered = np.sort(g, axis=1)
    maximum, second = ordered[:, -1], ordered[:, -2]
    taus = local["group_taus"]
    safe_tau = np.where(np.isfinite(taus), taus, -np.inf).max(axis=1)
    safe_tau[~np.isfinite(safe_tau)] = 0.
    agreement = ((local["top_group_idx"] == neural["nn_group_idx"]) &
                 (local["top_group_idx"] >= 0)).astype(float)
    velocity = np.zeros(n)
    if n > 15:
        ok = np.isfinite(maximum[15:]) & np.isfinite(maximum[:-15])
        velocity[15:] = np.where(ok, maximum[15:]-maximum[:-15], 0.)
    x = np.column_stack([
        maximum, second, maximum-second, safe_tau, neural["nn_score"], agreement,
        neural["nn_history_ratio"], np.clip(local["top_group_duration"]/60., 0., 1.),
        velocity])
    x[~valid] = np.nan
    return x.astype(np.float32)


def cascade(judge_score, local_held_10min, thresholds):
    j, d = np.asarray(judge_score, float), np.asarray(local_held_10min, float)
    if j.shape != d.shape:
        raise ValueError("Scores must align")
    if thresholds["thr_judge_warn"] > thresholds["thr_judge_alarm"]:
        raise ValueError("Judge warning threshold cannot exceed alarm threshold")
    jf, df = np.isfinite(j), np.isfinite(d)
    warning = ((jf & (j > thresholds["thr_judge_warn"])) |
               (df & (d > thresholds["thr_local_warn"])))
    # No fallback/OR for alarm, including before judge readiness.
    alarm = jf & (j > thresholds["thr_judge_alarm"])
    return {"warning": warning, "alarm": alarm,
            "warning_ready": jf | df, "alarm_ready": jf}
