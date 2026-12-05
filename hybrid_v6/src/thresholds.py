"""v6 threshold calibration: EVT (peaks-over-threshold), conformal and exact empirical.

All functions take lists of per-block score arrays from ASSUMED-NORMAL data only.
NaN means "not ready" and is never counted as normal or abnormal time.
The rule everywhere is strict: an alarm minute is `score > threshold`.
"""
import math
import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------- events
def event_intervals(flag, merge_minutes):
    """One continuous minute sequence only; never merge across blocks or gaps."""
    pos = np.flatnonzero(np.asarray(flag, dtype=bool))
    if not len(pos):
        return []
    cuts = np.flatnonzero(np.diff(pos) > merge_minutes+1)+1
    return [(int(p[0]), int(p[-1])) for p in np.split(pos, cuts)]


def event_count(flag, merge_minutes):
    p = np.flatnonzero(flag)
    return int(1+np.sum(np.diff(p) > merge_minutes+1)) if len(p) else 0


def ready_hours(scores):
    return sum(int(np.isfinite(s).sum()) for s in scores)/60


def rate_per_100h(scores, threshold, merge):
    hours = ready_hours(scores)
    if hours <= 0:
        return np.nan, 0, 0.
    count = sum(event_count(np.isfinite(s) & (s > threshold), merge) for s in scores)
    return count/hours*100, count, hours


def cluster_peaks(scores, u, merge):
    """Declustered exceedances of level u: one peak per merged event, per block."""
    peaks = []
    for s in scores:
        s = np.asarray(s, float)
        flag = np.isfinite(s) & (s > u)
        for a, z in event_intervals(flag, merge):
            peaks.append(float(np.nanmax(s[a:z+1])))
    return np.asarray(peaks)


def poisson_upper(count, hours, confidence=.95):
    """Exact one-sided Poisson (Garwood) upper bound, events per 100 h.

    Unlike a bootstrap over zero-event blocks it is not [0,0] when count == 0.
    """
    if hours <= 0:
        return np.nan
    return stats.chi2.ppf(confidence, 2*(count+1))/2/hours*100


# ---------------------------------------------------------------- empirical
def empirical_threshold(scores, target, merge, max_candidates=4000):
    """Smallest threshold whose observed event rate <= target (full scan, not monotone).

    Candidates are the exact observed values (not a 201-point quantile grid),
    so the jump "8 events -> 0 events" seen in v5 cannot happen silently.
    """
    x = np.concatenate([np.asarray(s, float)[np.isfinite(s)] for s in scores])
    if not len(x):
        raise ValueError("No finite calibration scores")
    hours = ready_hours(scores)
    cand = np.unique(x)
    if len(cand) > max_candidates:
        cand = cand[-max_candidates:]  # only the upper tail can satisfy a small budget
    feasible = None
    for t in cand:  # ascending; keep the smallest feasible value
        count = sum(event_count(np.isfinite(s) & (s > t), merge) for s in scores)
        if count/hours*100 <= target:
            feasible = float(t)
            break
    return {"method": "empirical", "threshold": feasible if feasible is not None
            else float(np.nextafter(x.max(), np.inf)), "hours": hours}


# ---------------------------------------------------------------- EVT / POT
def _gpd_fit(excess):
    excess = np.asarray(excess, float)
    try:
        xi, _, sigma = stats.genpareto.fit(excess, floc=0)
        if not (np.isfinite(xi) and np.isfinite(sigma) and sigma > 0):
            raise ValueError
    except Exception:  # pragma: no cover - numerical fallback
        xi, sigma = 0., float(np.mean(excess))
    # A short (xi<0) tail fitted from ~20 peaks can put the end point below values
    # already observed. For alarms we stay conservative: xi is clipped to [0, 0.5]
    # (exponential tail at least), refitting sigma for xi=0 when clipped.
    if xi < 0:
        xi, sigma = 0., float(np.mean(excess))
    return float(min(xi, .5)), float(sigma)


def evt_threshold(scores, target, merge, base_quantile=.97, min_peaks=20):
    """Peaks-over-threshold with declustering (SPOT-style).

    lambda(t) = lambda(u) * GPD_sf(t-u). Solve lambda(t) = target events/100h.
    u is lowered from `base_quantile` until >= min_peaks clusters AND lambda(u) > target.
    """
    x = np.concatenate([np.asarray(s, float)[np.isfinite(s)] for s in scores])
    hours = ready_hours(scores)
    if not len(x) or hours <= 0:
        raise ValueError("No finite calibration scores")
    info = {"method": "evt", "hours": hours}
    for q in np.linspace(base_quantile, .5, 48):
        u = float(np.quantile(x, q))
        peaks = cluster_peaks(scores, u, merge)
        lam_u = len(peaks)/hours*100
        if len(peaks) >= min_peaks and lam_u > target:
            break
    else:
        info.update(threshold=float(np.nextafter(x.max(), np.inf)), status="TOO_FEW_PEAKS",
                    u=None, n_peaks=int(len(peaks)))
        return info
    xi, sigma = _gpd_fit(peaks-u)
    ratio = target/lam_u
    excess = -sigma*math.log(ratio) if abs(xi) < 1e-6 else sigma/xi*(ratio**(-xi)-1)
    info.update(threshold=float(u+excess), u=u, base_quantile=float(q), n_peaks=int(len(peaks)),
                lambda_u_per_100h=lam_u, xi=xi, sigma=sigma, status="OK",
                ks_pvalue=float(stats.kstest(peaks-u, "genpareto", args=(xi, 0, sigma)).pvalue))
    return info


# ---------------------------------------------------------------- conformal
def conformal_threshold(scores, target):
    """Split-conformal bound on per-block maxima.

    alpha = expected events per block at the target rate. For a new exchangeable
    normal block P(max > t) <= alpha, i.e. P(at least one alarm in the block) is bounded.
    """
    maxima, hours = [], []
    for s in scores:
        s = np.asarray(s, float)
        ok = np.isfinite(s)
        if ok.any():
            maxima.append(float(s[ok].max()))
            hours.append(ok.sum()/60)
    n = len(maxima)
    if not n:
        raise ValueError("No ready calibration blocks")
    alpha = float(np.clip(target*np.mean(hours)/100, 1e-9, .999))
    k = math.ceil((n+1)*(1-alpha))
    ordered = np.sort(maxima)
    if k > n:
        t, status = float(np.nextafter(ordered[-1], np.inf)), "TOO_FEW_BLOCKS_FOR_ALPHA"
    else:
        t, status = float(ordered[k-1]), "OK"
    return {"method": "conformal", "threshold": t, "alpha_per_block": alpha,
            "n_blocks": n, "k": k, "min_blocks_needed": math.ceil(1/alpha-1),
            "status": status}


def calibrate_level(scores, target, cfg, method=None):
    method = method or cfg.calibration_method
    merge = cfg.event_merge_minutes
    report = {"empirical": empirical_threshold(scores, target, merge)}
    report["evt"] = evt_threshold(scores, target, merge, cfg.evt_base_quantile, cfg.evt_min_peaks)
    report["conformal"] = conformal_threshold(scores, target)
    if method == "max_evt_conformal":
        chosen = max(report["evt"]["threshold"], report["conformal"]["threshold"])
    else:
        chosen = report[method]["threshold"]
    rate, count, hours = rate_per_100h(scores, chosen, merge)
    report["chosen"] = {"method": method, "threshold": float(chosen), "observed_events": count,
                        "observed_rate_per_100h": rate, "hours": hours,
                        "poisson95_upper_per_100h": poisson_upper(count, hours)}
    return float(chosen), report


# ---------------------------------------------------------------- policy
def select_thresholds(pool, cfg):
    """pool: list of dicts with 'judge' and 'local' arrays from ASSUMED-NORMAL blocks only.

    No test or KS argument exists. Alarm = judge only. Warning = judge OR local,
    the warning budget is split between branches and the union is then verified.
    """
    if not pool:
        raise ValueError("Empty calibration pool")
    if any(str(p.get("split", "")).startswith(("test", "КС", "KS")) for p in pool):
        raise ValueError("Test/KS blocks must never enter calibration")
    js = [np.asarray(p["judge"], float) for p in pool]
    ls = [np.asarray(p["local"], float) for p in pool]
    budgets = cfg.budgets_events_per_100h
    alarm, alarm_rep = calibrate_level(js, budgets["alarm"], cfg)
    share = cfg.warning_local_share
    report = {"alarm": alarm_rep}
    for step in range(30):
        scale = .85**step
        lw, lrep = calibrate_level(ls, budgets["warning"]*share*scale, cfg)
        jw, jrep = calibrate_level(js, budgets["warning"]*(1-share)*scale, cfg)
        jw = min(jw, alarm)
        merge = cfg.event_merge_minutes
        hours = sum((np.isfinite(j) | np.isfinite(l)).sum() for j, l in zip(js, ls))/60
        count = sum(event_count((np.isfinite(j) & (j > jw)) | (np.isfinite(l) & (l > lw)), merge)
                    for j, l in zip(js, ls))
        if count/hours*100 <= budgets["warning"]:
            break
    report["warning_local"], report["warning_judge"] = lrep, jrep
    report["warning_union"] = {"events": count, "hours": hours,
                               "rate_per_100h": count/hours*100,
                               "poisson95_upper_per_100h": poisson_upper(count, hours),
                               "budget_scale_steps": step}
    thresholds = {"thr_local_warn": float(lw), "thr_judge_warn": float(jw),
                  "thr_judge_alarm": float(alarm)}
    return thresholds, report


def flatten_report(report):
    rows = []
    for level, content in report.items():
        nested = {k: v for k, v in content.items() if isinstance(v, dict)}
        if not nested:
            nested = {"summary": content}
        for method, values in nested.items():
            row = {"level": level, "method": method}
            row.update({k: v for k, v in values.items() if not isinstance(v, (dict, list))})
            rows.append(row)
    return pd.DataFrame(rows)


def leave_one_month_out(pool, cfg, key="judge", level="alarm"):
    """Calibrate on all other months, count realised events on the held-out month.

    Shows how a threshold transfers to an unseen season - the main v5 weakness.
    """
    target = cfg.budgets_events_per_100h[level]
    months = sorted({p["month"] for p in pool})
    rows = []
    for m in months:
        fit = [np.asarray(p[key], float) for p in pool if p["month"] != m]
        held = [np.asarray(p[key], float) for p in pool if p["month"] == m]
        if not fit or not held:
            continue
        row = {"held_month": m, "score": key, "level": level, "target_per_100h": target,
               "held_blocks": len(held)}
        for method in ("empirical", "evt", "conformal", "max_evt_conformal"):
            if method == "max_evt_conformal":
                t = max(row["thr_evt"], row["thr_conformal"])
            elif method == "empirical":
                t = empirical_threshold(fit, target, cfg.event_merge_minutes)["threshold"]
            elif method == "evt":
                t = evt_threshold(fit, target, cfg.event_merge_minutes,
                                  cfg.evt_base_quantile, cfg.evt_min_peaks)["threshold"]
            else:
                t = conformal_threshold(fit, target)["threshold"]
            rate, count, hours = rate_per_100h(held, t, cfg.event_merge_minutes)
            row.update({f"thr_{method}": t, f"events_{method}": count,
                        f"rate_{method}": rate, "held_hours": hours})
        rows.append(row)
    return pd.DataFrame(rows)
