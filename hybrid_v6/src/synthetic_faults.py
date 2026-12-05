"""Known artificial targets only. They are not real fault-onset annotations."""
import numpy as np
try:
    from .config import CH, GROUPS
except ImportError:
    from config import CH, GROUPS


def generate_anomaly(w, kind, rng):
    """Return modified DataFrame X, soft severity[T], group[T] (-100=ignore).

    kind0: unmodified assumed background; kind1: local + sparse impulses;
    kind2: 3–5h slow drift on 1–2 groups; kind3: all bearing supports + heat.
    """
    out = w.copy(deep=True)
    n = len(w)
    score, group = np.zeros(n, dtype=np.float32), np.full(n, -100, dtype=np.int64)
    if kind == 0:
        return out, score, group
    if kind not in (1, 2, 3):
        raise ValueError("kind must be 0,1,2,3")
    if n < 121:
        raise ValueError("Need enough rows to preserve first-hour baseline")
    t0 = int(rng.integers(90, max(91, min(n-20, n//2))))
    duration = int(rng.integers(180, 301) if kind == 2 else rng.integers(60, 181))
    progress = np.clip((np.arange(n)-t0)/duration, 0., 1.)
    groups = list(GROUPS.values())
    if kind == 1:
        chosen = [int(rng.integers(5))]
        factor = rng.uniform(1.4, 2.5)
    elif kind == 2:
        chosen = list(rng.choice(5, size=int(rng.integers(1, 3)), replace=False))
        factor = rng.uniform(1.4, 2.5)
    else:
        chosen, factor = [0, 1, 2, 3], rng.uniform(1.8, 3.)
    log_growth = np.zeros((n, 5))
    for g in chosen:
        log_growth[:, g] = np.log(factor)*progress
        for channel in groups[g]:
            value = w[CH[channel]].to_numpy()*np.exp(log_growth[:, g])
            if kind == 1:
                spikes = (rng.random(n) < .08) & (progress > 0)
                value *= 1.+spikes*progress*rng.uniform(.1, .35)
            out[CH[channel]] = value
    if kind == 3:
        for c in ("T606", "T638"):
            out[c] = w[c].to_numpy()+rng.uniform(1., 5.)*progress
        out["VoГГ"] = w["VoГГ"].to_numpy()*np.exp(.25*np.log(factor)*progress)
    # Soft synthetic target proportional to known injected growth, not elapsed-to-failure.
    score = np.clip(log_growth.max(axis=1)/np.log(2.), 0., 1.).astype(np.float32)
    active = score > 0
    group[active] = log_growth[active].argmax(axis=1)
    # General growth has no unique damaged support: deterministic dominant/tied-first group.
    return out, score, group


def cases_for_blocks(blocks, seed):
    cases = []
    for i, (bid, w) in enumerate(blocks):
        for kind in range(4):
            rng = np.random.default_rng(np.random.SeedSequence([seed, i, kind]))
            x, y, g = generate_anomaly(w, kind, rng)
            cases.append({"block": bid, "case": f"{bid}/kind{kind}", "kind": kind,
                          "data": x, "y": y, "group": g})
    return cases
