"""Six independent local regressions plus an absolute-level global base."""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
try:
    from .constants import CH, COND, FLOOR, GROUPS, ModelConfig as Config
except ImportError:
    from constants import CH, COND, FLOOR, GROUPS, ModelConfig as Config


def held(x, length):
    return pd.Series(x).rolling(length, min_periods=length).min().to_numpy()


def tau_series(values, step=5, count=18):
    """Past-only 18 five-minute slices, tau-a (ties contribute zero)."""
    v = pd.Series(values).rolling(step, min_periods=step).median().to_numpy()[step-1::step]
    out = np.full(len(values), np.nan)
    if len(v) >= count:
        windows = sliding_window_view(v, count)
        a, z = np.triu_indices(count, 1)
        tau = np.sign(windows[:, z]-windows[:, a]).mean(axis=1)
        tau[~np.isfinite(windows).all(axis=1)] = np.nan
        idx = np.arange(step-1, len(values), step)[count-1:]
        out[idx] = tau
    return pd.Series(out).ffill().to_numpy()


def local_features(w, cfg):
    x = w[CH].astype(float).clip(lower=[FLOOR[c] for c in CH], axis=1)
    med = x.rolling(5, min_periods=5).median().to_numpy()
    base = x.iloc[:cfg.baseline_rows].median().to_numpy()
    cond = w[COND].rolling(15, min_periods=5).median().to_numpy()
    dc = cond-w[COND].iloc[:cfg.baseline_rows].median().to_numpy()
    return dc, np.log(med/base), cond, np.log(med)


def robust(residual):
    center = np.median(residual, axis=0)
    scale = np.maximum(1.4826*np.median(np.abs(residual-center), axis=0), .05)
    return center, scale


class LocalResidualBranch:
    def __init__(self, cfg=None):
        self.cfg = cfg or Config()
        self.fitted = False

    def fit(self, blocks):
        # Inference/sample preparation does not need sklearn's resident memory.
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        arrays = [local_features(w, self.cfg) for _, w in blocks]
        if not arrays:
            raise ValueError("No train blocks")
        dc, zl, cond, absolute = [
            np.concatenate([a[k][self.cfg.start_minute-1::5] for a in arrays])
            for k in range(4)]
        good = np.isfinite(np.column_stack([dc, zl, cond, absolute])).all(axis=1)
        dc, zl, cond, absolute = [a[good] for a in (dc, zl, cond, absolute)]
        if len(dc) < 10:
            raise ValueError("Insufficient train rows for local/global regressions")
        self.lmean, self.lscale, self.lcoef, self.lintercept = [], [], [], []
        pred = np.empty_like(zl)
        for j in range(6):
            model = make_pipeline(StandardScaler(), Ridge(alpha=10.))
            model.fit(dc, zl[:, j])
            sc, reg = model.steps[0][1], model.steps[1][1]
            self.lmean.append(sc.mean_)
            self.lscale.append(sc.scale_)
            self.lcoef.append(reg.coef_)
            self.lintercept.append(reg.intercept_)
            pred[:, j] = model.predict(dc)
        self.lmean, self.lscale, self.lcoef, self.lintercept = [
            np.asarray(a) for a in (self.lmean, self.lscale, self.lcoef, self.lintercept)]
        self.lcenter, self.lmad = robust(zl-pred)
        global_model = make_pipeline(StandardScaler(), Ridge(alpha=10.))
        global_model.fit(cond, absolute)
        sc, reg = global_model.steps[0][1], global_model.steps[1][1]
        self.gmean, self.gscale = sc.mean_, sc.scale_
        self.gcoef, self.gintercept = reg.coef_, reg.intercept_
        self.gcenter, self.gmad = robust(absolute-global_model.predict(cond))
        self.fitted = True
        return self

    def transform(self, w):
        if not self.fitted:
            raise RuntimeError("Fit or load local branch first")
        n = len(w)
        groups = np.full((n, 5), np.nan)
        taus = np.full_like(groups, np.nan)
        if n >= self.cfg.baseline_rows:
            dc, zl, cond, absolute = local_features(w, self.cfg)
            lp = np.column_stack([
                ((dc-self.lmean[j])/self.lscale[j])@self.lcoef[j]+self.lintercept[j]
                for j in range(6)])
            gp = ((cond-self.gmean)/self.gscale)@self.gcoef.T+self.gintercept
            local = (zl-lp-self.lcenter)/self.lmad
            global_ = (absolute-gp-self.gcenter)/self.gmad
            # Explicit dual-base fusion: max per channel, then EWMA and group mean.
            residual = np.maximum(local, global_)
            sm = pd.DataFrame(residual).ewm(alpha=.2, adjust=False, min_periods=5).mean().to_numpy()
            groups = np.column_stack([sm[:, ids].mean(axis=1) for ids in GROUPS.values()])
            taus = np.column_stack([tau_series(groups[:, i]) for i in range(5)])
        groups[:self.cfg.start_minute-1] = np.nan
        taus[:self.cfg.start_minute-1] = np.nan
        finite = np.isfinite(groups).all(axis=1)
        maximum = np.full(n, np.nan)
        maximum[finite] = groups[finite].max(axis=1)
        idx = np.full(n, -1, dtype=int)
        idx[finite] = groups[finite].argmax(axis=1)
        duration = np.zeros(n, dtype=float)
        for i in range(n):
            if idx[i] >= 0 and maximum[i] > 0:
                duration[i] = duration[i-1]+1 if i and idx[i] == idx[i-1] else 1.
        return {"group_residuals": groups, "group_taus": taus,
                "max_group_raw": maximum,
                "max_group_score": held(maximum, self.cfg.warning_local_hold),
                "top_group_idx": idx, "top_group_duration": duration}

    def save(self, path):
        if not self.fitted:
            raise RuntimeError("Nothing fitted")
        keys = ["lmean", "lscale", "lcoef", "lintercept", "lcenter", "lmad",
                "gmean", "gscale", "gcoef", "gintercept", "gcenter", "gmad"]
        np.savez(path, **{k: getattr(self, k) for k in keys},
                 baseline_rows=self.cfg.baseline_rows, start_minute=self.cfg.start_minute,
                 warning_local_hold=self.cfg.warning_local_hold)

    @classmethod
    def load(cls, path, cfg=None):
        with np.load(path, allow_pickle=False) as z:
            cfg = cfg or Config()
            for key in ("baseline_rows", "start_minute", "warning_local_hold"):
                if getattr(cfg, key) != int(z[key]):
                    raise ValueError(f"Saved local config mismatch: {key}")
            obj = cls(cfg)
            for key in z.files:
                if key not in ("baseline_rows", "start_minute", "warning_local_hold"):
                    setattr(obj, key, z[key].copy())
        obj.fitted = True
        return obj
