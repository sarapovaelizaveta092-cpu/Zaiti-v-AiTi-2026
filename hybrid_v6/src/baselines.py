"""v6 simple baselines, evaluated with the SAME folds, hold rule and thresholds as v5/v6.

Unsupervised (fit on fit-fold kind-0 minutes only): Isolation Forest, PCA reconstruction,
optional PyOD ECOD. Supervised on synthetic targets (fit-fold cases only): LightGBM if
installed, otherwise sklearn HistGradientBoosting. Held-out fold is never seen in fitting.
"""
import importlib.util
import numpy as np
import pandas as pd
try:
    from .local_branch import held
except ImportError:
    from local_branch import held

LOCAL_META_COLUMNS = [0, 1, 2, 3, 7, 8]  # meta features WITHOUT neural-network outputs


def has(module):
    return importlib.util.find_spec(module) is not None


def case_features(oof, i, start_index):
    """Causal per-minute features for one OOF case: current + 30-min rolling mean/std."""
    base = oof["f26"][i].astype(float) if "f26" in oof else \
        oof["raw"][i][:, LOCAL_META_COLUMNS].astype(float)
    frame = pd.DataFrame(base)
    roll = frame.rolling(30, min_periods=30)
    x = np.column_stack([base, roll.mean().to_numpy(), roll.std().to_numpy()])
    x[:start_index] = np.nan
    return x


def _rows(xs, ids, cap, rng, ys=None):
    x = np.concatenate([xs[i] for i in ids])
    y = None if ys is None else np.concatenate([ys[i] for i in ids])
    ok = np.isfinite(x).all(axis=1)
    x = x[ok]
    y = None if y is None else y[ok]
    if len(x) > cap:
        pick = rng.choice(len(x), cap, replace=False)
        x = x[pick]
        y = None if y is None else y[pick]
    return x, y


def _score(model_fn, x):
    out = np.full(len(x), np.nan)
    ok = np.isfinite(x).all(axis=1)
    if ok.any():
        out[ok] = model_fn(x[ok])
    return out


def available_methods():
    methods = ["iforest", "pca", "gbm"]
    if has("pyod"):
        methods.insert(2, "ecod")
    return methods


def fit_predict_fold(method, xs, ys, kinds, fit_ids, seed):
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    normal_ids = [i for i in fit_ids if kinds[i] == 0]
    if method == "gbm":
        x, y = _rows(xs, fit_ids, 200_000, rng, ys)
        if has("lightgbm"):
            import lightgbm as lgb
            model = lgb.LGBMRegressor(n_estimators=300, learning_rate=.05, num_leaves=31,
                                      subsample=.8, subsample_freq=1, colsample_bytree=.8,
                                      random_state=seed, verbose=-1)
        else:
            from sklearn.ensemble import HistGradientBoostingRegressor
            model = HistGradientBoostingRegressor(max_iter=300, learning_rate=.05,
                                                  random_state=seed)
        model.fit(x, y)
        return model.predict
    x, _ = _rows(xs, normal_ids, 60_000, rng)
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    if method == "iforest":
        from sklearn.ensemble import IsolationForest
        model = IsolationForest(n_estimators=200, max_samples=min(4096, len(z)),
                                random_state=seed, n_jobs=1).fit(z)
        return lambda q: -model.score_samples(scaler.transform(q))
    if method == "pca":
        from sklearn.decomposition import PCA
        model = PCA(n_components=.95, random_state=seed).fit(z)
        def recon(q):
            zq = scaler.transform(q)
            return ((zq-model.inverse_transform(model.transform(zq)))**2).sum(axis=1)
        return recon
    if method == "ecod":
        from pyod.models.ecod import ECOD
        model = ECOD().fit(z)
        return lambda q: model.decision_function(scaler.transform(q))
    raise ValueError(f"Unknown method {method}")


def oof_baseline_scores(oof, cfg, methods=None):
    """Return {method: [score array per case]} computed strictly out-of-fold."""
    methods = methods or available_methods()
    n = len(oof["kind"])
    start_index = cfg.start_minute-1
    xs = [case_features(oof, i, start_index) for i in range(n)]
    ys, kinds, folds = list(oof["y"]), oof["kind"], oof["fold"]
    result = {m: [None]*n for m in methods}
    for f in sorted(set(folds.tolist())):
        fit_ids = [i for i in range(n) if folds[i] != f]
        val_ids = [i for i in range(n) if folds[i] == f]
        assert not set(fit_ids) & set(val_ids)
        for m in methods:
            predict = fit_predict_fold(m, xs, ys, kinds, fit_ids, cfg.seed+int(f))
            for i in val_ids:
                result[m][i] = held(_score(predict, xs[i]), cfg.judge_hold)
    return result
