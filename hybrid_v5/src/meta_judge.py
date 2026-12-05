"""OOF-trained judge, train-only IQR buffers, strictly judge-only high alarm."""
import numpy as np
import torch
from torch import nn
try:
    from .config import Config
    from .local_branch import held
except ImportError:
    from config import Config
    from local_branch import held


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


class CalibratedMetaJudge(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(9))
        self.register_buffer("scale", torch.ones(9))
        self.register_buffer("scaler_fitted", torch.tensor(False))
        self.gru = nn.GRU(9, 16, batch_first=True)
        self.head = nn.Sequential(nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 1))

    def fit_scaler(self, normal_oof_features):
        x = np.concatenate(normal_oof_features)
        x = x[np.isfinite(x).all(axis=1)]
        if not len(x):
            raise ValueError("No OOF background rows for meta scaling")
        center, scale = np.zeros(9), np.ones(9)
        ids = [0, 1, 2, 4, 8]
        center[ids] = np.median(x[:, ids], axis=0)
        scale[ids] = np.maximum(np.quantile(x[:, ids], .75, axis=0) -
                                np.quantile(x[:, ids], .25, axis=0), .05)
        self.center.copy_(torch.tensor(center, dtype=torch.float32))
        self.scale.copy_(torch.tensor(scale, dtype=torch.float32))
        self.scaler_fitted.fill_(True)
        return self

    def forward(self, x):
        if not bool(self.scaler_fitted):
            raise RuntimeError("Judge scaler must be fitted on OOF train background")
        if x.ndim != 3 or x.shape[-1] != 9:
            raise ValueError("Expected B,T,9")
        _, hidden = self.gru((x-self.center)/self.scale)
        return self.head(hidden[-1]).squeeze(-1)

    @torch.inference_mode()
    def infer(self, raw, cfg=None, batch_size=128):
        cfg = cfg or Config()
        self.eval()
        scores = np.full(len(raw), np.nan)
        endpoints = [e for e in range(cfg.judge_window, len(raw)+1)
                     if np.isfinite(raw[e-cfg.judge_window:e]).all()]
        for start in range(0, len(endpoints), batch_size):
            es = endpoints[start:start+batch_size]
            windows = np.stack([raw[e-cfg.judge_window:e] for e in es]).astype(np.float32)
            scores[np.asarray(es)-1] = self(torch.from_numpy(windows)).cpu().numpy()
        return held(scores, cfg.judge_hold)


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
