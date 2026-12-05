"""Group-aware variable-history network; importing never trains anything."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence
try:
    from .config import CH, COND, FLOOR, Config
    from .local_branch import tau_series
except ImportError:
    from config import CH, COND, FLOOR, Config
    from local_branch import tau_series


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


class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, nin, hidden=48, dilation=1):
        super().__init__()
        self.left = 2*dilation
        self.depth = nn.Conv1d(nin, nin, 3, dilation=dilation, groups=nin)
        self.point = nn.Conv1d(nin, hidden, 1)
        self.dropout = nn.Dropout(.1)

    def forward(self, x, mask):
        x = self.point(self.depth(F.pad(x, (self.left, 0))))
        return self.dropout(F.relu(x))*mask


class SEBlock1d(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.gate = nn.Sequential(nn.Linear(48, 12), nn.ReLU(),
                                  nn.Linear(12, 48), nn.Sigmoid())

    def forward(self, x, mask):
        # Correct the average for zero padding, so padded positions do not vote.
        avg = self.pool(x*mask).squeeze(-1)*x.shape[-1]/mask.sum(-1).clamp_min(1)
        return x*self.gate(avg).unsqueeze(-1)*mask


class GroupAwareNet5(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = DepthwiseSeparableConv1d(26, dilation=1)
        self.conv2 = DepthwiseSeparableConv1d(48, dilation=2)
        self.se = SEBlock1d()
        self.gru = nn.GRU(48, 48, batch_first=True)
        self.head_score = nn.Sequential(nn.Linear(48, 24), nn.ReLU(), nn.Linear(24, 1))
        self.head_group = nn.Linear(48, 5)

    def forward(self, x, lengths):
        if x.ndim != 3 or x.shape[-1] != 26:
            raise ValueError("Expected B,T,26")
        lengths = torch.as_tensor(lengths, dtype=torch.long, device=x.device)
        if lengths.shape != (len(x),) or (lengths < 1).any() or (lengths > x.shape[1]).any():
            raise ValueError("Invalid valid-history lengths")
        t = x.shape[1]
        mask = (torch.arange(t, device=x.device)[None, :] >= t-lengths[:, None]).to(x.dtype)[:, None, :]
        h = self.conv1(x.transpose(1, 2)*mask, mask)
        h = self.se(self.conv2(h, mask), mask).transpose(1, 2)
        # Left-padding -> valid prefix for packed GRU. Padding cannot become history.
        idx = (torch.arange(t, device=x.device)[None, :]+t-lengths[:, None]).clamp(max=t-1)
        valid = torch.gather(h, 1, idx[:, :, None].expand(-1, -1, 48))
        packed = pack_padded_sequence(valid, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.head_score(hidden[-1]).squeeze(-1), self.head_group(hidden[-1])

    @torch.inference_mode()
    def infer(self, w, local, cfg=None, batch_size=128):
        cfg = cfg or Config()
        self.eval()
        f = features26(w, local, cfg)
        endpoints = np.arange(cfg.start_minute, len(w)+1)
        score = np.full(len(w), np.nan)
        group = np.full(len(w), -1, dtype=int)
        ratio = np.zeros(len(w), dtype=float)
        for start in range(0, len(endpoints), batch_size):
            es = endpoints[start:start+batch_size]
            lengths = np.minimum(cfg.nn_max_window, es-cfg.baseline_rows)
            x = np.stack([padded_history(f, int(e), int(l), cfg) for e, l in zip(es, lengths)])
            logits, groups = self(torch.from_numpy(x), torch.from_numpy(lengths))
            score[es-1] = logits.cpu().numpy()
            group[es-1] = groups.argmax(-1).cpu().numpy()
            ratio[es-1] = lengths/cfg.nn_max_window
        return {"nn_score": score, "nn_group_idx": group, "nn_history_ratio": ratio}
