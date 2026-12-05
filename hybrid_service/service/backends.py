"""Inference backends for GroupAwareNet5 and the meta judge.

numpy : pure NumPy re-implementation of the PyTorch forward pass (eval mode).
        Zero ML dependencies; verified against saved v5 PyTorch outputs.
onnx  : ONNX Runtime with models produced by tools/export_onnx.py.
Both return identical shapes; `NetRunner` / `JudgeRunner` hide the difference.
"""
from pathlib import Path
import numpy as np
from .core.features import features26, padded_history
from .core.local_branch import held


def _sigmoid(x):
    return 1./(1.+np.exp(-x))


def _gru(x, active, w_ih, w_hh, b_ih, b_hh):
    """PyTorch GRU (gate order r, z, n). active[b,t]=False keeps h (left padding)."""
    batch, steps, _ = x.shape
    hidden = w_hh.shape[1]
    h = np.zeros((batch, hidden), dtype=np.float32)
    gi_all = x@w_ih.T+b_ih
    for t in range(steps):
        gi = gi_all[:, t]
        gh = h@w_hh.T+b_hh
        r = _sigmoid(gi[:, :hidden]+gh[:, :hidden])
        z = _sigmoid(gi[:, hidden:2*hidden]+gh[:, hidden:2*hidden])
        n = np.tanh(gi[:, 2*hidden:]+r*gh[:, 2*hidden:])
        new = (1.-z)*n+z*h
        h = np.where(active[:, t:t+1], new, h) if active is not None else new
    return h


class NumpyNet:
    def __init__(self, state):
        self.s = {k: np.asarray(v, dtype=np.float32) for k, v in state.items()}

    def _conv(self, x, mask, prefix, dilation):
        s = self.s
        left = 2*dilation
        xp = np.pad(x, ((0, 0), (0, 0), (left, 0)))
        dw, db = s[prefix+".depth.weight"][:, 0, :], s[prefix+".depth.bias"]
        steps = x.shape[-1]
        y = sum(dw[None, :, k, None]*xp[:, :, k*dilation:k*dilation+steps] for k in range(3))
        y = y+db[None, :, None]
        y = np.einsum("hc,bct->bht", s[prefix+".point.weight"][:, :, 0], y) + \
            s[prefix+".point.bias"][None, :, None]
        return np.maximum(y, 0.)*mask

    def __call__(self, x, lengths):
        x = np.asarray(x, dtype=np.float32)
        lengths = np.asarray(lengths)
        steps = x.shape[1]
        valid = np.arange(steps)[None, :] >= steps-lengths[:, None]
        mask = valid.astype(np.float32)[:, None, :]
        h = self._conv(x.transpose(0, 2, 1)*mask, mask, "conv1", 1)
        h = self._conv(h, mask, "conv2", 2)
        s = self.s
        avg = (h*mask).mean(-1)*steps/np.maximum(mask.sum(-1), 1.)
        gate = np.maximum(avg@s["se.gate.0.weight"].T+s["se.gate.0.bias"], 0.)
        gate = _sigmoid(gate@s["se.gate.2.weight"].T+s["se.gate.2.bias"])
        h = (h*gate[:, :, None]*mask).transpose(0, 2, 1)
        last = _gru(h, valid, s["gru.weight_ih_l0"], s["gru.weight_hh_l0"],
                    s["gru.bias_ih_l0"], s["gru.bias_hh_l0"])
        z = np.maximum(last@s["head_score.0.weight"].T+s["head_score.0.bias"], 0.)
        score = (z@s["head_score.2.weight"].T+s["head_score.2.bias"])[:, 0]
        group = last@s["head_group.weight"].T+s["head_group.bias"]
        return score, group


class NumpyJudge:
    def __init__(self, state):
        if not bool(np.asarray(state.get("scaler_fitted", True))):
            raise ValueError("Judge scaler was never fitted")
        self.s = {k: np.asarray(v, dtype=np.float32) for k, v in state.items()
                  if k != "scaler_fitted"}

    def __call__(self, windows):
        s = self.s
        x = (np.asarray(windows, dtype=np.float32)-s["center"])/s["scale"]
        last = _gru(x, None, s["gru.weight_ih_l0"], s["gru.weight_hh_l0"],
                    s["gru.bias_ih_l0"], s["gru.bias_hh_l0"])
        z = np.maximum(last@s["head.0.weight"].T+s["head.0.bias"], 0.)
        return (z@s["head.2.weight"].T+s["head.2.bias"])[:, 0]


class OnnxNet:
    """Exported with a FULL history (T = nn_max_window, no padding): streaming always has it."""

    def __init__(self, path, threads=1):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def __call__(self, x, lengths):
        lengths = np.asarray(lengths)
        if not (lengths == x.shape[1]).all():
            raise ValueError("ONNX net needs full history; use the numpy backend for warm-up")
        score, group = self.session.run(None, {"x": np.asarray(x, dtype=np.float32)})
        return score.reshape(-1), group


class OnnxJudge:
    def __init__(self, path, threads=1):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def __call__(self, windows):
        return self.session.run(None, {"x": np.asarray(windows, dtype=np.float32)})[0].reshape(-1)


class NetRunner:
    """Applies the network at chosen endpoints; numpy fallback covers partial histories."""

    def __init__(self, primary, fallback=None):
        self.primary, self.fallback = primary, fallback or primary

    def infer(self, w, local, cfg, endpoints=None, batch_size=128):
        f = features26(w, local, cfg)
        n = len(w)
        if endpoints is None:
            endpoints = np.arange(cfg.start_minute, n+1)
        endpoints = np.asarray([e for e in endpoints if cfg.start_minute <= e <= n])
        score = np.full(n, np.nan)
        group = np.full(n, -1, dtype=int)
        ratio = np.zeros(n, dtype=float)
        for start in range(0, len(endpoints), batch_size):
            es = endpoints[start:start+batch_size]
            lengths = np.minimum(cfg.nn_max_window, es-cfg.baseline_rows)
            x = np.stack([padded_history(f, int(e), int(l), cfg) for e, l in zip(es, lengths)])
            full = lengths == cfg.nn_max_window
            logits = np.empty(len(es))
            groups = np.empty((len(es), 5))
            for model, sel in ((self.primary, full), (self.fallback, ~full)):
                if sel.any():
                    logits[sel], groups[sel] = model(x[sel], lengths[sel])
            score[es-1] = logits
            group[es-1] = groups.argmax(-1)
            ratio[es-1] = lengths/cfg.nn_max_window
        return {"nn_score": score, "nn_group_idx": group, "nn_history_ratio": ratio}


class JudgeRunner:
    def __init__(self, model):
        self.model = model

    def infer(self, raw, cfg, endpoints=None, batch_size=128):
        """Same as CalibratedMetaJudge.infer; optional endpoints limit work to the tail."""
        scores = np.full(len(raw), np.nan)
        candidates = range(cfg.judge_window, len(raw)+1) if endpoints is None else \
            [e for e in endpoints if e >= cfg.judge_window]
        es_all = [e for e in candidates if np.isfinite(raw[e-cfg.judge_window:e]).all()]
        for start in range(0, len(es_all), batch_size):
            es = es_all[start:start+batch_size]
            windows = np.stack([raw[e-cfg.judge_window:e] for e in es]).astype(np.float32)
            scores[np.asarray(es)-1] = self.model(windows)
        return held(scores, cfg.judge_hold)


def make_runners(model_dir, net_file, judge_file, backend="numpy", threads=1):
    from .ptload import load_state_dict
    model_dir = Path(model_dir)
    numpy_net = NumpyNet(load_state_dict(model_dir/net_file))
    numpy_judge = NumpyJudge(load_state_dict(model_dir/judge_file))
    if backend == "numpy":
        return NetRunner(numpy_net), JudgeRunner(numpy_judge)
    if backend == "onnx":
        net_onnx, judge_onnx = model_dir/"net.onnx", model_dir/"judge.onnx"
        if not (net_onnx.exists() and judge_onnx.exists()):
            raise FileNotFoundError("net.onnx/judge.onnx not found: run tools/export_onnx.py first")
        return NetRunner(OnnxNet(net_onnx, threads), numpy_net), JudgeRunner(OnnxJudge(judge_onnx, threads))
    raise ValueError(f"Unknown backend {backend}")
