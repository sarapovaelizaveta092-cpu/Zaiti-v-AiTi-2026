"""Export GroupAwareNet5 and the meta judge to ONNX, then verify against the NumPy backend.

Needs (only on the engineering PC, not on the plant PC):  pip install torch onnx onnxruntime
python tools/export_onnx.py --model-dir models/v5

The network is exported for a FULL history (T = 180, no padding), which is what the
streaming engine always has after warm-up (block_minutes >= 310). Packed sequences
(pack_padded_sequence) are not exportable; with a full window they are not needed and
the result is identical. Partial histories during warm-up use the NumPy backend.
Writes net.onnx, judge.onnx and onnx_manifest.json (SHA-256 + max deviations).
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402
from service.ptload import load_state_dict  # noqa: E402
from service.backends import NumpyNet, NumpyJudge, OnnxNet, OnnxJudge  # noqa: E402


class DWConv(nn.Module):
    def __init__(self, nin, hidden=48, dilation=1):
        super().__init__()
        self.left = 2*dilation
        self.depth = nn.Conv1d(nin, nin, 3, dilation=dilation, groups=nin)
        self.point = nn.Conv1d(nin, hidden, 1)

    def forward(self, x):
        return F.relu(self.point(self.depth(F.pad(x, (self.left, 0)))))


class SE(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(48, 12), nn.ReLU(), nn.Linear(12, 48), nn.Sigmoid())

    def forward(self, x):
        return x*self.gate(x.mean(-1)).unsqueeze(-1)


class NetFull(nn.Module):
    """Same parameter names as GroupAwareNet5; forward for an all-valid window."""

    def __init__(self):
        super().__init__()
        self.conv1, self.conv2, self.se = DWConv(26, dilation=1), DWConv(48, dilation=2), SE()
        self.gru = nn.GRU(48, 48, batch_first=True)
        self.head_score = nn.Sequential(nn.Linear(48, 24), nn.ReLU(), nn.Linear(24, 1))
        self.head_group = nn.Linear(48, 5)

    def forward(self, x):
        h = self.se(self.conv2(self.conv1(x.transpose(1, 2)))).transpose(1, 2)
        _, hidden = self.gru(h)
        return self.head_score(hidden[-1]), self.head_group(hidden[-1])


class JudgeOnnx(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(9))
        self.register_buffer("scale", torch.ones(9))
        self.register_buffer("scaler_fitted", torch.tensor(False))
        self.gru = nn.GRU(9, 16, batch_first=True)
        self.head = nn.Sequential(nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 1))

    def forward(self, x):
        _, hidden = self.gru((x-self.center)/self.scale)
        return self.head(hidden[-1])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="models/v5")
    p.add_argument("--opset", type=int, default=17)
    a = p.parse_args()
    d = Path(a.model_dir)
    policy = json.loads(sorted(d.glob("frozen_policy_v*.json"))[-1].read_text(encoding="utf-8"))
    net_file = next(n for n in policy["artifacts"] if n.startswith("net"))
    judge_file = next(n for n in policy["artifacts"] if n.startswith("judge"))
    window = int(policy["config"].get("nn_max_window", 180))
    jwin = int(policy["config"].get("judge_window", 60))
    net, judge = NetFull().eval(), JudgeOnnx().eval()
    net.load_state_dict({k: torch.from_numpy(np.asarray(v)) for k, v in load_state_dict(d/net_file).items()})
    judge.load_state_dict({k: torch.from_numpy(np.asarray(v)) for k, v in load_state_dict(d/judge_file).items()})
    def export(model, example, path, outputs):
        kwargs = dict(input_names=["x"], output_names=outputs, dynamic_axes={"x": {0: "batch"}},
                      opset_version=a.opset)
        try:  # torch >= 2.5: force the classic TorchScript exporter
            torch.onnx.export(model, example, path, dynamo=False, **kwargs)
        except TypeError:  # older torch has no `dynamo` argument
            torch.onnx.export(model, example, path, **kwargs)
    export(net, torch.zeros(2, window, 26), d/"net.onnx", ["score", "group"])
    export(judge, torch.zeros(2, jwin, 9), d/"judge.onnx", ["score"])
    rng = np.random.default_rng(0)
    x = rng.normal(0, .5, (64, window, 26)).astype(np.float32)
    xj = rng.normal(0, 1., (64, jwin, 9)).astype(np.float32)
    ref_s, ref_g = NumpyNet(load_state_dict(d/net_file))(x, np.full(64, window))
    on_s, on_g = OnnxNet(d/"net.onnx")(x, np.full(64, window))
    with torch.inference_mode():
        t_s = net(torch.from_numpy(x))[0].numpy().reshape(-1)
    ref_j = NumpyJudge(load_state_dict(d/judge_file))(xj)
    on_j = OnnxJudge(d/"judge.onnx")(xj)
    report = {"net.onnx": sha(d/"net.onnx"), "judge.onnx": sha(d/"judge.onnx"),
              "source_net": net_file, "source_judge": judge_file, "opset": a.opset,
              "max_abs_diff_net_onnx_vs_numpy": float(np.abs(on_s-ref_s).max()),
              "max_abs_diff_net_group_onnx_vs_numpy": float(np.abs(on_g-ref_g).max()),
              "max_abs_diff_net_torch_vs_numpy": float(np.abs(t_s-ref_s).max()),
              "max_abs_diff_judge_onnx_vs_numpy": float(np.abs(on_j-ref_j).max())}
    (d/"onnx_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    worst = max(v for k, v in report.items() if k.startswith("max_abs"))
    if worst > 1e-3:
        raise SystemExit(f"ONNX deviates from NumPy by {worst:.2e}: do not deploy")
    print("OK: ONNX equals NumPy backend. Set model.backend: onnx in service.yaml")


if __name__ == "__main__":
    main()
