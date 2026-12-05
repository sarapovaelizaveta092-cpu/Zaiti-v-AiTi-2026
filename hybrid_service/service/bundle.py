"""A deployable model bundle: weights + frozen policy, checked by SHA-256 before use.

Accepts a v5 or v6 output folder as is (local_branch.npz, net5/6.pt, judge5/6.pt,
frozen_policy_v5/6.json) plus optional net.onnx/judge.onnx from tools/export_onnx.py.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from .core.constants import ModelConfig, GROUP_NAMES
from .core.local_branch import LocalResidualBranch
from .core.features import meta_features, cascade
from .backends import make_runners


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ModelBundle:
    def __init__(self, model_dir, backend="numpy", threads=1, verify=True,
                 use_streaming_thresholds=True):
        self.dir = Path(model_dir)
        policies = sorted(self.dir.glob("frozen_policy_v*.json"))
        if not policies:
            raise FileNotFoundError(f"No frozen_policy_v*.json in {self.dir}")
        self.policy_path = policies[-1]
        self.policy = json.loads(self.policy_path.read_text(encoding="utf-8"))
        digest_file = self.policy_path.with_suffix(".sha256")
        if verify and digest_file.exists() and \
                digest_file.read_text().strip() != sha256(self.policy_path):
            raise ValueError("Frozen policy SHA-256 mismatch")
        artifacts = self.policy["artifacts"]
        if verify:
            for name, digest in artifacts.items():
                if sha256(self.dir/name) != digest:
                    raise ValueError(f"Model file changed since freeze: {name}")
        self.cfg = ModelConfig.from_policy(self.policy["config"])
        self.thresholds = {k: float(v) for k, v in self.policy["thresholds"].items()}
        self.envelope = self.policy.get("regime_envelope")
        net_file = next(n for n in artifacts if n.startswith("net"))
        judge_file = next(n for n in artifacts if n.startswith("judge"))
        self.local = LocalResidualBranch.load(self.dir/"local_branch.npz", self.cfg)
        self.net, self.judge = make_runners(self.dir, net_file, judge_file, backend, threads)
        self.backend = backend
        self.threshold_source = "frozen block policy"
        self.judge_normal_median = self.policy.get("judge_normal_median")
        stream_file = self.dir/"streaming_thresholds.json"
        if use_streaming_thresholds and stream_file.exists():
            stream = json.loads(stream_file.read_text(encoding="utf-8"))
            if stream.get("policy_sha256") != sha256(self.policy_path):
                raise ValueError("streaming_thresholds.json was made for another policy")
            self.thresholds = {k: float(v) for k, v in stream["thresholds"].items()}
            self.threshold_source = f"streaming calibration {stream['calibration_period']}"
            self.judge_normal_median = stream.get("judge_normal_median", self.judge_normal_median)
        self.version = {"policy_file": self.policy_path.name,
                        "policy_sha256": sha256(self.policy_path)[:16],
                        "net": net_file, "judge": judge_file, "backend": backend,
                        "thresholds": self.threshold_source}

    def score(self, w, tail=None):
        """Score a contiguous valid block. tail=k computes the NN/judge only for the last k rows
        (exactly what is needed for them), local branch always for the whole block."""
        cfg = self.cfg
        n = len(w)
        l = self.local.transform(w)
        if tail is None:
            nn_end = None
            j_end = None
        else:
            need = tail+cfg.judge_hold-1+cfg.judge_window-1  # rows of meta needed
            nn_end = np.arange(max(cfg.start_minute, n-need+1), n+1)
            j_end = np.arange(max(cfg.judge_window, n-tail-cfg.judge_hold+2), n+1)
        nout = self.net.infer(w, l, cfg, nn_end)
        meta = meta_features(l, nout)
        j = self.judge.infer(meta, cfg, j_end)
        frame = pd.DataFrame({
            "dt": w.dt.to_numpy(), "local_score": l["max_group_score"], "judge_score": j,
            "nn_score": nout["nn_score"], "nn_group_idx": nout["nn_group_idx"],
            "nn_history_ratio": nout["nn_history_ratio"],
            "local_group_idx": l["top_group_idx"],
            "top_group_duration": l["top_group_duration"]})
        groups = pd.DataFrame(l["group_residuals"], columns=[f"group_{g}" for g in GROUP_NAMES])
        frame = pd.concat([frame, groups], axis=1)
        decision = cascade(frame.judge_score, frame.local_score, self.thresholds)
        for k, v in decision.items():
            frame[k] = v
        return frame if tail is None else frame.iloc[-tail:].reset_index(drop=True)
