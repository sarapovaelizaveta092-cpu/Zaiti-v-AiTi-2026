"""USER ENTRYPOINT. Nothing trains unless main() is explicitly invoked."""
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataclasses import asdict
import gc
import os
import numpy as np
import pandas as pd
import torch
from torch import nn
from src.config import from_args, arguments, write_json, sha, vendor_hashes
from src.data_quality import read_data, split_raw, make_blocks, assert_disjoint_blocks
from src.local_branch import LocalResidualBranch
from src.neural_branch import GroupAwareNet5, features26, padded_history
from src.synthetic_faults import cases_for_blocks
from src.meta_judge import CalibratedMetaJudge, meta_features


def folds3(blocks, seed):
    if len(blocks) < 3:
        raise ValueError("Need at least 3 complete train blocks")
    order = np.random.default_rng(seed).permutation(len(blocks))
    for val_idx in np.array_split(order, 3):
        val_set = set(map(int, val_idx))
        fit = [b for i, b in enumerate(blocks) if i not in val_set]
        val = [b for i, b in enumerate(blocks) if i in val_set]
        assert not ({bid for bid, _ in fit} & {bid for bid, _ in val})
        yield fit, val


def sample_neural(cases, local, cfg, seed):
    rng = np.random.default_rng(seed)
    xs, lengths, ys, groups = [], [], [], []
    for case in cases:
        w = case["data"]
        f = features26(w, local.transform(w), cfg)
        possible = np.arange(cfg.start_minute, len(w)+1)
        abnormal = possible[case["y"][possible-1] > .05]
        for k in range(cfg.samples_per_case):
            pool = abnormal if k % 2 and len(abnormal) else possible
            e = int(rng.choice(pool))
            length = int(rng.integers(cfg.nn_min_window,
                                      min(cfg.nn_max_window, e-cfg.baseline_rows)+1))
            xs.append(padded_history(f, e, length, cfg))
            lengths.append(length)
            ys.append(case["y"][e-1])
            groups.append(case["group"][e-1])
    return (torch.from_numpy(np.stack(xs)), torch.tensor(lengths, dtype=torch.long),
            torch.tensor(ys, dtype=torch.float32), torch.tensor(groups, dtype=torch.long))


def effective_batch_loss(score, where, targets, groups, total_rows, total_anomalies):
    loss = nn.functional.binary_cross_entropy_with_logits(
        score, targets, reduction="sum")/total_rows
    mask = groups != -100
    if mask.any():
        loss = loss+.3*nn.functional.cross_entropy(
            where[mask], groups[mask], reduction="sum")/total_anomalies
    return loss


def fit_network(cases, local, cfg, seed):
    torch.manual_seed(seed)
    net = GroupAwareNet5()
    x, lengths, y, group = sample_neural(cases, local, cfg, seed)
    # The tensors contain everything needed below; release synthetic DataFrames.
    del cases
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL(None).malloc_trim(0)
    except (AttributeError, OSError):
        pass
    opt = torch.optim.Adam(net.parameters(), lr=cfg.learning_rate, weight_decay=1e-4)
    records = []
    micro = min(cfg.batch_size, int(os.getenv("V5_MICROBATCH_SIZE", str(cfg.batch_size))))
    if micro < 1:
        raise ValueError("V5_MICROBATCH_SIZE must be positive")
    checkpoint = os.getenv("V5_CHECKPOINT_PATH")
    start_epoch = 0
    if checkpoint and Path(checkpoint).exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["run_signature"] != [seed, len(x), cfg.batch_size, micro, cfg.nn_epochs]:
            raise ValueError("Checkpoint parameters differ")
        net.load_state_dict(saved["net"])
        opt.load_state_dict(saved["optimizer"])
        records, start_epoch = saved["records"], saved["completed_epochs"]
        torch.set_rng_state(saved["rng"])
        print("RESUMED epochs", start_epoch, "seed", seed, flush=True)
    for epoch in range(start_epoch, cfg.nn_epochs):
        net.train()
        total = 0.
        for idx in torch.randperm(len(x)).split(cfg.batch_size):
            opt.zero_grad(set_to_none=True)
            anomaly_count = int((group[idx] != -100).sum())
            batch_loss = 0.
            for sub in idx.split(micro):
                score, where = net(x[sub], lengths[sub])
                # Same effective-batch objective, including anomaly-only CE.
                loss = effective_batch_loss(score, where, y[sub], group[sub],
                                            len(idx), anomaly_count)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite NN loss")
                loss.backward()
                batch_loss += float(loss.detach())
            nn.utils.clip_grad_norm_(net.parameters(), 5.)
            opt.step()
            total += batch_loss*len(idx)
        records.append({"epoch": epoch+1, "loss": total/len(x), "windows": len(x)})
        print("NN", seed, epoch+1, records[-1], flush=True)
        if checkpoint:
            target = Path(checkpoint)
            temp = target.with_suffix(".tmp")
            torch.save({"net": net.state_dict(), "optimizer": opt.state_dict(),
                        "rng": torch.get_rng_state(), "records": records,
                        "completed_epochs": epoch+1,
                        "run_signature": [seed, len(x), cfg.batch_size, micro, cfg.nn_epochs]}, temp)
            temp.replace(target)
    return net.eval(), records


def collect_oof(cases, local, net, cfg, fold):
    records = []
    for case in cases:
        local_out = local.transform(case["data"])
        nn_out = net.infer(case["data"], local_out, cfg, cfg.batch_size)
        records.append({"case": case["case"], "block": case["block"], "kind": case["kind"],
                        "fold": fold, "raw": meta_features(local_out, nn_out),
                        "y": case["y"], "local_held": local_out["max_group_score"],
                        "nn_score": nn_out["nn_score"]})
    return records


def fit_judge(oof, cfg):
    torch.manual_seed(cfg.seed+99)
    judge = CalibratedMetaJudge()
    judge.fit_scaler([r["raw"] for r in oof if r["kind"] == 0])
    rng = np.random.default_rng(cfg.seed+99)
    xs, targets = [], []
    for r in oof:
        raw = r["raw"]
        endpoints = np.array([e for e in range(cfg.judge_window, len(raw)+1)
                              if np.isfinite(raw[e-cfg.judge_window:e]).all()])
        if not len(endpoints):
            continue
        abnormal = endpoints[r["y"][endpoints-1] > .05]
        for k in range(cfg.samples_per_case):
            pool = abnormal if k % 2 and len(abnormal) else endpoints
            e = int(rng.choice(pool))
            xs.append(raw[e-cfg.judge_window:e])
            targets.append(r["y"][e-1])
    if not xs:
        raise ValueError("No finite OOF judge windows")
    x, y = torch.from_numpy(np.stack(xs)), torch.tensor(targets, dtype=torch.float32)
    opt = torch.optim.Adam(judge.parameters(), lr=cfg.learning_rate, weight_decay=1e-4)
    logs = []
    for epoch in range(cfg.judge_epochs):
        judge.train()
        total = 0.
        for idx in torch.randperm(len(x)).split(cfg.batch_size):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(judge(x[idx]), y[idx])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite judge loss")
            loss.backward()
            nn.utils.clip_grad_norm_(judge.parameters(), 5.)
            opt.step()
            total += float(loss.detach())*len(idx)
        logs.append({"epoch": epoch+1, "loss": total/len(x), "windows": len(x)})
        print("JUDGE", epoch+1, logs[-1], flush=True)
    return judge.eval(), logs


def main():
    cfg = from_args(arguments("Train Hybrid v5. No KS file participates in fitting."))
    out = Path(cfg.output_dir)
    if any((out/f).exists() for f in ("net5.pt", "judge5.pt", "training_manifest.json")):
        raise FileExistsError("Choose a new --output to preserve previous training")
    out.mkdir(parents=True, exist_ok=True)
    cfg.validate()
    torch.set_num_threads(cfg.torch_threads)
    torch.use_deterministic_algorithms(True)
    write_json(out/"training_config.json", asdict(cfg))
    vendor_before = vendor_hashes(cfg.vendor_dir)
    data = read_data(cfg.normal_path)
    raw = split_raw(data, cfg)
    parts, manifests, audits = {}, [], []
    for name, d in raw.items():
        parts[name], m, a = make_blocks(d, cfg, name)
        manifests.extend(m)
        audits.append(a)
        if not parts[name]:
            raise ValueError(f"No complete blocks: {name}")
    assert_disjoint_blocks(parts)
    pd.DataFrame(manifests).to_csv(out/"block_manifest.csv", index=False)
    write_json(out/"split_audit.json", audits)
    oof, fold_audit, all_logs = [], [], []
    for fold, (fit, val) in enumerate(folds3(parts["train"], cfg.seed)):
        folder = out/f"fold_{fold}"
        folder.mkdir(exist_ok=True)
        # BOTH local/global regressions are fitted without the held-out blocks.
        local = LocalResidualBranch(cfg).fit(fit)
        local.save(folder/"local_branch.npz")
        net, logs = fit_network(cases_for_blocks(fit, cfg.seed+fold), local, cfg, cfg.seed+fold)
        torch.save(net.state_dict(), folder/"net5.pt")
        val_cases = cases_for_blocks(val, cfg.seed+1000+fold)
        oof.extend(collect_oof(val_cases, local, net, cfg, fold))
        fold_audit.append({"fold": fold, "fit_blocks": [k for k, _ in fit],
                           "oof_blocks": [k for k, _ in val],
                           "local_and_network_refit": True})
        all_logs.extend(dict(stage=f"fold{fold}", **r) for r in logs)
    got = [r["block"] for r in oof if r["kind"] == 0]
    assert len(got) == len(set(got)) == len(parts["train"])
    np.savez_compressed(out/"oof_features.npz",
        raw=np.stack([r["raw"] for r in oof]), y=np.stack([r["y"] for r in oof]),
        local_held=np.stack([r["local_held"] for r in oof]),
        nn_score=np.stack([r["nn_score"] for r in oof]),
        fold=np.array([r["fold"] for r in oof]),
        block=np.array([r["block"] for r in oof], dtype=str),
        kind=np.array([r["kind"] for r in oof]))
    judge, logs = fit_judge(oof, cfg)
    all_logs.extend(dict(stage="judge", **r) for r in logs)
    torch.save(judge.state_dict(), out/"judge5.pt")
    final_local = LocalResidualBranch(cfg).fit(parts["train"])
    final_local.save(out/"local_branch.npz")
    final_net, logs = fit_network(cases_for_blocks(parts["train"], cfg.seed+5000),
                                   final_local, cfg, cfg.seed+5000)
    torch.save(final_net.state_dict(), out/"net5.pt")
    all_logs.extend(dict(stage="final_net", **r) for r in logs)
    pd.DataFrame(all_logs).to_csv(out/"training_loss.csv", index=False)
    if vendor_hashes(cfg.vendor_dir) != vendor_before:
        raise RuntimeError("vendor changed during training")
    manifest = {"config": asdict(cfg), "normal_sha256": sha(cfg.normal_path),
                "vendor": vendor_before, "folds": fold_audit,
                "train_blocks": len(parts["train"]), "KS_files_read_for_training": False,
                "meta_normalization_source": "OOF train background only, stored in judge state_dict",
                "artifacts": {f: sha(out/f) for f in ("local_branch.npz", "net5.pt", "judge5.pt")},
                "limitations": [
                    "Background health is assumed, not confirmed.",
                    "Targets are synthetic severity and injected group, not real mechanical diagnosis.",
                    "All-support growth localization is a deterministic dominant/tied-first synthetic group.",
                    "Block CV is not independent-unit CV when unit identifiers are unknown.",
                    "Final refit and OOF output distributions may differ; calibration remains essential.",
                    "Background train may be chronologically later than March and known KS episodes."]}
    write_json(out/"training_manifest.json", manifest)
    print("Training finished. Run calibrate_and_eval.py explicitly next.")


if __name__ == "__main__":
    main()
