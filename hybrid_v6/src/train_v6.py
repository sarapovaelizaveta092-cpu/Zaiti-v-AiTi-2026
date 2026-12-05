"""USER ENTRYPOINT (needs PyTorch). Nothing trains unless main() is invoked.

Changes against v5:
- validation loss/AUC on held-out synthetic cases of every fold, logged each epoch;
- cross-fitted judge: OOF judge scores for EVERY train block (needed for
  multi-month threshold calibration and honest event metrics);
- the 26 non-neural input features of every OOF case are saved (for baselines);
- microbatch/gradient accumulation is a config value (default 16), not an env hack;
- fold-level resume: rerunning the same command skips folds with fit_complete.json;
- optional MLflow tracking.
"""
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataclasses import asdict
import gc
import os
import numpy as np
import pandas as pd
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # обучение на CPU; GPU не нужен
import torch
from torch import nn
from sklearn.metrics import roc_auc_score
from src.config import from_args, arguments, write_json, sha, vendor_hashes
from src.data_quality import read_data, split_raw, make_blocks, assert_disjoint_blocks
from src.local_branch import LocalResidualBranch
from src.neural_branch import GroupAwareNet5, features26, padded_history
from src.synthetic_faults import cases_for_blocks
from src.meta_judge import CalibratedMetaJudge, meta_features
from src.tracking import Tracker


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


def sample_neural(cases, local, cfg, seed, samples_per_case):
    rng = np.random.default_rng(seed)
    xs, lengths, ys, groups = [], [], [], []
    for case in cases:
        w = case["data"]
        f = features26(w, local.transform(w), cfg)
        possible = np.arange(cfg.start_minute, len(w)+1)
        abnormal = possible[case["y"][possible-1] > .05]
        for k in range(samples_per_case):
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
            where[mask], groups[mask], reduction="sum")/max(total_anomalies, 1)
    return loss


def _auc(y, s):
    y = np.asarray(y)
    pos, neg = y > .05, y == 0
    if pos.sum() < 5 or neg.sum() < 5:
        return np.nan
    keep = pos | neg
    return float(roc_auc_score(pos[keep], np.asarray(s)[keep]))


@torch.inference_mode()
def evaluate_network(net, x, lengths, y, group, cfg):
    net.eval()
    scores, total = [], 0.
    anomalies = int((group != -100).sum())
    for idx in torch.arange(len(x)).split(cfg.batch_size):
        s, w = net(x[idx], lengths[idx])
        total += float(effective_batch_loss(s, w, y[idx], group[idx], len(x), anomalies))
        scores.append(s)
    s = torch.cat(scores).numpy()
    return {"val_loss": total, "val_auc": _auc(y.numpy(), s)}


def _release():
    gc.collect()
    import sys
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes
        ctypes.CDLL(None).malloc_trim(0)
    except (AttributeError, OSError, TypeError):
        pass


def fit_network(cases, local, cfg, seed, val_cases=None, tracker=None, stage="net",
                checkpoint=None):
    torch.manual_seed(seed)
    net = GroupAwareNet5()
    x, lengths, y, group = sample_neural(cases, local, cfg, seed, cfg.samples_per_case)
    del cases
    _release()
    val = sample_neural(val_cases, local, cfg, seed+77, cfg.val_samples_per_case) \
        if val_cases else None
    opt = torch.optim.Adam(net.parameters(), lr=cfg.learning_rate, weight_decay=1e-4)
    micro = int(os.getenv("V6_MICROBATCH_SIZE", cfg.microbatch_size))
    micro = max(1, min(cfg.batch_size, micro))
    records, start_epoch = [], 0
    signature = [seed, len(x), cfg.batch_size, micro, cfg.nn_epochs]
    if checkpoint and Path(checkpoint).exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["run_signature"] == signature:
            net.load_state_dict(saved["net"])
            opt.load_state_dict(saved["optimizer"])
            records, start_epoch = saved["records"], saved["completed_epochs"]
            torch.set_rng_state(saved["rng"])
            print("RESUMED", stage, "after epoch", start_epoch, flush=True)
    for epoch in range(start_epoch, cfg.nn_epochs):
        net.train()
        total = 0.
        for idx in torch.randperm(len(x)).split(cfg.batch_size):
            opt.zero_grad(set_to_none=True)
            anomaly_count = int((group[idx] != -100).sum())
            batch_loss = 0.
            for sub in idx.split(micro):
                score, where = net(x[sub], lengths[sub])
                loss = effective_batch_loss(score, where, y[sub], group[sub],
                                            len(idx), anomaly_count)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite NN loss")
                loss.backward()
                batch_loss += float(loss.detach())
            nn.utils.clip_grad_norm_(net.parameters(), 5.)
            opt.step()
            total += batch_loss*len(idx)
        record = {"epoch": epoch+1, "loss": total/len(x), "windows": len(x)}
        if val is not None:
            record.update(evaluate_network(net, *val, cfg))
        records.append(record)
        print("NN", stage, record, flush=True)
        if tracker:
            tracker.metrics({k: v for k, v in record.items() if k != "epoch"},
                            step=epoch+1, prefix=stage+"/")
        if checkpoint:
            target = Path(checkpoint)
            temp = target.with_suffix(".tmp")
            torch.save({"net": net.state_dict(), "optimizer": opt.state_dict(),
                        "rng": torch.get_rng_state(), "records": records,
                        "completed_epochs": epoch+1, "run_signature": signature}, temp)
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
                        "nn_score": nn_out["nn_score"],
                        "f26": features26(case["data"], local_out, cfg).astype(np.float16)})
    return records


def judge_windows(records, cfg, rng):
    xs, targets = [], []
    for r in records:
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
    return torch.from_numpy(np.stack(xs)), torch.tensor(targets, dtype=torch.float32)


def fit_judge(records, cfg, seed, val_records=None, tracker=None, stage="judge"):
    torch.manual_seed(seed)
    judge = CalibratedMetaJudge()
    judge.fit_scaler([r["raw"] for r in records if r["kind"] == 0])
    x, y = judge_windows(records, cfg, np.random.default_rng(seed))
    val = judge_windows(val_records, cfg, np.random.default_rng(seed+1)) if val_records else None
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
        record = {"epoch": epoch+1, "loss": total/len(x), "windows": len(x)}
        if val is not None:
            judge.eval()
            with torch.inference_mode():
                s = judge(val[0])
                record["val_loss"] = float(nn.functional.binary_cross_entropy_with_logits(s, val[1]))
                record["val_auc"] = _auc(val[1].numpy(), s.numpy())
        logs.append(record)
        print("JUDGE", stage, record, flush=True)
        if tracker:
            tracker.metrics({k: v for k, v in record.items() if k != "epoch"},
                            step=epoch+1, prefix=stage+"/")
    return judge.eval(), logs


def train_or_resume_fold(fold, fit, val, cfg, out, tracker):
    folder = out/f"fold_{fold}"
    folder.mkdir(exist_ok=True)
    done = folder/"fit_complete.json"
    val_cases = cases_for_blocks(val, cfg.seed+1000+fold)
    if done.exists():
        import json
        saved = json.loads(done.read_text(encoding="utf-8"))
        for name, digest in saved["artifacts"].items():
            if sha(folder/name) != digest:
                raise ValueError(f"Fold {fold} artifact changed: {name}")
        local = LocalResidualBranch.load(folder/"local_branch.npz", cfg)
        net = GroupAwareNet5()
        net.load_state_dict(torch.load(folder/"net6.pt", map_location="cpu", weights_only=True))
        logs = pd.read_csv(folder/"training_loss.csv").to_dict("records")
        print("Fold", fold, "already complete; reused", flush=True)
        return local, net.eval(), logs, val_cases
    local = LocalResidualBranch(cfg).fit(fit)  # never sees held-out blocks
    local.save(folder/"local_branch.npz")
    net, logs = fit_network(cases_for_blocks(fit, cfg.seed+fold), local, cfg, cfg.seed+fold,
                            val_cases=val_cases, tracker=tracker, stage=f"fold{fold}",
                            checkpoint=folder/"epoch_checkpoint.pt")
    torch.save(net.state_dict(), folder/"net6.pt")
    pd.DataFrame(logs).to_csv(folder/"training_loss.csv", index=False)
    write_json(done, {"fold": fold, "artifacts": {n: sha(folder/n) for n in
                                                  ("net6.pt", "local_branch.npz")}})
    return local, net, logs, val_cases


def main():
    cfg = from_args(arguments("Train Hybrid v6. No KS file participates in fitting."))
    out = Path(cfg.output_dir)
    if any((out/f).exists() for f in ("net6.pt", "judge6.pt", "training_manifest.json")):
        raise FileExistsError("Training already finished here. Choose a new --output.")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.torch_threads)
    torch.use_deterministic_algorithms(True)
    write_json(out/"training_config.json", asdict(cfg))
    vendor_before = vendor_hashes(cfg.vendor_dir)
    raw = split_raw(read_data(cfg.normal_path), cfg)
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
    tracker = Tracker(out, "train", cfg.use_mlflow, asdict(cfg))
    oof, fold_audit, all_logs = [], [], []
    for fold, (fit, val) in enumerate(folds3(parts["train"], cfg.seed)):
        local, net, logs, val_cases = train_or_resume_fold(fold, fit, val, cfg, out, tracker)
        oof.extend(collect_oof(val_cases, local, net, cfg, fold))
        del val_cases
        _release()
        fold_audit.append({"fold": fold, "fit_blocks": [k for k, _ in fit],
                           "oof_blocks": [k for k, _ in val]})
        all_logs.extend(dict(stage=f"fold{fold}", **r) for r in logs)
    got = [r["block"] for r in oof if r["kind"] == 0]
    assert len(got) == len(set(got)) == len(parts["train"])
    # Cross-fitted judge: judge for fold f never saw fold f's OOF cases.
    judge_oof = [None]*len(oof)
    for fold in range(3):
        fit_r = [r for r in oof if r["fold"] != fold]
        val_r = [r for r in oof if r["fold"] == fold]
        judge_f, logs = fit_judge(fit_r, cfg, cfg.seed+99+fold, val_r, tracker, f"judge_cf{fold}")
        torch.save(judge_f.state_dict(), out/f"fold_{fold}"/"judge_cf.pt")
        all_logs.extend(dict(stage=f"judge_cf{fold}", **r) for r in logs)
        for i, r in enumerate(oof):
            if r["fold"] == fold:
                judge_oof[i] = judge_f.infer(r["raw"], cfg, cfg.batch_size)
    np.savez_compressed(out/"oof_features.npz",
        raw=np.stack([r["raw"] for r in oof]), y=np.stack([r["y"] for r in oof]),
        local_held=np.stack([r["local_held"] for r in oof]),
        nn_score=np.stack([r["nn_score"] for r in oof]),
        judge_oof=np.stack(judge_oof),
        f26=np.stack([r["f26"] for r in oof]),
        fold=np.array([r["fold"] for r in oof]),
        block=np.array([r["block"] for r in oof], dtype=str),
        kind=np.array([r["kind"] for r in oof]))
    judge, logs = fit_judge(oof, cfg, cfg.seed+99, None, tracker, "judge_final")
    all_logs.extend(dict(stage="judge_final", **r) for r in logs)
    torch.save(judge.state_dict(), out/"judge6.pt")
    del oof
    _release()
    final_local = LocalResidualBranch(cfg).fit(parts["train"])
    final_local.save(out/"local_branch.npz")
    final_net, logs = fit_network(cases_for_blocks(parts["train"], cfg.seed+5000),
                                  final_local, cfg, cfg.seed+5000, tracker=tracker,
                                  stage="final_net", checkpoint=out/"final_epoch_checkpoint.pt")
    torch.save(final_net.state_dict(), out/"net6.pt")
    all_logs.extend(dict(stage="final_net", **r) for r in logs)
    losses = pd.DataFrame(all_logs)
    losses.to_csv(out/"training_loss.csv", index=False)
    if vendor_hashes(cfg.vendor_dir) != vendor_before:
        raise RuntimeError("vendor changed during training")
    manifest = {"config": asdict(cfg), "normal_sha256": sha(cfg.normal_path),
                "vendor": vendor_before, "folds": fold_audit,
                "train_blocks": len(parts["train"]), "KS_files_read_for_training": False,
                "judge_oof": "cross-fitted, 3 judges; final judge trained on all OOF",
                "microbatch_size": cfg.microbatch_size,
                "artifacts": {f: sha(out/f) for f in ("local_branch.npz", "net6.pt", "judge6.pt")},
                "limitations": [
                    "Background health is assumed, not confirmed.",
                    "Targets are synthetic severity and injected group, not real mechanical diagnosis.",
                    "Validation AUC is on synthetic faults of held-out blocks, not real faults.",
                    "Final refit and OOF output distributions may differ; calibration pool mixes both and reports them separately.",
                    "Block CV is not independent-unit CV when unit identifiers are unknown."]}
    write_json(out/"training_manifest.json", manifest)
    tracker.artifact(out/"training_loss.csv")
    tracker.close()
    print("Training finished. Next: python src/calibrate_and_eval_v6.py --output", out)


if __name__ == "__main__":
    main()
