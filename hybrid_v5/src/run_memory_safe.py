"""Resume the original v5 experiment in isolated processes, without retuning.

No training on import. Original train_v5 fitting/inference functions are reused.
The original failed attempt completed fold0, so its weights can be adopted only
with twelve matching completed-epoch log records. No incomplete fit is adopted.
"""
from pathlib import Path
import argparse
import ast
import csv
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def read_config(out):
    from src.config import Config
    return Config(**json.loads((out/"training_config.json").read_text())).validate()


def load_parts(cfg):
    from src.data_quality import read_data, split_raw, make_blocks, assert_disjoint_blocks
    raw = split_raw(read_data(cfg.normal_path), cfg)
    parts = {k: make_blocks(v, cfg, k)[0] for k, v in raw.items()}
    assert_disjoint_blocks(parts)
    if any(not v for v in parts.values()):
        raise ValueError("Empty block partition")
    return parts


def save_oof(path, records):
    import numpy as np
    np.savez_compressed(path,
        raw=np.stack([r["raw"] for r in records]),
        y=np.stack([r["y"] for r in records]),
        local_held=np.stack([r["local_held"] for r in records]),
        nn_score=np.stack([r["nn_score"] for r in records]),
        fold=np.array([r["fold"] for r in records]),
        block=np.array([r["block"] for r in records], dtype=str),
        kind=np.array([r["kind"] for r in records]))


def load_oof(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as z:
        values = {k: z[k] for k in z.files}
    return [{k: v[i] for k, v in values.items()} for i in range(len(values["kind"]))]


def worker(out, stage, fold):
    import torch
    import pandas as pd
    from src.config import sha, vendor_hashes, write_json
    from src.local_branch import LocalResidualBranch
    from src.neural_branch import GroupAwareNet5
    from src.synthetic_faults import cases_for_blocks
    from src.train_v5 import folds3, fit_network, collect_oof, fit_judge

    cfg = read_config(out)
    torch.set_num_threads(cfg.torch_threads)
    torch.use_deterministic_algorithms(True)
    provenance = json.loads((out/"execution_provenance.json").read_text())
    if sha(cfg.normal_path) != provenance["normal_sha256"]:
        raise ValueError("Input changed while resuming")
    if vendor_hashes(cfg.vendor_dir) != provenance["vendor"]:
        raise ValueError("Original vendor files changed")
    if stage in ("local-fold", "fit-fold", "oof-fold"):
        fit, val = list(folds3(load_parts(cfg)["train"], cfg.seed))[fold]
        folder = out/f"fold_{fold}"
        folder.mkdir(exist_ok=True)
        if stage == "local-fold":
            LocalResidualBranch(cfg).fit(fit).save(folder/"local_branch.npz")
        elif stage == "fit-fold":
            if (folder/"fit_complete.json").exists():
                print("Verified completed fit already exists", fold, flush=True)
                return
            local = LocalResidualBranch.load(folder/"local_branch.npz", cfg)
            os.environ["V5_CHECKPOINT_PATH"] = str(folder/"epoch_checkpoint.pt")
            net, logs = fit_network(cases_for_blocks(fit, cfg.seed+fold),
                                    local, cfg, cfg.seed+fold)
            torch.save(net.state_dict(), folder/"net5.pt")
            pd.DataFrame(logs).to_csv(folder/"training_loss.csv", index=False)
            write_json(folder/"fit_complete.json", {
                "fold": fold, "adopted_original_fit": False,
                "artifacts": {f: sha(folder/f) for f in ("net5.pt", "local_branch.npz")}})
        else:
            done = json.loads((folder/"fit_complete.json").read_text())
            for f, digest in done["artifacts"].items():
                if sha(folder/f) != digest:
                    raise ValueError("Completed fold checksum mismatch")
            local = LocalResidualBranch.load(folder/"local_branch.npz", cfg)
            net = GroupAwareNet5()
            net.load_state_dict(torch.load(folder/"net5.pt", map_location="cpu", weights_only=True))
            records = collect_oof(cases_for_blocks(val, cfg.seed+1000+fold),
                                  local, net.eval(), cfg, fold)
            save_oof(folder/"oof_features.npz", records)
        print("Completed", stage, fold, flush=True)
    elif stage == "judge":
        records = sum([load_oof(out/f"fold_{i}"/"oof_features.npz") for i in range(3)], [])
        got = [str(r["block"]) for r in records if r["kind"] == 0]
        expected = {bid for bid, _ in load_parts(cfg)["train"]}
        if len(got) != len(set(got)) or set(got) != expected:
            raise AssertionError("OOF coverage is not exactly once per train block")
        save_oof(out/"oof_features.npz", records)
        judge, logs = fit_judge(records, cfg)
        torch.save(judge.state_dict(), out/"judge5.pt")
        pd.DataFrame(logs).to_csv(out/"judge_training_loss.csv", index=False)
        print("Completed judge", flush=True)
    elif stage == "local-final":
        LocalResidualBranch(cfg).fit(load_parts(cfg)["train"]).save(out/"local_branch.npz")
    elif stage == "final":
        train = load_parts(cfg)["train"]
        local = LocalResidualBranch.load(out/"local_branch.npz", cfg)
        os.environ["V5_CHECKPOINT_PATH"] = str(out/"final_epoch_checkpoint.pt")
        net, logs = fit_network(cases_for_blocks(train, cfg.seed+5000),
                                local, cfg, cfg.seed+5000)
        torch.save(net.state_dict(), out/"net5.pt")
        pd.DataFrame(logs).to_csv(out/"final_training_loss.csv", index=False)
        print("Completed final refit", flush=True)
    elif stage == "finalize":
        from dataclasses import asdict
        train = load_parts(cfg)["train"]
        folds = [{"fold": i, "fit_blocks": [k for k, _ in fit],
                  "oof_blocks": [k for k, _ in val], "local_and_network_refit": True}
                 for i, (fit, val) in enumerate(folds3(train, cfg.seed))]
        tables = [pd.read_csv(out/f"fold_{i}"/"training_loss.csv").assign(stage=f"fold{i}")
                  for i in range(3)]
        tables += [pd.read_csv(out/"judge_training_loss.csv").assign(stage="judge"),
                   pd.read_csv(out/"final_training_loss.csv").assign(stage="final_net")]
        pd.concat(tables, ignore_index=True).to_csv(out/"training_loss.csv", index=False)
        write_json(out/"training_manifest.json", {
            "config": asdict(cfg), "normal_sha256": provenance["normal_sha256"],
            "vendor": provenance["vendor"], "folds": folds, "train_blocks": len(train),
            "KS_files_read_for_training": False,
            "meta_normalization_source": "OOF train background only, stored in judge state_dict",
            "artifacts": {f: sha(out/f) for f in ("local_branch.npz", "net5.pt", "judge5.pt")},
            "execution_mode": "Isolated processes; fold0 resumed; remaining NN microbatch16, effective batch128",
            "memory_changes": [
                "Synthetic DataFrames released after sample tensor preparation.",
                "sklearn fitting isolated from neural training.",
                "Gradient accumulation preserves BCE/CE means and effective optimizer batch.",
                "Microbatching changes dropout RNG layout and floating-point summation, not the objective.",
                "Remaining neural fits saved after every epoch."],
            "limitations": [
                "Original attempt was stopped with exit137; cgroup reported an OOM kill.",
                "Background health and fault onset are not confirmed.",
                "Targets are injected synthetic severity/group, not mechanical diagnosis.",
                "Group-block CV is not independent-unit validation.",
                "OOF/final-refit distribution shift is possible.",
                "Previously inspected KS/March are not new independent external tests."]})
        print("Training manifest finalized", flush=True)
    else:
        raise ValueError(stage)


def adopt_original_fold0(out):
    from src.config import sha, write_json
    cfg = read_config(out)
    folder = out/"fold_0"
    if (folder/"fit_complete.json").exists():
        return
    prefix = f"NN {cfg.seed} "
    records = []
    for line in (out/"train.log").read_text().splitlines():
        if line.startswith(prefix) and "{" in line:
            records.append(ast.literal_eval(line[line.index("{"):]))
    if [r["epoch"] for r in records] != list(range(1, cfg.nn_epochs+1)):
        raise ValueError("Cannot adopt fold0 without all completed epoch records")
    # Valid shapes and numeric contents are also checked on safe loading below.
    import torch
    from src.neural_branch import GroupAwareNet5
    from src.local_branch import LocalResidualBranch
    net = GroupAwareNet5()
    state = torch.load(folder/"net5.pt", map_location="cpu", weights_only=True)
    if not all(torch.isfinite(t).all() for t in state.values()):
        raise ValueError("Nonfinite saved weights")
    net.load_state_dict(state)
    LocalResidualBranch.load(folder/"local_branch.npz", cfg)
    with (folder/"training_loss.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "loss", "windows"])
        w.writeheader()
        w.writerows(records)
    write_json(folder/"fit_complete.json", {
        "fold": 0, "adopted_original_fit": True,
        "evidence": "All 12 original epoch log records, loadable state_dict and local NPZ",
        "artifacts": {f: sha(folder/f) for f in ("net5.pt", "local_branch.npz")}})
    print("Adopted complete original fold0; no retraining", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--worker", default=None)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--adopt-fold0", action="store_true")
    args = parser.parse_args()
    out = Path(args.output).resolve()
    if args.adopt_fold0:
        adopt_original_fold0(out)
        return
    if args.worker:
        worker(out, args.worker, args.fold)
        return
    # Parent intentionally does not import pandas/NumPy/PyTorch.
    if not (out/"execution_provenance.json").exists():
        subprocess.run([sys.executable, __file__, "--output", str(out),
                        "--worker", "provenance"], check=True)
    script = str(Path(__file__).resolve())
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", V5_MICROBATCH_SIZE="16")
    def run(*extra):
        subprocess.run([sys.executable, "-u", script, "--output", str(out), *extra],
                       env=env, check=True)
    run("--adopt-fold0")
    for fold in range(3):
        if not (out/f"fold_{fold}"/"fit_complete.json").exists():
            run("--worker", "local-fold", "--fold", str(fold))
            run("--worker", "fit-fold", "--fold", str(fold))
        if not (out/f"fold_{fold}"/"oof_features.npz").exists():
            run("--worker", "oof-fold", "--fold", str(fold))
    if not (out/"judge5.pt").exists():
        run("--worker", "judge")
    if not (out/"net5.pt").exists():
        run("--worker", "local-final")
        run("--worker", "final")
    run("--worker", "finalize")
    for name in ("calibrate_and_eval.py", "export_v5.py"):
        print("START", name, flush=True)
        with (out/(name.removesuffix(".py")+".log")).open("w") as log:
            subprocess.run([sys.executable, "-u", str(ROOT/"src"/name),
                            "--output", str(out)], env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True, cwd=ROOT)
    print("ALL THREE STAGES SUCCEEDED", flush=True)


if __name__ == "__main__":
    # Provenance runs in its own process, too.
    if "--worker" in sys.argv and sys.argv[sys.argv.index("--worker")+1] == "provenance":
        from src.config import sha, vendor_hashes, write_json
        p = Path(sys.argv[sys.argv.index("--output")+1])
        c = read_config(p)
        write_json(p/"execution_provenance.json", {
            "normal_sha256": sha(c.normal_path), "vendor": vendor_hashes(c.vendor_dir),
            "interrupted_attempt_exit_code": 137,
            "epoch_and_batch_parameters_unchanged": True})
    else:
        main()
