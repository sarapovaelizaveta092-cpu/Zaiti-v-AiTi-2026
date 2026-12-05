"""USER ENTRYPOINT (no PyTorch needed): data-drift report.

Compares the train background with each train month (month vs rest), March
calibration/test and both KS episodes, channel by channel, and states whether a
difference is in the operating regime (domain shift) or in vibration only.

python src/drift_v6.py --normal "/путь/Обучающая выборка.csv.gz" \
    --ks1 "/путь/КС-1.csv.gz" --ks2 "/путь/КС-2.csv.gz" --output outputs_v6
"""
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import pandas as pd
from src.config import Config, CH, COND, TEMPS, load_config, write_json
from src.data_quality import read_data, split_raw, quality
from src.drift import channel_drift, interpret, evidently_report


def ok_rows(frame):
    return frame.loc[quality(frame).eq("ok")]


def main():
    parser = argparse.ArgumentParser(description="Channel drift: months, March, KS vs train")
    parser.add_argument("--output", default="outputs_v6")
    for name in ("normal", "ks1", "ks2"):
        parser.add_argument("--"+name, default=None)
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(out/"training_config.json") if (out/"training_config.json").exists() \
        else Config().validate()
    for attr, value in (("normal_path", args.normal), ("ks1_path", args.ks1), ("ks2_path", args.ks2)):
        if value:
            setattr(cfg, attr, value)
    res = out/"drift_v6"
    res.mkdir(exist_ok=True)
    channels = COND+CH+TEMPS
    raw = split_raw(read_data(cfg.normal_path), cfg)
    train = ok_rows(raw["train"])
    tables = []
    for month, part in train.groupby(train.dt.dt.month):
        rest = train.loc[train.dt.dt.month != month]
        tables.append(channel_drift(rest, part, channels, cfg.drift_bins,
                                    f"train месяц {month:02d} vs остальные"))
    for split in ("calibration", "test"):
        tables.append(channel_drift(train, ok_rows(raw[split]), channels, cfg.drift_bins,
                                    f"март {split} vs train"))
    episodes = {}
    for name, path in (("КС-1", cfg.ks1_path), ("КС-2", cfg.ks2_path)):
        if Path(path).exists():
            episodes[name] = ok_rows(read_data(path))
            tables.append(channel_drift(train, episodes[name], channels, cfg.drift_bins,
                                        f"{name} vs train"))
        else:
            print("skip", name, "- file not found:", path)
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(res/"drift_channels.csv", index=False)
    summary = interpret(table)
    summary.to_csv(res/"drift_summary.csv", index=False)
    status = {}
    for name, frame in episodes.items():
        status[name] = evidently_report(train[channels], frame[channels],
                                        res/f"evidently_{name}.html")
    write_json(res/"drift_info.json", {"evidently": status or "no episodes",
                                       "psi_levels": {"умеренный": ">0.1", "сильный": ">0.25"},
                                       "verdict_rule": "median shift (IQR units) / max shift of train months vs rest > 2"})
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
