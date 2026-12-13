"""Прогнать запись (CSV/CSV.GZ в формате исходных данных) через итоговую модель в потоковом режиме.

python score_stream.py data.csv.gz out.csv [--freeze]

Нужен соседний проект hybrid_service (движок, качество данных, модель на NumPy, без PyTorch).
По умолчанию заморозка базы окна выключена — так подбирались параметры (см. README).
"""
from pathlib import Path
import argparse
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"hybrid_service"))
sys.path.insert(0, str(HERE))
import pandas as pd
from service.bundle import ModelBundle
from service.engine import StreamingEngine, EngineConfig
from service.core.data_quality import read_data
from cusum_stream import load_policy, CusumForget


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--freeze", action="store_true", help="заморозка базы окна при сигнале (не рекомендуется: +ложные тревоги, см. README)")
    a = ap.parse_args()
    p = load_policy()
    bundle = ModelBundle(str(HERE/"model"), backend="numpy", verify=True)
    engine = StreamingEngine(bundle, "unit", EngineConfig(block_minutes=p["block_minutes"], freeze_on_warning=a.freeze))
    cus = CusumForget(p)
    rows = []
    for rec in read_data(a.data).drop(columns="row_id").to_dict("records"):
        out = engine.step(rec)
        if out is None:
            continue
        s, alarm = cus.step(out["judge_score"])
        if s is None:
            state = "нет данных" if out["state"] == "unavailable" else "прогрев"
        else:
            warn = out["judge_score"] is not None and out["judge_score"] > p["thr_judge_warn"]
            state = "тревога" if alarm else ("предупреждение" if warn else "норма")
        rows.append({"dt": out["dt"], "state": state, "judge_score": out["judge_score"], "cusum": s,
                     "cusum_to_h": None if s is None else s/p["h"], "suspected_group": out["suspected_group"],
                     "nn_group": out["nn_group"], "quality": out["quality"]})
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    hit = df[df.state == "тревога"]
    wrn = df[df.state.isin(["предупреждение", "тревога"])]
    print(f"минут: {len(df)}, первое предупреждение: {wrn.dt.iloc[0] if len(wrn) else 'нет'}, "
          f"первая тревога: {hit.dt.iloc[0] if len(hit) else 'нет'}")


if __name__ == "__main__":
    main()
