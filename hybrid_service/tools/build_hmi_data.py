"""Prepare archive data for the engineer's workstation page (service/static/index.html).

Runs raw CSV files through the SAME streaming engine as the service and stores the
outputs together with channel metadata and 2024 normal ranges, then writes a standalone
HTML (page + embedded data) that opens without the service.

python tools/build_hmi_data.py --model-dir models/v5 --normal data/normal.csv.gz \
   --episode "ks2|КС-2 · 16.01.2022|data/КС-2.csv.gz|2022-01-16 22:41" \
   --episode "ks1|КС-1 · 05.01.2021|data/КС-1.csv.gz|2021-01-05 14:08" \
   --episode "mar|Норма · 20–22.03.2024|data/норма_март_демо.csv.gz|" \
   --out service/static/index.html --out "АРМ вибродиагностики ГТД.html" --json-out data/hmi_archive.json
Rebuild the page only (after editing hmi_template.html), without replaying:
python tools/build_hmi_data.py --normal data/normal.csv.gz --data data/hmi_archive.json --out service/static/index.html
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.bundle import ModelBundle  # noqa: E402
from service.engine import replay, DISPLAY_CHANNELS  # noqa: E402
from service.core.constants import GROUP_NAMES  # noqa: E402
from service.core.data_quality import read_data, quality  # noqa: E402

# Names and units from the header of the source workbook.
CHANNELS = {
    "N2": ("Частота вращения ротора высокого давления", "об/мин"),
    "T1": ("Температура воздуха на входе в ГГ", "°C"),
    "Qtg": ("Расход топливного газа", "нм³/ч"),
    "T4ср": ("Температура газов за ТНД, средняя", "°C"),
    "Fc2": ("Сепаратор подшипника задней опоры КНД", "мм/с"),
    "Fc3": ("Сепаратор подшипника передней опоры ТНД", "мм/с"),
    "Fc4": ("Сепаратор подшипника передней опоры КВД", "мм/с"),
    "Fтк4": ("Тела качения подшипника передней опоры КВД", "мм/с"),
    "Fцс": ("Вращение центробежного суфлёра", "мм/с"),
    "VoГГ": ("Общая виброскорость корпуса ГГ", "мм/с"),
    "V1": ("Вибрация промежуточного корпуса ГГ", "мм/с"),
    "V2": ("Вибрация корпуса силовой турбины", "мм/с"),
    "T606": ("Масло на сливе из опоры турбины", "°C"),
    "T638": ("Масло за откачивающим насосом опоры компрессора", "°C"),
    "T600": ("Масло за откачивающим насосом опоры вентилятора", "°C"),
    "F1": ("1-я гармоника ротора НД", "мм/с"),
    "2F1": ("2-я гармоника ротора НД", "мм/с"),
    "3F1": ("3-я гармоника ротора НД", "мм/с"),
    "F2": ("1-я гармоника ротора ВД", "мм/с"),
    "2F2": ("2-я гармоника ротора ВД", "мм/с"),
    "3F2": ("3-я гармоника ротора ВД", "мм/с"),
    "Fкпа": ("Вращение рессоры привода КПА", "мм/с"),
    "3.77F2": ("Пульсация давления в системе механизации компрессора", "мм/с"),
}
RATIOS = {"2F1/F1": ("2F1", "F1"), "3F1/F1": ("3F1", "F1"),
          "2F2/F2": ("2F2", "F2"), "3F2/F2": ("3F2", "F2")}
STATE_CODE = {"normal": "n", "warning": "w", "alarm": "a", "warming_up": "p", "unavailable": "u"}


def sig(x, digits=4):
    if x is None or not np.isfinite(x):
        return None
    return float(f"{x:.{digits}g}")


def normal_ranges(path, exclude_month=3):
    d = read_data(path)
    d = d.loc[quality(d).eq("ok") & d.dt.dt.month.ne(exclude_month)]
    out = {}
    for c in CHANNELS:
        v = d[c].to_numpy(float)
        out[c] = [sig(np.quantile(v, q)) for q in (.005, .5, .995)]
    for name, (a, b) in RATIOS.items():
        r = (d[a]/d[b].where(d[b] > 0)).to_numpy(float)
        r = r[np.isfinite(r)]
        out[name] = [sig(np.quantile(r, q)) for q in (.005, .5, .995)]
    return out, f"{d.dt.min():%d.%m.%Y}–{d.dt.max():%d.%m.%Y}, без марта, {len(d)} мин"


def episode(bundle, eid, label, path, reference):
    frame = read_data(path).drop(columns="row_id")
    out = replay(frame, bundle, eid)
    t0 = out.dt.iloc[0]
    cols = {"t": ((out.dt-t0).dt.total_seconds()//60).astype(int).tolist(),
            "s": [STATE_CODE.get(s, "u") for s in out.state],
            "q": out.quality.tolist(),
            "j": [sig(x) for x in out.judge_score], "l": [sig(x) for x in out.local_score],
            "nn": [sig(x) for x in out.nn_score],
            "sg": [x if isinstance(x, str) else None for x in out.suspected_group],
            "ng": [x if isinstance(x, str) else None for x in out.nn_group],
            "fz": out.baseline_frozen.astype(int).tolist(),
            "bm": out.block_minutes.astype(int).tolist()}
    for i, g in enumerate(GROUP_NAMES):
        col = f"group_{g}"
        cols[f"g{i}"] = [sig(x, 3) for x in out[col]] if col in out else [None]*len(out)
    for c in DISPLAY_CHANNELS:
        cols[f"c_{c}"] = [sig(x) for x in out[f"ch_{c}"]]
    return {"id": eid, "label": label, "t0": t0.strftime("%Y-%m-%d %H:%M"),
            "reference": reference or None, "cols": cols}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="models/v5")
    p.add_argument("--normal", required=True)
    p.add_argument("--episode", action="append", default=[], help="id|label|csv|reference time or empty")
    p.add_argument("--page", default="service/static/hmi_template.html")
    p.add_argument("--out", action="append", required=True, help="HTML to write (repeatable)")
    p.add_argument("--json-out", default=None, help="also write the data as JSON (opens via «Открыть запись…»)")
    p.add_argument("--data", default=None, help="reuse a JSON written earlier instead of replaying")
    a = p.parse_args()
    if a.data:
        write_pages(json.loads(Path(a.data).read_text(encoding="utf-8")), a)
        return
    bundle = ModelBundle(a.model_dir)
    ranges, ranges_note = normal_ranges(a.normal)
    data = {"meta": {"thresholds": bundle.thresholds, "threshold_source": bundle.threshold_source,
                     "judge_normal_median": bundle.judge_normal_median, "model": bundle.version,
                     "groups": GROUP_NAMES,
                     "channels": {c: {"name": n, "unit": u, "range": ranges[c]} for c, (n, u) in CHANNELS.items()},
                     "ratios": {k: {"range": ranges[k]} for k in RATIOS},
                     "ranges_note": ranges_note,
                     "built": pd.Timestamp.now().strftime("%d.%m.%Y %H:%M")},
            "episodes": []}
    for spec in a.episode:
        eid, label, path, ref = (spec.split("|") + [""])[:4]
        print("replay", label, flush=True)
        data["episodes"].append(episode(bundle, eid, label, path, ref.strip()))
    write_pages(data, a)


def write_pages(data, a):
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if a.json_out:
        Path(a.json_out).write_text(blob, encoding="utf-8")
        print("written", a.json_out)
    page = Path(a.page).read_text(encoding="utf-8")
    marker = '<script id="hmi-data" type="application/json">null</script>'
    if marker not in page:
        raise SystemExit("data marker not found in page")
    html = page.replace(marker, '<script id="hmi-data" type="application/json">' +
                        blob.replace("</", "<\\/") + "</script>")
    for out in a.out:
        Path(out).write_text(html, encoding="utf-8")
        print("written", out, f"{len(html)/1e6:.2f} MB")


if __name__ == "__main__":
    main()
