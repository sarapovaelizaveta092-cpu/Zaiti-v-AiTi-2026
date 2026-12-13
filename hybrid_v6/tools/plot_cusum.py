"""График для отчёта: оценка судьи и накопление CUSUM на эпизодах КС.
python tools/plot_cusum.py   (после src/calibrate_cusum.py)"""
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

CU = Path("outputs_v6/cusum")
pol = json.loads((CU/"policy_cusum.json").read_text(encoding="utf-8"))["thresholds"]
REF = {"КС-1": "2021-01-05 14:08", "КС-2": "2022-01-16 22:41"}
fig, axes = plt.subplots(2, 2, figsize=(13, 6.5), sharex="col", gridspec_kw={"height_ratios": [1, 1]})
for col, name in enumerate(REF):
    e = pd.read_csv(CU/f"episode_{name}.csv", parse_dates=["dt"])
    ref = pd.Timestamp(REF[name])
    a, b = axes[0, col], axes[1, col]
    a.plot(e.dt, e.judge_score, color="#3b4a5a", lw=1.2, label="оценка судьи")
    a.axhline(pol["thr_judge_warn"], color="#c48f00", ls="--", lw=1, label="порог предупреждения v6")
    a.axhline(pol["thr_judge_alarm_v6"], color="#c92a2a", ls="--", lw=1, label="порог тревоги v6")
    b.plot(e.dt, e.cusum_to_alarm, color="#2176ae", lw=1.4, label="CUSUM, доля порога h")
    b.axhline(1, color="#c92a2a", ls="--", lw=1, label="порог тревоги CUSUM")
    for ax in (a, b):
        ax.axvline(ref, color="#555", ls=":", lw=1)
        ax.grid(alpha=.25)
    for flag, color, ax in (("alarm", "#c92a2a", b), ("judge_threshold_alarm", "#c92a2a", a)):
        hit = e.loc[e[flag].astype(bool), "dt"]
        if len(hit):
            ax.axvline(hit.iloc[0], color=color, lw=1.6)
            ax.annotate(hit.iloc[0].strftime("тревога %H:%M"), (hit.iloc[0], ax.get_ylim()[1]),
                        xytext=(4, -14), textcoords="offset points", color=color, fontsize=9)
    a.set_title(f"{name}: отметка {ref:%H:%M} (неподтверждённая)", fontsize=11)
    a.set_ylabel("судья")
    b.set_ylabel("S / h")
    b.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
axes[0, 0].legend(fontsize=8, loc="upper left")
axes[1, 0].legend(fontsize=8, loc="upper left")
fig.suptitle("Вариант 5: CUSUM поверх оценки мета-судьи v6", fontsize=12)
fig.tight_layout()
out = CU/"CUSUM на КС.png"
fig.savefig(out, dpi=130)
print("written", out)
