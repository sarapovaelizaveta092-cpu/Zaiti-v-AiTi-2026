"""Абляция v6: что даёт каждый слой гибрида.
Все варианты: одни и те же фолды кросс-валидации, пороги подобраны на других фолдах
(EVT + conformal, бюджет 1 тревога / 100 ч). Источники: evaluate_v6.py и calibrate_nn_primary.py."""
import pandas as pd

from pathlib import Path
EV, NP, CU = "outputs_v6/evaluation_v6", "outputs_v6/nn_primary", "outputs_v6/cusum"
NAMES = {"hybrid_local": "1. только детектор",
         "hybrid_nn": "2. только нейросеть",
         "hybrid_judge": "3. судья решает (было)",
         "nn_primary": "4. сеть решает + судья-фильтр",
         "cusum": "5. CUSUM по оценке судьи"}

old = pd.read_csv(f"{EV}/event_metrics_crossfold.csv")
new = pd.read_csv(f"{NP}/event_metrics_crossfold.csv")
new = new[new.level == "alarm"].assign(score="nn_primary")
cols = ["score", "kind", "event_recall", "delay_median_min", "false_per_100h"]
parts = [old[old.score.isin(NAMES)][cols], new[cols]]
has_cusum = Path(f"{CU}/event_metrics_crossfold.csv").exists()
if has_cusum:
    cu = pd.read_csv(f"{CU}/event_metrics_crossfold.csv")
    cu_alarm = cu[cu.variant == "cusum_alarm"].copy()  # итог «все дефекты» = строка kind -1
    parts.append(cu_alarm.assign(score="cusum")[cols])
else:
    NAMES.pop("cusum")
allm = pd.concat(parts, ignore_index=True)

total = allm[allm.kind == -1].set_index("score").loc[list(NAMES)]
table = pd.DataFrame({
    "вариант": [NAMES[k] for k in total.index],
    "найдено, %": (total.event_recall * 100).round(1).values,
    "задержка, мин": total.delay_median_min.values,
    "ложных/100 ч": total.false_per_100h.round(2).values,
})
print("Кросс-валидация: 456 синтетических дефектов, 152 блока нормы, уровень «тревога»\n")
print(table.to_string(index=False))

kinds = {1: "лок. рост", 2: "дрейф", 3: "общий рост"}
per = (allm[allm.kind.isin(kinds)]
       .pivot(index="score", columns="kind", values="event_recall").loc[list(NAMES)] * 100).round(1)
per.columns = [kinds[k] for k in per.columns]
per.index = [NAMES[k] for k in per.index]
print("\nНайдено по типам дефектов, %\n")
print(per.to_string())

anyw = pd.read_csv(f"{NP}/event_metrics_crossfold.csv")
anyw = anyw[(anyw.level == "warning") & (anyw.kind == -1)].iloc[0]
print(f"\nВариант 4, любой сигнал (тревога или предупреждение): "
      f"{anyw.event_recall*100:.1f} % при {anyw.false_per_100h:.2f} ложных/100 ч")
if has_cusum:
    w = cu[(cu.variant == "cusum_warning") & (cu.kind == -1)].iloc[0]
    rec, fr = w.event_recall, w.false_per_100h
    print(f"Вариант 5, любой сигнал (тревога CUSUM или предупреждение v6): {rec*100:.1f} % при {fr:.2f} ложных/100 ч")
    st = pd.read_csv(f"{CU}/recall_by_strength.csv")
    st = st[st.variant.isin(["judge_threshold_alarm", "cusum_alarm"])]
    piv = (st.pivot(index="variant", columns="strength", values="event_recall")*100).round(1)
    piv.index = [{"judge_threshold_alarm": "3. судья, порог", "cusum_alarm": "5. CUSUM"}[i] for i in piv.index]
    print("\nНайдено по силе дефекта (тревога), %\n")
    print(piv[[c for c in ["слабые (< 1,5×)", "средние (1,5–2×)", "сильные (≥ 2×)"] if c in piv]].to_string())
