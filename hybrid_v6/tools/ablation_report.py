"""Абляция v6: что даёт каждый слой гибрида.
Все варианты: одни и те же фолды кросс-валидации, пороги подобраны на других фолдах
(EVT + conformal, бюджет 1 тревога / 100 ч). Источники: evaluate_v6.py и calibrate_nn_primary.py."""
import pandas as pd

EV, NP = "outputs_v6/evaluation_v6", "outputs_v6/nn_primary"
NAMES = {"hybrid_local": "1. только детектор",
         "hybrid_nn": "2. только нейросеть",
         "hybrid_judge": "3. судья решает (было)",
         "nn_primary": "4. сеть решает + судья-фильтр"}

old = pd.read_csv(f"{EV}/event_metrics_crossfold.csv")
new = pd.read_csv(f"{NP}/event_metrics_crossfold.csv")
new = new[new.level == "alarm"].assign(score="nn_primary")
cols = ["score", "kind", "event_recall", "delay_median_min", "false_per_100h"]
allm = pd.concat([old[old.score.isin(NAMES)][cols], new[cols]], ignore_index=True)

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
