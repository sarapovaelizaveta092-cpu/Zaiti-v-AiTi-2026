"""Метрики варианта «сеть решает + судья-фильтр» (outputs_v6/nn_primary)."""
import json
import pandas as pd

NP = "outputs_v6/nn_primary"
thr = json.load(open(f"{NP}/policy_nn_primary.json", encoding="utf-8"))["thresholds"]
print("Пороги:", {k: round(v, 3) for k, v in thr.items()})

nm = pd.read_csv(f"{NP}/normal_metrics.csv")
print("\nНорма (ложные сигналы):")
print(nm[["split", "level", "monitoring_hours", "events", "poisson95_upper_per_100h"]]
      .round(2).to_string(index=False))

cf = pd.read_csv(f"{NP}/event_metrics_crossfold.csv")
cf = cf[cf.kind != 0][["level", "kind_name", "event_recall", "delay_median_min", "false_per_100h"]]
cf["event_recall"] = (cf.event_recall * 100).round(1)
print("\nСинтетика, кросс-валидация (найдено %, задержка мин, ложных/100 ч):")
print(cf.round(2).to_string(index=False))

lomo = pd.read_csv(f"{NP}/leave_one_month_out.csv")
print("\nПо месяцам, ложных/100 ч:")
print(lomo.pivot(index="held_month", columns="score", values="rate_max_evt_conformal")
      .round(2).rename(columns={"nn": "тревоги (сеть)", "local": "предупр. (детектор)"}).to_string())

ep = pd.read_csv(f"{NP}/episode_metrics.csv")
print("\nРеальные эпизоды (опережение до отметки события, мин):")
print(ep[["source", "level", "first", "lead_to_UNCONFIRMED_reference_min"]].to_string(index=False))
