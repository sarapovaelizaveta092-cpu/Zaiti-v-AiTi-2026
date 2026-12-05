"""Channel definitions and the model hyper-parameters the trained weights depend on.

Copied from hybrid_v6/src/config.py. Values are read from the frozen policy at run time;
the defaults here only document the v5/v6 training setup.
"""
from dataclasses import dataclass, fields

CH = ["Fc2", "Fc3", "Fc4", "Fтк4", "Fцс", "VoГГ"]
COND = ["T1", "Qtg", "N2", "T4ср"]
TEMPS = ["T606", "T638", "T600"]
FLOOR = dict(zip(CH+["V1", "V2"], [.1, .05, .08, .05, .05, 3., 1., 1.]))
GROUPS = {"КНД задняя": [0], "ТНД передняя": [1], "КВД передняя": [2, 3],
          "Суфлёр": [4], "Общая вибрация": [5]}
GROUP_NAMES = list(GROUPS)


@dataclass
class ModelConfig:
    window_rows: int = 600
    baseline_rows: int = 60
    start_minute: int = 120
    nn_min_window: int = 60
    nn_max_window: int = 180
    judge_window: int = 60
    warning_local_hold: int = 10
    judge_hold: int = 10
    event_merge_minutes: int = 30

    @classmethod
    def from_policy(cls, policy_config):
        names = {f.name for f in fields(cls)}
        return cls(**{k: int(v) for k, v in policy_config.items() if k in names})
