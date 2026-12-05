"""Minimal alarm lifecycle in the spirit of ISA-18.2 / IEC 62682.

States per unit: NORMAL -> ACTIVE_UNACKED -> ACTIVE_ACKED -> (cleared) RTN_UNACKED -> NORMAL.
Shelving suppresses annunciation for a fixed time (it is logged, never silent forever).
The model already has a 10-minute hold (no chattering); event merging uses the same
30-minute rule as the evaluation, so one physical episode = one alarm.
"""
from dataclasses import dataclass, field
import pandas as pd

PRIORITY = {"alarm": "HIGH", "warning": "LOW"}
TEXT = {"alarm": "Аномалия вибрации ({group}): высокая оценка судьи. Проверьте тренды опоры, "
                 "режим и датчики; при подтверждении — по регламенту диагностики.",
        "warning": "Отклонение вибрации ({group}): предупреждение. Наблюдение."}


@dataclass
class AlarmState:
    level: str = "normal"           # normal | warning | alarm
    active: bool = False
    acked: bool = True
    shelved_until: pd.Timestamp = None
    since: pd.Timestamp = None
    last_active: pd.Timestamp = None
    group: str = None
    events: list = field(default_factory=list)


class AlarmManager:
    def __init__(self, merge_minutes=30):
        self.merge = pd.Timedelta(minutes=merge_minutes)
        self.units = {}

    def get(self, unit):
        return self.units.setdefault(unit, AlarmState())

    def update(self, out):
        """Returns a list of new events (dicts) for the journal."""
        st = self.get(out["unit"])
        dt = pd.Timestamp(out["dt"])
        level = out["state"] if out["state"] in ("warning", "alarm") else "normal"
        new = []
        if level != "normal":
            st.last_active = dt
            st.group = out.get("suspected_group") or st.group
            rank = {"normal": 0, "warning": 1, "alarm": 2}
            if not st.active or rank[level] > rank[st.level]:
                if not st.active:
                    st.since = dt
                st.active, st.level, st.acked = True, level, False
                new.append(self._event(out["unit"], dt, "raised", st))
        elif st.active and dt-st.last_active > self.merge:
            st.active = False
            new.append(self._event(out["unit"], dt, "cleared", st))
            if st.acked:
                st.level = "normal"
        if st.shelved_until is not None and dt >= st.shelved_until:
            st.shelved_until = None
            new.append(self._event(out["unit"], dt, "unshelved", st))
        st.events.extend(new)
        del st.events[:-200]
        return new

    def ack(self, unit, user="operator"):
        st = self.get(unit)
        st.acked = True
        if not st.active:
            st.level = "normal"
        return self._event(unit, pd.Timestamp.now(), f"acknowledged by {user}", st)

    def shelve(self, unit, minutes, user="operator"):
        st = self.get(unit)
        st.shelved_until = pd.Timestamp.now()+pd.Timedelta(minutes=int(minutes))
        return self._event(unit, pd.Timestamp.now(), f"shelved {minutes} min by {user}", st)

    def tags(self, unit):
        st = self.get(unit)
        shelved = st.shelved_until is not None
        return {"AlarmActive": bool(st.active and st.level == "alarm" and not shelved),
                "WarningActive": bool(st.active and st.level == "warning" and not shelved),
                "AlarmAcked": bool(st.acked), "AlarmShelved": shelved,
                "AlarmPriority": PRIORITY.get(st.level, "NONE"),
                "AlarmText": TEXT[st.level].format(group=st.group or "группа не определена")
                if st.level in TEXT else ""}

    @staticmethod
    def _event(unit, dt, kind, st):
        return {"unit": unit, "dt": str(dt), "event": kind, "level": st.level,
                "group": st.group, "since": str(st.since) if st.since is not None else None}
