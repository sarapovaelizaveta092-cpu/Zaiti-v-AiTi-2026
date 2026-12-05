"""Service settings from YAML, validated on start (fail fast, never mid-shift)."""
from dataclasses import dataclass, field, fields
from pathlib import Path
import os
import yaml
from .engine import EngineConfig
from .core.data_quality import REQUIRED


@dataclass
class UnitSettings:
    name: str
    node_template: str = "ns=2;s={unit}.{code}"
    dt_node: str = "ns=2;s={unit}.dt"
    tags: dict = field(default_factory=dict)
    csv: str = None             # for source.type == csv

    def node(self, code):
        return self.tags.get(code) or self.node_template.format(unit=self.name, code=code)

    def time_node(self):
        return self.dt_node.format(unit=self.name)


@dataclass
class Settings:
    mode: str
    model: dict
    engine: EngineConfig
    source: dict
    output: dict
    units: list
    base: Path

    @property
    def channels(self):
        return list(REQUIRED)

    def path(self, value):
        p = Path(value)
        return p if p.is_absolute() else self.base/p


def load_settings(path):
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = path.resolve().parent.parent  # paths are relative to the project folder
    known = {f.name for f in fields(EngineConfig)}
    engine = EngineConfig(**{k: v for k, v in (raw.get("engine") or {}).items() if k in known})
    units = [UnitSettings(**u) for u in raw["units"]]
    s = Settings(mode=raw.get("mode", "shadow"), model=raw["model"], engine=engine,
                 source=raw["source"], output=raw.get("output", {}), units=units, base=base)
    if s.mode not in ("shadow", "advisory"):
        raise ValueError("mode must be shadow or advisory")
    if s.source.get("type") not in ("opcua", "csv"):
        raise ValueError("source.type must be opcua or csv")
    if s.source.get("type") == "opcua" and s.source.get("time_source", "tag") not in ("tag", "clock"):
        raise ValueError("source.time_source must be tag or clock")
    names = [u.name for u in units]
    if len(names) != len(set(names)) or not names:
        raise ValueError("unit names must be unique and non-empty")
    if s.source.get("type") == "csv" and any(not u.csv for u in units):
        raise ValueError("every unit needs `csv:` when source.type is csv")
    return s


def secret(name):
    return os.environ.get(name)
