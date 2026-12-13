"""Решающее правило итоговой модели: CUSUM с забыванием по оценке мета-судьи v6.

    z_t = (judge_t - m0) / s0
    S_t = max(0, lam * S_(t-1) + z_t - k)        S = 0, если оценки нет (прогрев, перерыв)
    тревога: S_t > h

Параметры берутся из policy_cusum_stream.json (проверяется SHA-256). Только прошлое: S_t зависит
от judge_1..judge_t. Ровный уровень судьи ниже m0 + s0*(k + h*(1-lam)) тревоги не даёт никогда.
"""
from pathlib import Path
import hashlib
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent
POLICY = HERE/"policy_cusum_stream.json"


def load_policy(path=POLICY, verify=True):
    path = Path(path)
    if verify:
        digest = path.with_suffix(".sha256").read_text(encoding="ascii").strip()
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("policy_cusum_stream.json: SHA-256 mismatch")
    return json.loads(path.read_text(encoding="utf-8"))["parameters"]


class CusumForget:
    """Потоковый накопитель: один вызов step() на минуту."""

    def __init__(self, p):
        self.m0, self.s0, self.k = float(p["m0"]), float(p["s0"]), float(p["k"])
        self.lam, self.h = float(p["lambda"]), float(p["h"])
        self.s = 0.

    def reset(self):
        self.s = 0.

    def step(self, judge):
        if judge is None or not math.isfinite(judge):
            self.s = 0.
            return None, False
        self.s = max(0., self.lam*self.s+(judge-self.m0)/self.s0-self.k)
        return self.s, self.s > self.h

    def silent_level(self):
        """Ровный уровень судьи, ниже которого тревога не наступит никогда."""
        return self.m0+self.s0*(self.k+self.h*(1-self.lam))


def apply(judge_series, p):
    """Для массива оценок: (S, тревога) по минутам."""
    c = CusumForget(p)
    s, a = np.full(len(judge_series), np.nan), np.zeros(len(judge_series), bool)
    for i, v in enumerate(np.asarray(judge_series, float)):
        si, ai = c.step(v)
        if si is not None:
            s[i], a[i] = si, ai
    return s, a
