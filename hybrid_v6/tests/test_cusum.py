"""Тесты варианта CUSUM. PyTorch НЕ нужен. Искусственные данные, качество модели не оценивают.
python -m unittest -v tests/test_cusum.py
"""
import unittest
import numpy as np
from src.config import Config
from src.cusum import robust_reference, cusum, decide, calibrate, apply
from src.thresholds import select_thresholds, rate_per_100h


def normal_blocks(n_blocks, rng, n=600, ready_from=187):
    out = []
    for _ in range(n_blocks):
        s = np.full(n, np.nan)
        s[ready_from:] = rng.standard_normal(n-ready_from)
        out.append(s)
    return out


class CusumCoreTests(unittest.TestCase):
    def test_no_accumulation_inside_tolerance(self):
        x = np.full(500, .9)  # ниже m0 + k*s0 = 1
        self.assertEqual(np.nanmax(cusum(x, 0., 1., 1.)), 0.)

    def test_linear_growth_for_constant_shift(self):
        c = cusum(np.full(100, 3.), 0., 1., 1.)  # прирост 2 в минуту
        np.testing.assert_allclose(c, 2.*np.arange(1, 101))

    def test_reset_on_missing_score(self):
        x = np.full(50, 3.)
        x[20] = np.nan
        c = cusum(x, 0., 1., 1.)
        self.assertTrue(np.isnan(c[20]))
        self.assertAlmostEqual(c[21], 2.)  # накопление началось заново

    def test_no_future_dependence(self):
        rng = np.random.default_rng(3)
        x = rng.standard_normal(400)
        full = cusum(x, 0., 1., .5)
        for t in (10, 150, 399):
            np.testing.assert_array_equal(cusum(x[:t+1], 0., 1., .5), full[:t+1])

    def test_robust_reference_ignores_outliers(self):
        rng = np.random.default_rng(4)
        x = rng.standard_normal(5000)
        x[:50] = 1e6
        m0, s0 = robust_reference([x])
        self.assertLess(abs(m0), .1)
        self.assertLess(abs(s0-1.), .1)

    def test_alarm_implies_warning(self):
        thr = {"h_alarm": 5., "thr_judge_warn": 10., "thr_local_warn": 10.}
        c = np.array([0., 6., 7., np.nan])
        d = decide(c, np.zeros(4), np.zeros(4), thr)
        self.assertTrue(np.all(d["warning"][d["alarm"]]))
        self.assertFalse(d["alarm_ready"][3])


class CusumCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config().validate()
        self.rng = np.random.default_rng(1)

    def pool(self, n):
        js, ls = normal_blocks(n, self.rng), normal_blocks(n, self.rng)
        return [{"judge": j, "local": l} for j, l in zip(js, ls)]

    def test_rejects_test_or_ks_blocks(self):
        pool = self.pool(5)
        pool[0]["split"] = "КС-2"
        with self.assertRaises(ValueError):
            calibrate(pool, self.cfg)

    def test_warning_thresholds_equal_v6(self):
        pool = self.pool(120)
        thr, _ = calibrate(pool, self.cfg)
        base, _ = select_thresholds(pool, self.cfg)
        self.assertAlmostEqual(thr["thr_judge_warn"], base["thr_judge_warn"])
        self.assertAlmostEqual(thr["thr_local_warn"], base["thr_local_warn"])

    def test_alarm_rate_on_new_normal_is_near_budget(self):
        thr, _ = calibrate(self.pool(150), self.cfg)
        new = normal_blocks(300, self.rng)
        cs = [cusum(s, thr["cusum_m0"], thr["cusum_s0"], thr["cusum_k"]) for s in new]
        rate, _, _ = rate_per_100h(cs, thr["h_alarm"], self.cfg.event_merge_minutes)
        self.assertLess(rate, 3*self.cfg.budgets_events_per_100h["alarm"])

    def test_detects_small_persistent_shift_that_threshold_misses(self):
        thr, _ = calibrate(self.pool(150), self.cfg)
        s = np.full(600, np.nan)
        s[187:] = self.rng.standard_normal(413)*.3+1.5  # долгий сдвиг 1,5σ, без пиков
        _, d = apply(s, np.zeros(600), thr)
        self.assertTrue(d["alarm"].any())
        self.assertLess(np.nanmax(s), thr["thr_judge_alarm_v6"])  # обычный порог тревоги не достигнут


if __name__ == "__main__":
    unittest.main()
