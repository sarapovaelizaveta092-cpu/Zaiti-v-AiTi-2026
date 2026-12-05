"""v6 tests that need NO PyTorch: thresholds, event metrics, drift, baselines, config.

Artificial fixtures only; never used to report model quality.
python -m unittest -v tests/test_v6_core.py
"""
import inspect
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from src.config import Config, load_config, CH, COND
from src.thresholds import (conformal_threshold, evt_threshold, empirical_threshold,
                            select_thresholds, leave_one_month_out, poisson_upper,
                            event_count, rate_per_100h, flatten_report)
from src.metrics import evaluate_case, event_metrics, evaluate_cross_fold, minute_metrics
from src.drift import psi, channel_drift, interpret, envelope_flags, regime_envelope
from src.baselines import oof_baseline_scores


def normal_blocks(n_blocks, rng, n=600, ready_from=187, shift=0.):
    out = []
    for _ in range(n_blocks):
        s = np.full(n, np.nan)
        s[ready_from:] = rng.standard_normal(n-ready_from)+shift
        out.append(s)
    return out


class ThresholdTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config().validate()
        self.rng = np.random.default_rng(1)

    def test_conformal_block_exceedance_is_bounded(self):
        # Many repetitions: fraction of NEW blocks whose max exceeds t <= alpha (+ noise).
        exceed, alpha = [], None
        for rep in range(60):
            cal = normal_blocks(150, self.rng)
            res = conformal_threshold(cal, target=1.)
            alpha = res["alpha_per_block"]
            new = normal_blocks(150, self.rng)
            exceed.append(np.mean([np.nanmax(s) > res["threshold"] for s in new]))
        self.assertLessEqual(np.mean(exceed), alpha+.015)

    def test_conformal_reports_too_few_blocks(self):
        res = conformal_threshold(normal_blocks(5, self.rng), target=1.)
        self.assertEqual(res["status"], "TOO_FEW_BLOCKS_FOR_ALPHA")

    def test_evt_threshold_monotone_in_target(self):
        blocks = normal_blocks(150, self.rng)
        t1 = evt_threshold(blocks, 1., 30)["threshold"]
        t5 = evt_threshold(blocks, 5., 30)["threshold"]
        self.assertGreater(t1, t5)

    def test_evt_extrapolates_beyond_sample_maximum_for_tiny_target(self):
        blocks = normal_blocks(100, self.rng)
        mx = max(np.nanmax(s) for s in blocks)
        self.assertGreater(evt_threshold(blocks, .01, 30)["threshold"], mx)

    def test_empirical_uses_exact_values_not_coarse_grid(self):
        blocks = normal_blocks(40, self.rng)
        res = empirical_threshold(blocks, 1., 30)
        rate, _, _ = rate_per_100h(blocks, res["threshold"], 30)
        self.assertLessEqual(rate, 1.)
        # The next lower observed value must violate the budget (smallest feasible).
        x = np.unique(np.concatenate([s[np.isfinite(s)] for s in blocks]))
        lower = x[np.searchsorted(x, res["threshold"])-1]
        self.assertGreater(rate_per_100h(blocks, lower, 30)[0], 1.)

    def test_policy_alarm_judge_only_and_warn_le_alarm(self):
        pool = [{"block": i, "month": 1+i % 3, "split": "train_oof",
                 "judge": j, "local": l} for i, (j, l) in
                enumerate(zip(normal_blocks(120, self.rng), normal_blocks(120, self.rng)))]
        thr, report = select_thresholds(pool, self.cfg)
        self.assertLessEqual(thr["thr_judge_warn"], thr["thr_judge_alarm"])
        self.assertLessEqual(report["warning_union"]["rate_per_100h"],
                             self.cfg.budgets_events_per_100h["warning"])
        self.assertFalse(flatten_report(report).empty)

    def test_policy_rejects_test_blocks(self):
        pool = [{"block": "x", "month": 3, "split": "test_00001",
                 "judge": np.zeros(600), "local": np.zeros(600)}]
        with self.assertRaises(ValueError):
            select_thresholds(pool, self.cfg)

    def test_calibration_api_has_no_test_or_KS_argument(self):
        self.assertEqual(list(inspect.signature(select_thresholds).parameters), ["pool", "cfg"])

    def test_lomo_reveals_seasonal_shift(self):
        pool = [{"block": i, "month": 1, "judge": s, "local": s} for i, s in
                enumerate(normal_blocks(80, self.rng))]
        pool += [{"block": 100+i, "month": 5, "judge": s, "local": s} for i, s in
                 enumerate(normal_blocks(80, self.rng, shift=1.5))]
        lomo = leave_one_month_out(pool, self.cfg)
        may = lomo[lomo.held_month == 5].iloc[0]
        self.assertGreater(may.rate_conformal, self.cfg.budgets_events_per_100h["alarm"])

    def test_poisson_upper_nonzero_for_zero_events(self):
        self.assertAlmostEqual(poisson_upper(0, 100), 2.9957, places=3)
        self.assertGreater(poisson_upper(0, 160), 0)

    def test_event_count_merges_within_gap(self):
        f = np.zeros(200, bool)
        f[[10, 30, 80]] = True
        self.assertEqual(event_count(f, 30), 2)


class MetricTests(unittest.TestCase):
    def test_case_detection_delay_and_false_events(self):
        y = np.zeros(600)
        y[300:] = .5
        s = np.full(600, np.nan)
        s[187:] = 0.
        s[200:205] = 5.  # false event before onset
        s[320:330] = 5.  # detection 20 minutes after onset
        r = evaluate_case(s, y, 1., 30)
        self.assertTrue(r["detected"])
        self.assertEqual(r["delay"], 20.)
        self.assertEqual(r["false_events"], 1)
        self.assertEqual(r["normal_ready_minutes"], 300-187)

    def test_alarm_continuing_across_onset_counts_as_false_and_detected(self):
        y = np.zeros(600)
        y[300:] = .5
        s = np.zeros(600)
        s[290:320] = 5.
        r = evaluate_case(s, y, 1., 30)
        self.assertEqual(r["false_events"], 1)
        self.assertEqual(r["delay"], 0.)

    def test_event_metrics_and_cross_fold(self):
        rng = np.random.default_rng(3)
        scores, ys, kinds, folds = [], [], [], []
        for i in range(60):
            k = i % 4
            y = np.zeros(600)
            s = np.full(600, np.nan)
            s[187:] = rng.standard_normal(413)
            if k:
                y[300:] = 1.
                s[300:] += 6.
            scores.append(s), ys.append(y), kinds.append(k), folds.append(i % 3)
        m = event_metrics(scores, ys, np.array(kinds), 3., 30)
        self.assertGreater(m[m.kind == -1].event_recall.iloc[0], .95)
        cfg = Config().validate()
        cross = evaluate_cross_fold(scores, ys, np.array(kinds), np.array(folds), cfg, "x")
        self.assertIn(-1, cross.kind.tolist())
        mm = minute_metrics(scores, ys, np.array(kinds))
        self.assertTrue((mm.minute_auc > .9).all())


class DriftTests(unittest.TestCase):
    def test_psi_zero_for_same_and_large_for_shift(self):
        rng = np.random.default_rng(4)
        a = rng.normal(size=5000)
        self.assertLess(psi(a, rng.normal(size=5000)), .02)
        self.assertGreater(psi(a, rng.normal(2., 1., 5000)), .25)

    def test_interpret_regime_vs_vibration(self):
        rng = np.random.default_rng(5)
        cols = COND+CH
        ref = pd.DataFrame(rng.normal(size=(3000, len(cols))), columns=cols)
        regime = ref.copy()
        regime[COND] += 3.
        vib = ref.copy()
        vib[CH] += 3.
        t = pd.concat([channel_drift(ref, regime, cols, label="regime"),
                       channel_drift(ref, vib, cols, label="vib")])
        s = interpret(t).set_index("comparison").verdict
        self.assertIn("режима", s["regime"])
        self.assertIn("вибрации", s["vib"])
        local = ref.copy()
        local["Fc3"] += 4.
        s2 = interpret(channel_drift(ref, local, cols, label="local")).set_index("comparison").verdict
        self.assertIn("Fc3", s2["local"])

    def test_envelope_flags_are_rowwise(self):
        cols = COND+CH
        ref = pd.DataFrame(np.zeros((100, len(cols))), columns=cols)
        ref.iloc[:, :] = np.linspace(0, 1, 100)[:, None]
        env = regime_envelope(ref)
        cur = ref.iloc[40:43].reset_index(drop=True)
        cur.loc[1, "N2"] = 10.
        regime, vib = envelope_flags(cur, env)
        self.assertEqual(regime.tolist(), [False, True, False])
        self.assertFalse(vib.any())


class BaselineTests(unittest.TestCase):
    def test_baselines_out_of_fold_and_ranked(self):
        rng = np.random.default_rng(6)
        n, T = 24, 600
        kind = np.array([i % 4 for i in range(n)])
        fold = np.array([i % 3 for i in range(n)])
        raw = rng.normal(size=(n, T, 9)).astype(np.float32)
        y = np.zeros((n, T), np.float32)
        for i in range(n):
            if kind[i]:
                y[i, 300:] = 1.
                raw[i, 300:, [0, 1, 2]] += 5.
        oof = {"raw": raw, "y": y, "kind": kind, "fold": fold}
        cfg = Config().validate()
        s = oof_baseline_scores(oof, cfg, ["iforest", "pca", "gbm"])
        for m, arrays in s.items():
            self.assertEqual(len(arrays), n)
            self.assertTrue(np.isnan(arrays[0][:cfg.start_minute-1]).all())
            mm = minute_metrics(arrays, list(y), kind, m)
            self.assertGreater(mm.minute_auc.mean(), .8, m)


class ConfigTests(unittest.TestCase):
    def test_v5_config_loads_with_defaults(self):
        v5 = {"seed": 1, "calibration_grid": 201, "warning_grid": 41,
              "train_range": ["2024-01-01", "2025-01-01"]}
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)/"training_config.json"
            p.write_text(json.dumps(v5))
            cfg = load_config(p)
        self.assertEqual(cfg.seed, 1)
        self.assertEqual(cfg.train_range, ("2024-01-01", "2025-01-01"))
        self.assertEqual(cfg.calibration_method, "max_evt_conformal")

    def test_invalid_method_rejected(self):
        with self.assertRaises(ValueError):
            Config(calibration_method="magic").validate()


if __name__ == "__main__":
    unittest.main(verbosity=2)
