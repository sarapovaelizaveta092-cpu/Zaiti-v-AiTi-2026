"""v5 tests ported to v6 (need PyTorch). Artificial fixtures only, no real KS run.

python -m unittest -v tests/test_v6_torch.py
"""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
try:
    import torch
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("PyTorch is not installed")
from src.config import Config, CH, COND, FLOOR
from src.data_quality import (REQUIRED, VIB, read_data, quality, split_raw,
                               make_blocks, assert_disjoint_blocks)
from src.local_branch import LocalResidualBranch
from src.neural_branch import GroupAwareNet5, padded_history
from src.meta_judge import CalibratedMetaJudge, meta_features, cascade
from src.train_v6 import folds3, effective_batch_loss
from src.calibrate_and_eval_v6 import infer_frame
from src.drift import regime_envelope
from src.synthetic_faults import generate_anomaly


def fixture(n=330, start="2024-01-10"):
    """Not real telemetry; never used to report model quality."""
    t = np.arange(n, dtype=float)
    d = pd.DataFrame({c: 2.+.002*t+.03*np.sin(t/7.) for c in REQUIRED})
    d["N2"], d["T600"] = 12001.+.1*t, 50.+.001*t
    d["T1"], d["Qtg"], d["T4ср"] = 10.+.01*t, 400.+.2*t, 350.+.02*t
    d["VoГГ"] = 4.+.003*t
    d["dt"] = pd.date_range(start, periods=n, freq="min")
    d["row_id"] = np.arange(n)
    return d


def fixed_local(cfg):
    # Static numeric fixture. NOT fitted on any data, even in the tests.
    m = LocalResidualBranch(cfg)
    m.lmean, m.lscale, m.lcoef = np.zeros((6, 4)), np.ones((6, 4)), np.zeros((6, 4))
    m.lintercept, m.lcenter, m.lmad = np.zeros(6), np.zeros(6), np.ones(6)
    m.gmean, m.gscale, m.gcoef = np.zeros(4), np.ones(4), np.zeros((6, 4))
    m.gintercept, m.gcenter, m.gmad = np.zeros(6), np.zeros(6), np.ones(6)
    m.fitted = True
    return m


class V6TorchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.cfg = Config(train_range=("2024-01-01", "2025-01-01"),
                          cal_range=("2024-03-01", "2024-03-18"),
                          test_range=("2024-03-18", "2024-04-01"))
        self.d = fixture()
        self.local = fixed_local(self.cfg)

    def test_raw_rows_and_windows_do_not_overlap(self):
        d = pd.concat([fixture(600, s) for s in
                       ("2024-01-10", "2024-03-05", "2024-03-20")], ignore_index=True)
        d.row_id = np.arange(len(d))
        raw = split_raw(d, self.cfg)
        parts = {k: make_blocks(v, self.cfg, k)[0] for k, v in raw.items()}
        self.assertEqual([len(x) for x in parts.values()], [1, 1, 1])
        assert_disjoint_blocks(parts)
        sets = [set(v.row_id) for v in raw.values()]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])

    def test_window_overlap_is_rejected(self):
        d = fixture(600)
        with self.assertRaises(AssertionError):
            assert_disjoint_blocks({"train": [("a", d)], "test": [("b", d)]})

    def test_microbatch_gradients_preserve_effective_batch_objective(self):
        # Unequal anomaly counts per microbatch catch incorrect CE averaging.
        score = torch.linspace(-2., 2., 11, dtype=torch.float64, requires_grad=True)
        where = torch.arange(55, dtype=torch.float64).reshape(11, 5).div(17).requires_grad_()
        y = torch.linspace(0., 1., 11, dtype=torch.float64)
        group = torch.tensor([-100, -100, 2, 1, 3, -100, 4, -100, 0, -100, 1])
        count = int((group != -100).sum())
        full = effective_batch_loss(score, where, y, group, len(y), count)
        expected = torch.autograd.grad(full, (score, where), retain_graph=True)
        pieces = sum(effective_batch_loss(score[i:i+3], where[i:i+3], y[i:i+3],
                                         group[i:i+3], len(y), count)
                     for i in range(0, len(y), 3))
        got = torch.autograd.grad(pieces, (score, where))
        torch.testing.assert_close(full, pieces, rtol=1e-12, atol=1e-12)
        for a, b in zip(expected, got):
            torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)

    def test_nan_rejected(self):
        self.d.loc[150, "Fc4"] = np.nan
        self.assertEqual(quality(self.d).iloc[150], "nonfinite")

    def test_inf_rejected(self):
        self.d.loc[150, "T606"] = np.inf
        self.assertEqual(quality(self.d).iloc[150], "nonfinite")

    def test_N2_boundary(self):
        self.d.loc[150, "N2"] = 11000.
        self.assertEqual(quality(self.d).iloc[150], "outside_working_regime")

    def test_T600_boundary(self):
        self.d.loc[150, "T600"] = 30.
        self.assertEqual(quality(self.d).iloc[150], "T600_outside_envelope")

    def test_thirty_elapsed_minutes_stale(self):
        self.d.loc[:30, VIB] = 3.
        q = quality(self.d)
        self.assertEqual(q.iloc[29], "ok")
        self.assertEqual(q.iloc[30], "vibration_unchanged_30min")

    def test_quality_does_not_use_future(self):
        pd.testing.assert_series_equal(quality(self.d.iloc[:180]), quality(self.d).iloc[:180])

    def test_local_strict_prefix_causality(self):
        full, prefix = self.local.transform(self.d), self.local.transform(self.d.iloc[:220])
        for name in full:
            np.testing.assert_allclose(prefix[name], full[name][:220], rtol=0, atol=1e-12,
                                       equal_nan=True)

    def test_neural_prefix_causality(self):
        torch.manual_seed(7)
        net = GroupAwareNet5().eval()
        full = net.infer(self.d, self.local.transform(self.d), self.cfg)
        prefix = net.infer(self.d.iloc[:220], self.local.transform(self.d.iloc[:220]), self.cfg)
        np.testing.assert_allclose(prefix["nn_score"], full["nn_score"][:220],
                                   rtol=1e-5, atol=1e-6, equal_nan=True)
        np.testing.assert_array_equal(prefix["nn_group_idx"], full["nn_group_idx"][:220])

    def test_judge_prefix_causality(self):
        torch.manual_seed(8)
        net = GroupAwareNet5().eval()
        l = self.local.transform(self.d)
        raw = meta_features(l, net.infer(self.d, l, self.cfg))
        judge = CalibratedMetaJudge().eval()
        judge.scaler_fitted.fill_(True)  # static identity normalization, NOT fitted
        full, prefix = judge.infer(raw, self.cfg), judge.infer(raw[:250], self.cfg)
        self.assertEqual(int(np.flatnonzero(np.isfinite(full))[0]), 187)
        np.testing.assert_allclose(prefix, full[:250], rtol=1e-5, atol=1e-6, equal_nan=True)

    def test_short_segment_metadata_does_not_change_with_future(self):
        d = fixture(500)
        d.loc[230:, "dt"] += pd.Timedelta(minutes=2)
        torch.manual_seed(12)
        net = GroupAwareNet5().eval()
        judge = CalibratedMetaJudge().eval()
        judge.scaler_fitted.fill_(True)
        thresholds = {"thr_local_warn": 2., "thr_judge_warn": 3., "thr_judge_alarm": 4.}
        models = (self.local, net, judge)
        full = infer_frame(d, models, self.cfg, thresholds)
        prefix = infer_frame(d.iloc[:300].reset_index(drop=True), models, self.cfg, thresholds)
        pd.testing.assert_frame_equal(prefix, full.iloc[:300].reset_index(drop=True),
                                      check_exact=False, rtol=1e-5, atol=1e-6)

    def test_nn_start_at_minute120_and_history_ratio(self):
        torch.manual_seed(9)
        net = GroupAwareNet5().eval()
        r = net.infer(self.d, self.local.transform(self.d), self.cfg)
        self.assertTrue(np.isnan(r["nn_score"][:119]).all())
        self.assertTrue(np.isfinite(r["nn_score"][119]))
        self.assertAlmostEqual(r["nn_history_ratio"][119], 60/180)
        self.assertAlmostEqual(r["nn_history_ratio"][239], 1.)

    def test_alarm_never_comes_from_local_only(self):
        p = {"thr_local_warn": 2., "thr_judge_warn": 3., "thr_judge_alarm": 4.}
        result = cascade([np.nan, 0., 4., 5.], [100., 100., 100., 0.], p)
        np.testing.assert_array_equal(result["alarm"], [False, False, False, True])
        self.assertTrue(result["warning"][:3].all())
        self.assertFalse(result["alarm_ready"][0])

    def test_alarm_is_subset_of_warning(self):
        rng = np.random.default_rng(10)
        p = {"thr_local_warn": 1., "thr_judge_warn": 1., "thr_judge_alarm": 2.}
        x = cascade(rng.normal(size=200), rng.normal(size=200), p)
        self.assertFalse((x["alarm"] & ~x["warning"]).any())

    def test_padding_does_not_vote(self):
        torch.manual_seed(11)
        net = GroupAwareNet5().eval()
        x = torch.randn(2, 180, 26)
        y = x.clone()
        y[:, :120] = 100000.
        with torch.inference_mode():
            a, ag = net(x, [60, 60])
            z, zg = net(y, [60, 60])
        torch.testing.assert_close(a, z, rtol=0, atol=0)
        torch.testing.assert_close(ag, zg, rtol=0, atol=0)

    def test_gap_is_not_bridged(self):
        d = fixture(1200)
        d.loc[600:, "dt"] += pd.Timedelta(minutes=2)
        blocks, _, _ = make_blocks(d, self.cfg, "train")
        self.assertEqual(len(blocks), 2)
        assert_disjoint_blocks({"train": blocks})

    def test_safe_numeric_local_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"local_branch.npz"
            self.local.save(path)
            other = LocalResidualBranch.load(path, self.cfg)
            np.testing.assert_allclose(other.transform(self.d)["group_residuals"],
                                       self.local.transform(self.d)["group_residuals"],
                                       equal_nan=True, rtol=0, atol=0)

    def test_read_csv_rejects_duplicate_or_unsorted_times(self):
        for reverse in (False, True):
            d = fixture(20)
            if reverse:
                d = d.iloc[::-1]
            else:
                d.loc[1, "dt"] = d.loc[0, "dt"]
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp)/"input.csv"
                d.to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    read_data(path)

    def test_fold_isolation(self):
        blocks = [(str(i), None) for i in range(9)]
        seen = []
        for fit, val in folds3(blocks, 7):
            self.assertFalse({k for k, _ in fit} & {k for k, _ in val})
            seen.extend(k for k, _ in val)
        self.assertEqual(sorted(seen), [str(i) for i in range(9)])

    def test_synthetic_targets_and_baseline_untouched(self):
        for kind in (0, 1, 2, 3):
            x, y, group = generate_anomaly(self.d, kind, np.random.default_rng(kind))
            pd.testing.assert_frame_equal(x.iloc[:60], self.d.iloc[:60])
            self.assertTrue(((y >= 0) & (y <= 1)).all())
            self.assertTrue(np.isin(group, [-100, 0, 1, 2, 3, 4]).all())
            self.assertTrue((group[y == 0] == -100).all())
            if kind == 0:
                self.assertTrue((y == 0).all())


    def test_infer_frame_with_envelope_is_causal(self):
        d = fixture(400)
        torch.manual_seed(13)
        net = GroupAwareNet5().eval()
        judge = CalibratedMetaJudge().eval()
        judge.scaler_fitted.fill_(True)
        thresholds = {"thr_local_warn": 2., "thr_judge_warn": 3., "thr_judge_alarm": 4.}
        env = regime_envelope(d.iloc[:200])
        models = (self.local, net, judge)
        full = infer_frame(d, models, self.cfg, thresholds, env)
        prefix = infer_frame(d.iloc[:300].reset_index(drop=True), models, self.cfg, thresholds, env)
        pd.testing.assert_frame_equal(prefix, full.iloc[:300].reset_index(drop=True),
                                      check_exact=False, rtol=1e-5, atol=1e-6)
        self.assertTrue(full.regime_out_of_train_envelope.iloc[300:].all())

    def test_no_future_in_padded_history(self):
        f = np.arange(330*26, dtype=np.float32).reshape(330, 26)
        x = padded_history(f, 120, 60, self.cfg)
        np.testing.assert_array_equal(x[-60:], f[60:120])
        self.assertTrue((x[:120] == 0).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
