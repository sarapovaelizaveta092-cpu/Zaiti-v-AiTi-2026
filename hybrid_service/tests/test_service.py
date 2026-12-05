"""Service tests (no PyTorch, no asyncua needed). python -m unittest discover -s tests -t .

The key test compares the NumPy backend with outputs the ORIGINAL PyTorch v5 model
produced on КС-1 (tests/reference_v5_pytorch_КС-1.csv, copied from hybrid_v5 outputs).
"""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from service.bundle import ModelBundle
from service.engine import StreamingEngine, EngineConfig, replay, health_index
from service.alarms import AlarmManager
from service.journal import Journal
from service.settings import load_settings
from service.ptload import load_state_dict
from service.core.data_quality import read_data, episode_segments

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT/"models"/"v5"
KS1 = ROOT/"data"/"КС-1.csv.gz"


class BundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Block-policy thresholds: the PyTorch reference used them.
        cls.bundle = ModelBundle(MODELS, use_streaming_thresholds=False)
        cls.ks1 = read_data(KS1)

    def test_state_dict_loader(self):
        s = load_state_dict(MODELS/"net5.pt")
        self.assertEqual(sum(v.size for v in s.values()), 20714)
        self.assertEqual(s["gru.weight_ih_l0"].shape, (144, 48))

    def test_numpy_backend_equals_pytorch_v5(self):
        ref = pd.read_csv(Path(__file__).parent/"reference_v5_pytorch_КС-1.csv",
                          parse_dates=["dt"]).set_index("dt")
        got = pd.concat([self.bundle.score(seg) for _, seg in
                         episode_segments(self.ks1, self.bundle.cfg)]).set_index("dt")
        for c in ("local_score", "nn_score", "judge_score"):
            r, g = ref.loc[got.index, c], got[c]
            self.assertTrue((r.notna() == g.notna()).all(), c)
            self.assertLess(np.nanmax(np.abs(r-g)), 1e-4, c)
        self.assertTrue((ref.loc[got.index, "alarm"].astype(bool) == got.alarm).all())

    def test_tail_scoring_equals_full(self):
        seg = episode_segments(self.ks1, self.bundle.cfg)[0][1].iloc[:360]
        full = self.bundle.score(seg).iloc[-5:].reset_index(drop=True)
        tail = self.bundle.score(seg, tail=5)
        for c in ("judge_score", "nn_score", "local_score"):
            np.testing.assert_allclose(full[c], tail[c], atol=1e-5)  # float32 batching

    def test_streaming_thresholds_loaded_and_bound_to_policy(self):
        b = ModelBundle(MODELS)
        self.assertIn("streaming", b.threshold_source)
        self.assertGreater(b.thresholds["thr_judge_alarm"], self.bundle.thresholds["thr_judge_alarm"])
        self.assertLessEqual(b.thresholds["thr_judge_warn"], b.thresholds["thr_judge_alarm"])

    def test_tampered_model_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for f in MODELS.iterdir():
                (Path(tmp)/f.name).write_bytes(f.read_bytes())
            (Path(tmp)/"judge5.pt").write_bytes((MODELS/"judge5.pt").read_bytes()+b"x")
            with self.assertRaises(ValueError):
                ModelBundle(tmp)


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = ModelBundle(MODELS, use_streaming_thresholds=False)
        cls.ks1 = read_data(KS1).drop(columns="row_id")

    def test_streaming_equals_batch_on_sliding_block(self):
        cfg = EngineConfig(block_minutes=200, freeze_on_warning=False)
        out = replay(self.ks1.iloc[:330], self.bundle, "u", cfg)
        ok = self.ks1.iloc[:330].reset_index(drop=True)
        for i in (250, 300, 329):
            direct = self.bundle.score(ok.iloc[i-199:i+1].reset_index(drop=True)).iloc[-1]
            got = out.set_index("dt").loc[ok.dt.iloc[i]]
            self.assertAlmostEqual(got.judge_score, direct.judge_score, places=6)
            self.assertAlmostEqual(got.local_score, direct.local_score, places=9)

    def test_no_future_used(self):
        a = replay(self.ks1.iloc[:300], self.bundle, "u")
        b = replay(self.ks1, self.bundle, "u").iloc[:len(a)]
        pd.testing.assert_series_equal(a.judge_score, b.judge_score)

    def test_gap_and_bad_status_reset(self):
        eng = StreamingEngine(self.bundle, "u")
        rows = self.ks1.to_dict("records")
        for r in rows[:200]:
            eng.step(r)
        out = eng.step(rows[200], bad_tags=["Fc2"])
        self.assertEqual(out["state"], "unavailable")
        self.assertEqual(eng.block_len, 0)
        r = dict(rows[205])
        out = eng.step(r)
        self.assertEqual(out["state"], "warming_up")
        self.assertEqual(out["block_minutes"], 1)
        r = dict(rows[206])
        r["dt"] = r["dt"]+pd.Timedelta(minutes=10)
        eng.step(r)
        self.assertEqual(eng.resets, 2)

    def test_duplicate_minute_ignored(self):
        eng = StreamingEngine(self.bundle, "u")
        r = self.ks1.to_dict("records")[0]
        self.assertIsNotNone(eng.step(r))
        self.assertIsNone(eng.step(r))

    def test_baseline_freezes_during_alarm(self):
        out = replay(self.ks1, self.bundle, "u")
        alarm = out[out.state == "alarm"]
        self.assertTrue(len(alarm) > 0)
        self.assertTrue(alarm.baseline_frozen.all())
        self.assertGreater(out.block_minutes.max(), 360)

    def test_block_bounds_validated(self):
        with self.assertRaises(ValueError):
            StreamingEngine(self.bundle, "u", EngineConfig(block_minutes=100))

    def test_health_index(self):
        self.assertAlmostEqual(health_index(0.), 50.)
        self.assertIsNone(health_index(float("nan")))


class AlarmJournalTests(unittest.TestCase):
    def test_lifecycle(self):
        m = AlarmManager(30)
        t = pd.Timestamp("2024-01-01 10:00")
        ev = m.update({"unit": "u", "dt": t, "state": "alarm", "suspected_group": "Суфлёр"})
        self.assertEqual(ev[0]["event"], "raised")
        self.assertTrue(m.tags("u")["AlarmActive"])
        self.assertFalse(m.tags("u")["AlarmAcked"])
        self.assertEqual(m.update({"unit": "u", "dt": t+pd.Timedelta(minutes=10), "state": "normal"}), [])
        ev = m.update({"unit": "u", "dt": t+pd.Timedelta(minutes=31), "state": "normal"})
        self.assertEqual(ev[0]["event"], "cleared")
        m.ack("u")
        self.assertFalse(m.tags("u")["AlarmActive"])
        m.shelve("u", 5)
        self.assertTrue(m.tags("u")["AlarmShelved"])

    def test_journal_feedback(self):
        with tempfile.TemporaryDirectory() as tmp:
            j = Journal(Path(tmp)/"j.sqlite")
            j.output({"unit": "u", "dt": pd.Timestamp("2024-01-01"), "state": "normal",
                      "judge_score": -2., "local_score": 1., "nn_score": -3., "health_index": 88.})
            j.feedback("u", "2024-01-01", "false_alarm", "x")
            with self.assertRaises(ValueError):
                j.feedback("u", "2024-01-01", "maybe")
            self.assertEqual(j.history("u")[0]["state"], "normal")
            j.db.close()


class ArchiveTests(unittest.TestCase):
    def test_archive_snapshot_list_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            j = Journal(Path(tmp)/"j.sqlite")
            t0 = pd.Timestamp("2024-01-01 10:00")
            for m in range(120):
                j.output({"unit": "u", "dt": t0+pd.Timedelta(minutes=m), "state": "alarm" if 50 <= m < 70 else "normal",
                          "judge_score": .1, "local_score": 1., "nn_score": 0., "health_index": 50., "ch_Fc2": .2})
            item_id = j.archive_add("u", "Тревога", t0+pd.Timedelta(minutes=50), t0+pd.Timedelta(minutes=69),
                                    t0+pd.Timedelta(minutes=20), t0+pd.Timedelta(minutes=100), "a", "Суфлёр", 120.)
            listed = j.archive_list("u")
            self.assertEqual(len(listed), 1)
            self.assertNotIn("rows", listed[0])
            item = j.archive_get(item_id)
            self.assertEqual(len(item["rows"]), 81)
            self.assertEqual(item["rows"][0]["ch_Fc2"], .2)
            item = j.archive_update(item_id, verdict="sensor_fault", status="closed", note="датчик Fцс заменён")
            self.assertEqual(item["status"], "closed")
            self.assertEqual(len(item["notes"]), 3)
            with self.assertRaises(ValueError):
                j.archive_add("u", "x", t0, t0, t0+pd.Timedelta(days=5), t0+pd.Timedelta(days=6))
            with self.assertRaises(ValueError):
                j.archive_update(item_id, verdict="maybe")
            j.db.close()


class SettingsTests(unittest.TestCase):
    def test_configs_load(self):
        for name in ("service.yaml", "demo_csv.yaml", "docker.yaml"):
            s = load_settings(ROOT/"config"/name)
            self.assertTrue(s.units)
        s = load_settings(ROOT/"config"/"service.yaml")
        self.assertEqual(s.units[0].node("Fc2"), "ns=2;s=ГПА-1.Fc2")
        self.assertEqual(s.mode, "shadow")


if __name__ == "__main__":
    unittest.main(verbosity=2)
