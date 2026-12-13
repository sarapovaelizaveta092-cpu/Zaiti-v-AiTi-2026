"""python -m unittest -v tests/test_cusum_stream.py  (из папки итоговой модели)"""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from cusum_stream import load_policy, CusumForget, apply


class Tests(unittest.TestCase):
    def setUp(self):
        self.p = load_policy()

    def test_policy_sha_and_values(self):
        self.assertEqual(self.p["lambda"], 0.99)
        self.assertEqual(self.p["k"], 1.0)

    def test_level_below_silent_never_alarms(self):
        c = CusumForget(self.p)
        lvl = c.silent_level()-0.01
        s, a = apply(np.full(20000, lvl), self.p)
        self.assertFalse(a.any())
        self.assertLess(np.nanmax(s), self.p["h"])

    def test_sustained_high_level_alarms_and_clears(self):
        x = np.r_[np.full(300, 0.), np.full(600, self.p["m0"])]
        s, a = apply(x, self.p)
        first = np.flatnonzero(a)[0]
        self.assertTrue(60 < first < 200)                    # оценка 0 → тревога примерно через 2 ч
        self.assertFalse(a[-1])                              # после возврата к норме тревога погасла

    def test_reset_on_missing(self):
        c = CusumForget(self.p)
        for _ in range(50):
            c.step(0.)
        self.assertEqual(c.step(float("nan")), (None, False))
        self.assertEqual(c.s, 0.)

    def test_causal(self):
        rng = np.random.default_rng(0)
        x = rng.normal(-2, 1, 3000)
        full, _ = apply(x, self.p)
        part, _ = apply(x[:1234], self.p)
        np.testing.assert_allclose(full[:1234], part)


if __name__ == "__main__":
    unittest.main()
