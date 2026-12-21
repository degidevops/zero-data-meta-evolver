"""Unit test JEPA-T1 — logika keputusan murni-Python (`src/jepa_t1.py`).

Jalankan: `python -m unittest discover -s tests -p "test_*.py"` dari root repo.
Semua test di sini TANPA torch/GPU (murni Python) — matematika tensor diuji via
smoke Colab (spec §4.6); di sini yang diuji: jadwal lambda, komposisi loss
skalar, monitor kolaps, monitor konflik gradien, dan parser config.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.jepa_t1 import (  # noqa: E402
    lambda_schedule,
    compose_jepa_loss,
    CollapseMonitor,
    GradientConflictMonitor,
    DEFAULT_JEPA_T1,
    parse_jepa_t1_config,
)


class TestLambdaSchedule(unittest.TestCase):
    # Pakai warmup_frac biner-exact (0.0/0.25/0.5) utk test batas agar bebas
    # artefak floating-point; default 0.2 diuji di titik tengah yang jelas.

    def test_warmup_returns_zero(self):
        # warmup_end = 0.25*100 = 25.0 (exact); step 0 & 24 masih warmup.
        self.assertEqual(lambda_schedule(0, 100, 0.25, 0.1), 0.0)
        self.assertEqual(lambda_schedule(24, 100, 0.25, 0.1), 0.0)

    def test_at_warmup_end_is_zero(self):
        # step == warmup_end -> progress 0 -> lambda 0.
        self.assertEqual(lambda_schedule(25, 100, 0.25, 0.1), 0.0)

    def test_ramp_midpoint(self):
        # warmup_end=50 (0.5*100), step 75 -> progress 0.5 -> 0.05.
        self.assertAlmostEqual(lambda_schedule(75, 100, 0.5, 0.1), 0.05, places=9)

    def test_end_reaches_lambda_max(self):
        self.assertAlmostEqual(lambda_schedule(100, 100, 0.5, 0.1), 0.1, places=9)

    def test_beyond_total_clamps(self):
        self.assertAlmostEqual(lambda_schedule(150, 100, 0.5, 0.1), 0.1, places=9)
        self.assertAlmostEqual(lambda_schedule(10**9, 100, 0.5, 0.1), 0.1, places=9)

    def test_no_warmup_linear_from_start(self):
        # warmup 0 -> ramp penuh sejak step 0.
        self.assertAlmostEqual(lambda_schedule(0, 100, 0.0, 0.1), 0.0, places=9)
        self.assertAlmostEqual(lambda_schedule(50, 100, 0.0, 0.1), 0.05, places=9)
        self.assertAlmostEqual(lambda_schedule(100, 100, 0.0, 0.1), 0.1, places=9)

    def test_default_warmup_frac_interior(self):
        # default 0.2: step 60/100 -> progress ~0.5 -> ~0.05 (titik tengah jelas).
        self.assertAlmostEqual(lambda_schedule(60, 100, 0.2, 0.1), 0.05, places=6)
        self.assertEqual(lambda_schedule(10, 100, 0.2, 0.1), 0.0)  # masih warmup

    def test_negative_step_clamps_to_warmup(self):
        self.assertEqual(lambda_schedule(-5, 100, 0.25, 0.1), 0.0)

    def test_zero_total_degenerate_returns_lambda_max(self):
        self.assertEqual(lambda_schedule(0, 0, 0.2, 0.1), 0.1)
        self.assertEqual(lambda_schedule(0, None, 0.2, 0.1), 0.1)

    def test_monotonic_nondecreasing(self):
        vals = [lambda_schedule(s, 100, 0.25, 0.1) for s in range(0, 101, 5)]
        for a, b in zip(vals, vals[1:]):
            self.assertLessEqual(a, b + 1e-12)

    def test_validation_warmup_frac(self):
        with self.assertRaises(ValueError):
            lambda_schedule(0, 100, 1.0, 0.1)   # >= 1
        with self.assertRaises(ValueError):
            lambda_schedule(0, 100, -0.1, 0.1)  # < 0

    def test_validation_lambda_max(self):
        with self.assertRaises(ValueError):
            lambda_schedule(0, 100, 0.2, -0.1)


class TestComposeJepaLoss(unittest.TestCase):
    def test_basic(self):
        self.assertAlmostEqual(compose_jepa_loss(0.2, 0.5, 0.1), 0.25, places=9)

    def test_default_lambda_vicreg(self):
        self.assertAlmostEqual(compose_jepa_loss(0.2, 0.5), 0.25, places=9)

    def test_zero_vicreg_ignores_reg(self):
        self.assertAlmostEqual(compose_jepa_loss(0.3, 999.0, 0.0), 0.3, places=9)

    def test_cosine_part_is_one_minus_sim(self):
        # cosine_val di sini sudah (1 - cos); 0.0 berarti representasi sejajar.
        self.assertAlmostEqual(compose_jepa_loss(0.0, 0.0, 0.1), 0.0, places=9)


class TestCollapseMonitor(unittest.TestCase):
    def test_first_record_sets_baseline_no_alert(self):
        m = CollapseMonitor(std_alert_frac=0.5, consecutive=2)
        st = m.record(0.5, 0.5, 0.5)
        self.assertFalse(st["alert"])
        self.assertFalse(st["rollback"])
        self.assertEqual(st["n_recorded"], 1)
        self.assertEqual(st["baseline_a"], 0.5)
        self.assertEqual(st["consecutive_alert"], 0)

    def test_stable_no_alert(self):
        m = CollapseMonitor()
        for _ in range(5):
            st = m.record(0.5, 0.5, 0.5)
        self.assertFalse(st["alert"])
        self.assertFalse(st["rollback"])

    def test_single_drop_alerts_not_rollback(self):
        m = CollapseMonitor(std_alert_frac=0.5, consecutive=2)
        m.record(1.0, 1.0, 1.0)              # baseline
        st = m.record(0.4, 1.0, 1.0)          # 0.4 < 0.5*1.0 -> alert
        self.assertTrue(st["alert"])
        self.assertFalse(st["rollback"])      # baru 1 interval beruntun
        self.assertEqual(st["consecutive_alert"], 1)

    def test_two_consecutive_rollback(self):
        m = CollapseMonitor(std_alert_frac=0.5, consecutive=2)
        m.record(1.0, 1.0, 1.0)
        m.record(0.4, 1.0, 1.0)
        st = m.record(0.3, 1.0, 1.0)          # alert ke-2 beruntun
        self.assertTrue(st["alert"])
        self.assertTrue(st["rollback"])
        self.assertEqual(st["consecutive_alert"], 2)

    def test_any_dim_collapsing_alerts(self):
        m = CollapseMonitor()
        m.record(1.0, 1.0, 1.0)
        st = m.record(1.0, 1.0, 0.4)          # hanya z_pred kolaps
        self.assertTrue(st["alert"])

    def test_recovery_resets_streak(self):
        m = CollapseMonitor(std_alert_frac=0.5, consecutive=2)
        m.record(1.0, 1.0, 1.0)
        m.record(0.4, 1.0, 1.0)               # alert 1
        st = m.record(0.9, 1.0, 1.0)          # pulih -> streak reset
        self.assertFalse(st["alert"])
        self.assertFalse(st["rollback"])
        self.assertEqual(st["consecutive_alert"], 0)

    def test_baseline_zero_never_alerts(self):
        # baseline 0 -> dim tak bisa dibandingkan -> hindari false-positive.
        m = CollapseMonitor()
        m.record(0.0, 0.0, 0.0)
        st = m.record(0.0, 0.0, 0.0)
        self.assertFalse(st["alert"])

    def test_custom_alert_frac(self):
        m = CollapseMonitor(std_alert_frac=0.8)
        m.record(1.0, 1.0, 1.0)
        st = m.record(0.7, 1.0, 1.0)          # 0.7 < 0.8 -> alert
        self.assertTrue(st["alert"])

    def test_boundary_exactly_at_frac_no_alert(self):
        # std == frac*baseline (bukan "<") -> TIDAK alert.
        m = CollapseMonitor(std_alert_frac=0.5)
        m.record(1.0, 1.0, 1.0)
        st = m.record(0.5, 1.0, 1.0)          # 0.5 == 0.5*1.0 -> tidak <
        self.assertFalse(st["alert"])

    def test_reset(self):
        m = CollapseMonitor()
        m.record(1.0, 1.0, 1.0)
        m.record(0.4, 1.0, 1.0)
        m.reset()
        st = m.record(0.9, 0.9, 0.9)          # baseline baru ronde ini
        self.assertEqual(st["baseline_a"], 0.9)  # baseline terisi ulang
        self.assertFalse(st["alert"])
        self.assertFalse(st["rollback"])
        self.assertEqual(st["n_recorded"], 1)

    def test_validation(self):
        with self.assertRaises(ValueError):
            CollapseMonitor(std_alert_frac=0.0)
        with self.assertRaises(ValueError):
            CollapseMonitor(std_alert_frac=1.5)
        with self.assertRaises(ValueError):
            CollapseMonitor(consecutive=0)


class TestGradientConflictMonitor(unittest.TestCase):
    def test_first_record(self):
        m = GradientConflictMonitor(consecutive=3)
        st = m.record(0.5)
        self.assertAlmostEqual(st["latest_cosine"], 0.5)
        self.assertEqual(st["negative_streak"], 0)
        self.assertFalse(st["persistent_conflict"])
        self.assertEqual(st["n_recorded"], 1)

    def test_three_negative_persistent(self):
        m = GradientConflictMonitor(consecutive=3)
        m.record(-0.1)
        st = m.record(-0.2)
        self.assertFalse(st["persistent_conflict"])   # streak 2 < 3
        st = m.record(-0.3)
        self.assertTrue(st["persistent_conflict"])     # streak 3 >= 3

    def test_positive_resets_streak(self):
        m = GradientConflictMonitor(consecutive=2)
        m.record(-0.1)
        m.record(-0.2)                                # streak 2 -> persistent
        st = m.record(0.5)                            # positif -> reset
        self.assertEqual(st["negative_streak"], 0)
        self.assertFalse(st["persistent_conflict"])

    def test_mean_cosine(self):
        m = GradientConflictMonitor()
        m.record(0.2)
        st = m.record(-0.2)
        self.assertAlmostEqual(st["mean_cosine"], 0.0, places=9)

    def test_reset(self):
        m = GradientConflictMonitor()
        m.record(-0.5)
        m.reset()
        st = m.record(0.5)
        self.assertEqual(st["n_recorded"], 1)
        self.assertEqual(st["negative_streak"], 0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            GradientConflictMonitor(consecutive=0)


class TestParseJepaT1Config(unittest.TestCase):
    def test_defaults(self):
        cfg = parse_jepa_t1_config(None)
        self.assertEqual(cfg["enabled"], False)
        self.assertAlmostEqual(cfg["lambda_max"], 0.1)
        self.assertAlmostEqual(cfg["warmup_frac"], 0.2)
        self.assertAlmostEqual(cfg["lambda_vicreg"], 0.1)
        self.assertAlmostEqual(cfg["zeta"], 1.0)
        self.assertEqual(cfg["mode"], "views")
        self.assertAlmostEqual(cfg["std_alert_frac"], 0.5)
        self.assertEqual(cfg["collapse_consecutive"], 2)
        self.assertEqual(cfg["grad_conflict_consecutive"], 3)
        self.assertEqual(cfg["std_log_every"], 5)

    def test_flat_override(self):
        cfg = parse_jepa_t1_config({"lambda_max": 0.3, "enabled": True})
        self.assertAlmostEqual(cfg["lambda_max"], 0.3)
        self.assertTrue(cfg["enabled"])
        # sisanya default
        self.assertAlmostEqual(cfg["warmup_frac"], 0.2)

    def test_nested_vicreg(self):
        cfg = parse_jepa_t1_config({"vicreg": {"lambda": 0.2, "zeta": 2.0}})
        self.assertAlmostEqual(cfg["lambda_vicreg"], 0.2)
        self.assertAlmostEqual(cfg["zeta"], 2.0)

    def test_nested_beats_flat_alias(self):
        cfg = parse_jepa_t1_config({"lambda_vicreg": 0.9, "vicreg": {"lambda": 0.2}})
        self.assertAlmostEqual(cfg["lambda_vicreg"], 0.2)  # nested menang

    def test_flat_vicreg_alias(self):
        cfg = parse_jepa_t1_config({"lambda_vicreg": 0.5, "zeta": 3.0})
        self.assertAlmostEqual(cfg["lambda_vicreg"], 0.5)
        self.assertAlmostEqual(cfg["zeta"], 3.0)

    def test_unknown_keys_ignored(self):
        cfg = parse_jepa_t1_config({"foo": 1, "bar": "x"})
        self.assertNotIn("foo", cfg)
        self.assertNotIn("bar", cfg)
        self.assertEqual(cfg["mode"], "views")  # default utuh

    def test_type_coercion(self):
        cfg = parse_jepa_t1_config({"collapse_consecutive": "4", "std_log_every": 10.0})
        self.assertIsInstance(cfg["collapse_consecutive"], int)
        self.assertEqual(cfg["collapse_consecutive"], 4)
        self.assertIsInstance(cfg["std_log_every"], int)

    def test_mode_stp_allowed(self):
        cfg = parse_jepa_t1_config({"mode": "stp"})
        self.assertEqual(cfg["mode"], "stp")

    def test_validation_warmup_frac(self):
        with self.assertRaises(ValueError):
            parse_jepa_t1_config({"warmup_frac": 1.0})
        with self.assertRaises(ValueError):
            parse_jepa_t1_config({"warmup_frac": -0.1})

    def test_validation_lambda_max(self):
        with self.assertRaises(ValueError):
            parse_jepa_t1_config({"lambda_max": -0.1})

    def test_validation_std_alert_frac(self):
        with self.assertRaises(ValueError):
            parse_jepa_t1_config({"std_alert_frac": 0.0})
        with self.assertRaises(ValueError):
            parse_jepa_t1_config({"std_alert_frac": 1.5})

    def test_validation_mode(self):
        with self.assertRaises(ValueError):
            parse_jepa_t1_config({"mode": "bogus"})

    def test_validation_vicreg_negative(self):
        with self.assertRaises(ValueError):
            parse_jepa_t1_config({"vicreg": {"lambda": -0.1}})

    def test_validation_vicreg_not_dict(self):
        with self.assertRaises(ValueError):
            parse_jepa_t1_config({"vicreg": 5})

    def test_default_dict_matches_parsed_defaults(self):
        # DEFAULT_JEPA_T1 harus identik dgn hasil parse(None) utk semua key.
        parsed = parse_jepa_t1_config(None)
        for k, v in DEFAULT_JEPA_T1.items():
            self.assertIn(k, parsed)
            self.assertEqual(parsed[k], v, f"key {k!r} beda")


if __name__ == "__main__":
    unittest.main(verbosity=2)