"""Unit test src/probe_fresh.py — HANYA logika murni (tanpa torch).

Cakupan: estimator pass@k unbiased, seed guard, sampling tugas segar,
agregasi summarize, baca pass rate historis, proyeksi gate §3.3,
resolusi adapter terbaru. Jalankan: python -m unittest discover -s tests -p "test_*.py"
"""
import json
import math
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import probe_fresh as pf


def _ref_pass_at_k(n, c, k):
    """Formula alternatif (produk) untuk cross-check unbiased estimator."""
    if n <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    prod = 1.0
    for i in range(k):
        prod *= (n - c - i) / (n - i)
    return 1.0 - prod


class TestUnbiasedPassAtK(unittest.TestCase):
    def test_k1_equals_rate(self):
        self.assertAlmostEqual(pf.unbiased_pass_at_k(4, 2, 1), 0.5)
        self.assertAlmostEqual(pf.unbiased_pass_at_k(8, 3, 1), 3 / 8)

    def test_cross_check_formula(self):
        for n in range(1, 12):
            for c in range(n + 1):
                for k in (1, 2, 3, 4):
                    if k > n:
                        continue
                    self.assertAlmostEqual(
                        pf.unbiased_pass_at_k(n, c, k), _ref_pass_at_k(n, c, k),
                        places=9, msg=f"n={n} c={c} k={k}")

    def test_monotonic_in_c(self):
        prev = -1.0
        for c in range(5):
            v = pf.unbiased_pass_at_k(4, c, 2)
            self.assertGreaterEqual(v, prev)
            prev = v

    def test_edge_cases(self):
        self.assertEqual(pf.unbiased_pass_at_k(0, 0, 1), 0.0)
        self.assertEqual(pf.unbiased_pass_at_k(4, 4, 2), 1.0)
        # n - c < k → 1.0 (mustahil menarik k sampel semua salah)
        self.assertEqual(pf.unbiased_pass_at_k(4, 3, 2), 1.0)
        # semua gagal → 0
        self.assertEqual(pf.unbiased_pass_at_k(4, 0, 2), 0.0)


class TestSeedClashes(unittest.TestCase):
    CFG = {"seeds": {"tasks_base": 1000, "eval": 777}, "rounds": 5}

    def test_base_seed_clashes(self):
        self.assertTrue(pf.seed_clashes(1000, self.CFG))

    def test_eval_seed_clashes(self):
        self.assertTrue(pf.seed_clashes(777, self.CFG))

    def test_train_round_seed_clashes(self):
        # tasks_base + r, r = 1..(rounds + slack 11) → 1001..1016 kena
        self.assertTrue(pf.seed_clashes(1003, self.CFG))
        self.assertTrue(pf.seed_clashes(1016, self.CFG))  # slack menutup riwayat 11 ronde

    def test_fresh_seed_ok(self):
        self.assertFalse(pf.seed_clashes(4242, self.CFG))
        self.assertFalse(pf.seed_clashes(2027, self.CFG))


class TestSampleFreshTasks(unittest.TestCase):
    def test_pool_shape_and_prefix(self):
        tasks = pf.sample_fresh_tasks(2, 4242)
        self.assertEqual(len(tasks), 40)  # 20 keluarga x 2
        self.assertEqual(len({t.family for t in tasks}), 20)
        for t in tasks:
            self.assertTrue(t.instance_id.startswith("probe-"), t.instance_id)
            self.assertTrue(t.prompt)
            self.assertTrue(t.func_name)
            self.assertEqual(len(t.test_cases), 8)  # n_tests default

    def test_seed_changes_prompts_or_ids(self):
        a = pf.sample_fresh_tasks(1, 4242)
        b = pf.sample_fresh_tasks(1, 4243)
        self.assertNotEqual([t.instance_id for t in a], [t.instance_id for t in b])

    def test_no_overlap_with_train_eval_names(self):
        # instance_id probe memakai prefix "probe-" → tak pernah sama
        # dengan "train-r1-..." / "eval-frozen-..."
        probe = {t.instance_id for t in pf.sample_fresh_tasks(2, 4242)}
        from src import taskgen
        train = {t.instance_id for t in taskgen.make_pool(2, 1001, "train-r1")}
        frozen = {t.instance_id for t in taskgen.make_pool(2, 777, "eval-frozen")}
        self.assertFalse(probe & train)
        self.assertFalse(probe & frozen)


def _fake_tasks(n=3, per_fam=1):
    return pf.sample_fresh_tasks(per_fam, 4242)[:n]


class TestSummarize(unittest.TestCase):
    def test_basic_aggregation(self):
        per_task = [
            {"instance_id": "a", "family": "f1", "n_passed": 4, "n_samples": 4},
            {"instance_id": "b", "family": "f1", "n_passed": 0, "n_samples": 4},
            {"instance_id": "c", "family": "f2", "n_passed": 2, "n_samples": 4},
        ]
        s = pf.summarize(per_task)
        self.assertAlmostEqual(s["pass@1"], (1.0 + 0.0 + 0.5) / 3, places=4)
        self.assertAlmostEqual(s["pass@k"], 2 / 3, places=4)  # a & c terpecahkan
        self.assertEqual(s["k"], 4)
        self.assertEqual(s["n_tasks"], 3)
        self.assertEqual(s["n_candidates"], 12)
        self.assertEqual(s["n_passed"], 6)
        self.assertEqual(s["n_negative"], 6)
        self.assertAlmostEqual(s["negative_rate"], 0.5)
        self.assertEqual(s["tasks_solved"], 2)
        self.assertEqual(s["families_both_classes"], 2)
        self.assertEqual(s["per_family"]["f1"]["n_neg"], 4)
        self.assertEqual(s["per_family"]["f2"]["tasks_solved"], 1)

    def test_single_family_one_class(self):
        # semua sampel lulus → keluarga satu kelas (negatif 0)
        per_task = [{"instance_id": "a", "family": "f1", "n_passed": 4, "n_samples": 4}]
        s = pf.summarize(per_task)
        self.assertEqual(s["families_both_classes"], 0)
        self.assertEqual(s["negative_rate"], 0.0)
        # campuran pass+fail → keluarga dua kelas
        per_task2 = [{"instance_id": "a", "family": "f1", "n_passed": 3, "n_samples": 4}]
        s2 = pf.summarize(per_task2)
        self.assertEqual(s2["families_both_classes"], 1)
        self.assertEqual(s2["negative_rate"], 0.25)

    def test_empty(self):
        s = pf.summarize([])
        self.assertEqual(s["pass@1"], 0.0)
        self.assertEqual(s["n_candidates"], 0)
        self.assertEqual(s["negative_rate"], 0.0)
        self.assertEqual(s["k"], 0)


class TestVerifyAll(unittest.TestCase):
    def test_counts_passed_per_task(self):
        tasks = _fake_tasks(3)
        outs = [[f"s{i}", f"s{i}", f"s{i}"] for i in range(3)]
        results = [
            {"passed": True}, {"passed": False}, {"passed": True},
            {"passed": True}, {"passed": True}, {"passed": True},
            {"passed": False}, {"passed": False}, {"passed": False},
        ]
        with mock.patch.object(pf.verifier, "verify_solution", side_effect=results):
            per_task = pf.verify_all(tasks, outs)
        # tugas a: True,False,True → 2 lulus; b: semua True → 3; c: semua False → 0
        self.assertEqual([t["n_passed"] for t in per_task], [2, 3, 0])
        self.assertEqual([t["n_samples"] for t in per_task], [3, 3, 3])
        self.assertEqual(per_task[0]["instance_id"], tasks[0].instance_id)
        self.assertEqual(per_task[0]["family"], tasks[0].family)


class TestLoadHistPassRates(unittest.TestCase):
    def test_reads_rates_skips_smoke_and_corrupt(self):
        with tempfile.TemporaryDirectory() as d:
            def write(name, obj):
                with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                    json.dump(obj, f)
            write("ronde-1.json", {"smoke": False,
                                   "sampling": {"pass_rate": 0.6708}})
            write("ronde-2.json", {"smoke": True, "sampling": {"pass_rate": 0.5}})
            write("ronde-3.json", {"sampling": {}})  # tanpa pass_rate → None
            with open(os.path.join(d, "ronde-4.json"), "w") as f:
                f.write("{korup")
            rates = pf.load_hist_pass_rates(d, 4)
        self.assertEqual(rates, [0.6708, None, None, None])

    def test_missing_dir(self):
        self.assertEqual(pf.load_hist_pass_rates("/nonexistent/xyz", 3), [None, None, None])


class TestProjectGate(unittest.TestCase):
    CFG = {"rounds": 5, "tasks_per_round": 60, "samples_per_task": 4}

    def _base(self, neg_rate, fams_both=20):
        return {"negative_rate": neg_rate, "families_both_classes": fams_both}

    def test_healthy_base_meets_gate_via_fraction(self):
        # laju negatif 1/3 ≥ 30% → jalur (a) 1200 baris @33% dan
        # jalur (b) 1000 kandidat @33% dua-duanya memenuhi
        proj = pf.project_gate(self._base(1 / 3), self.CFG)
        a, b = proj["path_a_fresh_run"], proj["path_b_bootstrap"]
        self.assertEqual(a["lines"], 1200)
        self.assertTrue(a["met"])
        self.assertAlmostEqual(a["neg_frac_hist"], 1 / 3, places=3)
        self.assertTrue(b["met"])
        self.assertEqual(b["need_candidates"], 1000)  # kriteria baris@fraksi cukup

    def test_decaying_rates_collapse_path_a(self):
        # pass rate historis naik (model cepat jenuh) → proyeksi negatif turun,
        # jalur (a) gagal kriteria fraksi & absolut; bootstrap masih lolos
        hist = [None, 0.85, 0.95]  # ronde 2: 0.85, ronde 3: 0.95, 4-5 carry 0.95
        proj = pf.project_gate(self._base(1 / 3), self.CFG, hist_rates=hist)
        a = proj["path_a_fresh_run"]
        # neg = 240*(1/3 + 0.15 + 0.05 + 0.05 + 0.05) = 152.0 < 1000, frac 12.7% < 30%
        self.assertAlmostEqual(a["neg_hist"], 152.0, places=1)
        self.assertFalse(a["met"])
        self.assertTrue(a["hist_available"])
        self.assertTrue(proj["path_b_bootstrap"]["met"])

    def test_saturation_fails_both_paths(self):
        # negatif 2% (round-11 jenuh) → tak jalur pun mencapai 1000 negatif
        proj = pf.project_gate(self._base(0.02), self.CFG)
        self.assertFalse(proj["path_a_fresh_run"]["met"])
        b = proj["path_b_bootstrap"]
        self.assertFalse(b["met"])
        self.assertEqual(b["need_candidates"], 50001)  # int(1000/0.02)+1
        self.assertIn("TIDAK MEMENUHI", proj["verdict"])

    def test_zero_negatives(self):
        proj = pf.project_gate(self._base(0.0), self.CFG)
        b = proj["path_b_bootstrap"]
        self.assertFalse(b["met"])
        self.assertIsNone(b["need_candidates"])

    def test_too_few_families_fails_everywhere(self):
        proj = pf.project_gate(self._base(1 / 3, fams_both=3), self.CFG)
        self.assertFalse(proj["path_a_fresh_run"]["met"])
        self.assertFalse(proj["path_b_bootstrap"]["met"])
        self.assertIn("keluarga dua-kelas", proj["verdict"])

    def test_custom_rounds(self):
        proj = pf.project_gate(self._base(1 / 3), self.CFG, rounds=2)
        self.assertEqual(proj["path_a_fresh_run"]["lines"], 480)
        # 480 < 1000 baris; neg 160 < 1000 → gagal; fraksi masih 1/3 tapi
        # kriteria baris tidak tercapai
        self.assertFalse(proj["path_a_fresh_run"]["met"])

    def test_verdict_mentions_bootstrap_when_a_fails_b_passes(self):
        hist = [None, 0.9, 0.9]
        proj = pf.project_gate(self._base(1 / 3), self.CFG, hist_rates=hist)
        if not proj["path_a_fresh_run"]["met"] and proj["path_b_bootstrap"]["met"]:
            self.assertIn("bootstrap", proj["verdict"])


class TestFindLatestAdapter(unittest.TestCase):
    def test_picks_highest_complete_round(self):
        with tempfile.TemporaryDirectory() as d:
            def mk(name, config=True, weights=True):
                p = os.path.join(d, name)
                os.makedirs(p)
                if config:
                    open(os.path.join(p, "adapter_config.json"), "w").close()
                if weights:
                    open(os.path.join(p, "adapter_model.safetensors"), "w").close()
            mk("round-3")
            mk("round-9")
            mk("round-5", weights=False)   # tak lengkap → skip (audit A3)
            mk("round-11")
            os.makedirs(os.path.join(d, "garbage"))
            open(os.path.join(d, "README.txt"), "w").close()
            self.assertEqual(pf.find_latest_adapter(d), os.path.join(d, "round-11"))

    def test_none_cases(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(pf.find_latest_adapter(d))
            os.makedirs(os.path.join(d, "round-2"))  # kosong → tak lengkap
            self.assertIsNone(pf.find_latest_adapter(d))
        self.assertIsNone(pf.find_latest_adapter("/nonexistent/xyz"))


class TestGitHash(unittest.TestCase):
    def test_returns_string(self):
        h = pf.git_hash()
        self.assertIsInstance(h, str)
        self.assertTrue(h)


class TestGateConstants(unittest.TestCase):
    def test_gate_matches_spec_33(self):
        # pra-registrasi §3.3 — jangan berubah tanpa keputusan user
        self.assertEqual(pf.GATE_33["min_lines"], 1000)
        self.assertEqual(pf.GATE_33["min_neg_frac"], 0.30)
        self.assertEqual(pf.GATE_33["min_abs_neg"], 1000)
        self.assertEqual(pf.GATE_33["min_families_both"], 5)


if __name__ == "__main__":
    unittest.main()