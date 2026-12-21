"""Unit test jepa_metrics — murni Python, tanpa torch (jalan di CI).

Cakupan: auc_rank (Mann-Whitney + midrank ties), hit_at_k,
random_expected_hit (hipergeometrik), summarize_rerank (hanya tugas mixed),
spearman (rank + degenerasi).
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.jepa_metrics import (auc_rank, hit_at_k, random_expected_hit,
                              spearman, summarize_rerank)


class TestAucRank(unittest.TestCase):
    def test_perfect_and_inverse(self):
        self.assertEqual(auc_rank([0.1, 0.9], [0, 1]), 1.0)
        self.assertEqual(auc_rank([0.9, 0.1], [0, 1]), 0.0)

    def test_mixed_case(self):
        # urut: 0.1(0) 0.35(1) 0.4(0) 0.8(1) -> rank_sum_pos = 2+4 = 6,
        # U = 6 - 2*3/2 = 3 -> AUC = 3/(2*2) = 0.75
        self.assertAlmostEqual(
            auc_rank([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]), 0.75)

    def test_all_ties_half(self):
        # semua skor sama -> midrank identik -> U = 0 -> AUC 0.5
        self.assertAlmostEqual(auc_rank([0.5, 0.5], [0, 1]), 0.5)

    def test_single_class_or_length_mismatch_none(self):
        self.assertIsNone(auc_rank([0.1, 0.2], [0, 0]))
        self.assertIsNone(auc_rank([0.1, 0.2], [1, 1]))
        self.assertIsNone(auc_rank([0.1], [0, 1]))


class TestHitAtK(unittest.TestCase):
    def test_top_k(self):
        items = [(0.9, False), (0.5, True), (0.1, False)]
        self.assertFalse(hit_at_k(items, 1))   # top-1 gagal
        self.assertTrue(hit_at_k(items, 2))    # top-2 memuat yang lulus

    def test_empty_none(self):
        self.assertIsNone(hit_at_k([], 3))

    def test_k_larger_than_n(self):
        self.assertTrue(hit_at_k([(0.2, False), (0.1, True)], 5))


class TestRandomExpectedHit(unittest.TestCase):
    def test_hypergeometric(self):
        # n=4, p=2, k=2 -> 1 - C(2,2)/C(4,2) = 1 - 1/6 = 5/6
        self.assertAlmostEqual(random_expected_hit(4, 2, 2), 5 / 6)

    def test_unavoidable_is_one(self):
        # n=4, p=2, k=3: n-p=2 < 3 -> mustahil menghindari semua passed
        self.assertEqual(random_expected_hit(4, 2, 3), 1.0)

    def test_invalid_none(self):
        self.assertIsNone(random_expected_hit(0, 0, 1))
        self.assertIsNone(random_expected_hit(4, 0, 2))


class TestSummarizeRerank(unittest.TestCase):
    def test_only_mixed_tasks_counted(self):
        tasks = [
            [(0.9, False), (0.5, True)],    # mixed — informatif
            [(0.9, True), (0.8, True)],     # semua lulus — tidak informatif
            [(0.9, False), (0.8, False)],   # semua gagal — tidak informatif
        ]
        out = summarize_rerank(tasks)
        self.assertEqual(out["n_mixed_tasks"], 1)
        self.assertEqual(out["hit@1"], 0.0)         # top-1 = 0.9 gagal
        self.assertEqual(out["random_hit@1"], 0.5)  # 1 - C(1,1)/C(2,1)
        self.assertEqual(out["lift@1"], -0.5)
        self.assertEqual(out["hit@2"], 1.0)
        self.assertEqual(out["random_hit@2"], 1.0)  # k=2 mencakup semua item
        self.assertEqual(out["lift@2"], 0.0)

    def test_no_mixed_tasks_none(self):
        out = summarize_rerank([[(0.9, True)]])
        self.assertEqual(out["n_mixed_tasks"], 0)
        self.assertIsNone(out["hit@1"])


class TestSpearman(unittest.TestCase):
    def test_monotone_is_one_regardless_of_magnitude(self):
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)

    def test_inverse_minus_one(self):
        self.assertAlmostEqual(spearman([1, 2, 3], [3, 2, 1]), -1.0)

    def test_degenerate_none(self):
        self.assertIsNone(spearman([1], [1]))          # <2 titik
        self.assertIsNone(spearman([1, 2], [1, 2, 3]))  # panjang beda
        self.assertIsNone(spearman([5, 5, 5], [1, 2, 3]))  # x semua ties


if __name__ == "__main__":
    unittest.main()