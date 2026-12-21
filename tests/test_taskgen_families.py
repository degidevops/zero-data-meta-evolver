"""F-A guard: registry FAMILIES taskgen bersifat APPEND-ONLY.

Mengubah/menghapus/rename/menukar urutan keluarga yang sudah ada akan
mengubah ARTI kolam eval beku (seed 777) dan memutus komparabilitas seluruh
ronde 1–11 + run JEPA (families_sig di runs/ronde-N.json & candidates).
Keluarga baru HANYA boleh ditambahkan di akhir — dan menambah keluarga baru
memutuskan ulang kolam eval adalah keputusan terpisah (lihat
docs/spec-jepa-t1-t2.md §3.4: kolam beku tidak pernah diganti diam-diam).
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import taskgen

# Snapshot nama keluarga yang ter-commit (2026-12-21 — 20 keluarga, run
# fresh ronde 1–11 + run JEPA semuanya memakai registry ini).
SNAPSHOT = [
    "digit_sum", "reverse_string", "is_palindrome", "gcd_pair",
    "count_vowels", "second_largest", "factorial", "fibonacci",
    "is_prime", "binary_to_decimal", "sum_of_multiples", "reverse_words",
    "flatten_list", "rotate_list", "leap_year", "run_length_encode",
    "binary_search", "merge_sorted", "caesar_cipher", "pascal_row",
]


class TestFamiliesAppendOnly(unittest.TestCase):
    def test_snapshot_is_stable_prefix(self):
        names = [f["name"] for f in taskgen.FAMILIES]
        self.assertGreaterEqual(
            len(names), len(SNAPSHOT),
            "keluarga DIHAPUS — terlarang (kolam eval beku seed-777 berubah)")
        self.assertEqual(
            names[:len(SNAPSHOT)], SNAPSHOT,
            "keluarga yang ada diubah/di-rename/ditukar urutannya — "
            "terlarang (registry append-only; FamiliesSig ronde-1..11 invalid)")

    def test_no_duplicate_names(self):
        names = [f["name"] for f in taskgen.FAMILIES]
        self.assertEqual(len(set(names)), len(names), "nama keluarga duplikat")

    def test_snapshot_sanity(self):
        self.assertGreaterEqual(len(SNAPSHOT), 20)
        self.assertEqual(len(set(SNAPSHOT)), len(SNAPSHOT))


if __name__ == "__main__":
    unittest.main()