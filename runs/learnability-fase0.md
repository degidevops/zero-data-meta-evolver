# Learnability analysis — Fase 0 (run fresh)

Sumber: `runs/ronde-1..11.json` (run fresh 2026-12-19; archive/ pra-fresh diabaikan). Digenerate `src/analyze_learnability.py` (murni Python; jalankan ulang setelah ronde baru).

Catatan semantik: **eval pass@1 = greedy** pada kolam beku (tugas sama antar ronde); **sampling = tugas baru per ronde** (4 sampel/tugas). Kolam beku saturasi cepat — sinyal belajar yang hidup ada di kolom sampling.

## Distribusi tugas sampling per ronde

| Ronde | tugas | 0-pass | parsial (0<n<N) | all-pass | pass rate sampel |
|---|---|---|---|---|---|
| 1 | 60 | 8 | 23 | 29 | 0.6708 |
| 2 | 60 | 3 | 17 | 40 | 0.85 |
| 3 | 60 | 2 | 7 | 51 | 0.9208 |
| 4 | 60 | 2 | 3 | 55 | 0.9417 |
| 5 | 60 | 1 | 4 | 55 | 0.9542 |
| 6 | 60 | 0 | 4 | 56 | 0.9792 |
| 7 | 60 | 0 | 3 | 57 | 0.9875 |
| 8 | 60 | 0 | 0 | 60 | 1.0 |
| 9 | 60 | 0 | 4 | 56 | 0.9792 |
| 10 | 60 | 0 | 2 | 58 | 0.9833 |
| 11 | 60 | 0 | 1 | 59 | 0.9917 |

Tren: tugas 0-pass 8→0, all-pass 29→59 (puncak 60 di ronde 8) — sampling bergeser ke kesulitan atas seiring model membaik. Zona parsial (yang paling informatif) memuncak di ronde awal lalu menipis (3 ronde terakhir: ronde 9=4, ronde 10=2, ronde 11=1).

## Per keluarga (urut alfabet)

| Keluarga | eval pass@1 (greedy, kolam beku) | tren sampling | klasifikasi | alasan |
|---|---|---|---|---|
| `binary_search` | 10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10 | 1.00→1.00 | **mastered-static** | eval sempurna sejak ronde 1; tren sampling 1.00→1.00 (tanpa sinyal baru) |
| `binary_to_decimal` | 10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10 | 0.00→1.00 | **learned-in-run** | sampling 0.00→1.00 |
| `caesar_cipher` | 10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10 | 0.25→1.00 | **learned-in-run** | sampling 0.25→1.00 |
| `count_vowels` | 10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10 | 1.00→1.00 | **mastered-static** | eval sempurna sejak ronde 1; tren sampling 1.00→1.00 (tanpa sinyal baru) |
| `digit_sum` | 10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10 | 1.00→1.00 | **mastered-static** | eval sempurna sejak ronde 1; tren sampling 1.00→1.00 (tanpa sinyal baru) |
| `factorial` | 10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10 | 0.25→1.00 | **learned-in-run** | sampling 0.25→1.00 |
| `fibonacci` | 10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10 | 0.50→1.00 | **learned-in-run** | sampling 0.50→1.00 |
| `flatten_list` | 10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10 | 1.00→1.00 | **mastered-static** | eval sempurna sejak ronde 1; tren sampling 1.00→1.00 (tanpa sinyal baru) |
| `gcd_pair` | 10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10 | 0.25→1.00 | **learned-in-run** | sampling 0.25→1.00 |
| `is_palindrome` | 10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10 | 1.00→1.00 | **mastered-static** | eval sempurna sejak ronde 1; tren sampling 1.00→1.00 (tanpa sinyal baru) |
| `is_prime` | 6/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10 | 1.00→1.00 | **learned-in-run** | eval 0.60→1.00 |
| `leap_year` | 10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10 | 1.00→1.00 | **mastered-static** | eval sempurna sejak ronde 1; tren sampling 1.00→1.00 (tanpa sinyal baru) |
| `merge_sorted` | 10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10 | 0.25→1.00 | **learned-in-run** | sampling 0.25→1.00 |
| `pascal_row` | 2/10→0/10→0/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10 | 0.00→1.00 | **learned-in-run** | eval 0.20→1.00; sampling 0.00→1.00 |
| `reverse_string` | 10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10 | 1.00→1.00 | **mastered-static** | eval sempurna sejak ronde 1; tren sampling 1.00→1.00 (tanpa sinyal baru) |
| `reverse_words` | 10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10 | 1.00→1.00 | **mastered-static** | eval sempurna sejak ronde 1; tren sampling 1.00→1.00 (tanpa sinyal baru) |
| `rotate_list` | 5/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10 | 0.00→1.00 | **learned-in-run** | eval 0.50→1.00; sampling 0.00→1.00 |
| `run_length_encode` | 10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10 | 0.00→1.00 | **learned-in-run** | sampling 0.00→1.00 |
| `second_largest` | 10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10 | 0.75→1.00 | **learned-in-run** | sampling 0.75→1.00 |
| `sum_of_multiples` | 10/10→4/10→10/10→10/10→4/10→10/10→10/10→10/10→10/10→10/10→10/10 | 1.00→1.00 | **top1-unstable** | eval pass@1 1.0→0.4→1.0→1.0→0.4→1.0→1.0→1.0→1.0→1.0→1.0 — 2x turun ≥0.3 lalu pulih; pass@4 akhir 1.0 — kemampuan utuh, greedy drift antar ronde |

## Rekap klasifikasi

- **learned-in-run**: 11 keluarga
- **mastered-static**: 8 keluarga
- **top1-unstable**: 1 keluarga

## Temuan kunci (bahan desain Fase 1)

1. **Kolam eval beku sudah jenuh — jangan jadi sumber reward Fase 1.** 20/20 keluarga sempurna sejak ronde 6 (bertahan sampai ronde 11) — 17 di antaranya sudah sempurna sejak ronde 1; menyusul kemudian: is_prime (ronde 2), pascal_row (ronde 4), rotate_list (ronde 2). Reward learnability harus dihitung dari **tugas baru per ronde** (seperti data sampling `train-rN-*`), bukan dari pool beku — kalau tidak, sinyalnya mati di ronde pertama.
2. **`sum_of_multiples` = kasus top-1 tidak stabil.** eval pass@1 1.0→0.4→1.0→1.0→0.4→1.0→1.0→1.0→1.0→1.0→1.0 — 2x turun ≥0.3 lalu pulih; pass@4 akhir 1.0 — kemampuan utuh, greedy drift antar ronde (pass@4 sepanjang run: 9–10/10). Implikasi: pass@1 task-tunggal pada instance tetap adalah sinyal reward yang berisik; gunakan pass@k atau tugas segar. Ini juga menjelaskan keputusan Fase 0 untuk tidak 'mengejar' keluarga ini.
3. **`pascal_row` = success story + pelajaran.** Eval 2/10→0/10→0/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10→10/10: RFT benar-benar MENGGAJARKANNYA, tapi dengan penurunan sementara lebih dulu (distribution shift sebelum capability naik). Reward Fase 1 harus mentoleransi regresi sementara — jangan menghukum keluarga yang turun sebelum naik.
4. **11 keluarga `learned-in-run`** (`binary_to_decimal`, `caesar_cipher`, `factorial`, `fibonacci`, `gcd_pair`, `is_prime`, `merge_sorted`, `pascal_row`, `rotate_list`, `run_length_encode`, `second_largest`). Sub-pola: 8 keluarga — eval beku sempurna sejak ronde 1 TAPI sampling segar mulai rendah lalu naik ke 1.00: instance kolam beku lebih mudah daripada instance segar dari generator yang sama; 3 keluarga (eval mulai 0.60/0.20/0.50 → 1.00: `is_prime`, `pascal_row`, `rotate_list`) — eval beku JUGA naik, learning telat yang nyata. Lagi-lagi argumen untuk reward berbasis tugas segar.
5. **Tidak ada SUSPECT-VERIFIER di 11 ronde fresh** — kanari bug verifier (pola caesar: 0-pass panjang) bersih. Pertahankan cek ini sebagai regression guard tiap batch ronde baru.

