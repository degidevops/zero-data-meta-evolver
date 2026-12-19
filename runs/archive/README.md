# Arsip run lama (pra-fresh)

Folder ini **tidak dibaca pipeline** — gerbang dead-family dan auto-resume hanya
membaca `runs/ronde-*.json` yang berada langsung di bawah `runs/`.

- `ronde-6.json` .. `ronde-10.json` — ronde 6–10 dari batch-3 (run 10-ronde,
  2026-12-18: eval pass@1 0.808 → 0.95, caesar_cipher 0-pass semua ronde —
  motif di-balik oleh fix contoh caesar + eval pool 200 pada run fresh).
  Ronde 1–5 batch-3 sudah tertimpa run berikutnya; isinya masih ada di riwayat
  git (`git log --all -- runs/ronde-1.json`).
- `log-sebelum-fresh.md` — baris `runs/log.md` dari 3 run pra-fresh (2026-12-18).

Run aktif: fresh 2026-12-19 (family sig `c345fc6a0690`) → `runs/log.md` +
`runs/ronde-1..5.json`.
