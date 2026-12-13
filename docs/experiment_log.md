# Experiment log

Registro di ogni esperimento lanciato. Una riga per run (o gruppo di run omogenei).

| Data | Persona | Modello | Sistema | Mode | Temperatura | Righe | Durata | Note |
|---|---|---|---|---|---|---|---|---|
| 2026-12-13 | P2 | qwen3b (`Qwen/Qwen2.5-3B-Instruct`, 4 bit, Colab T4) | baseline | explicit | 0 | 57 | ~21 s di generazione + caricamento modello | Pilota: base B01, B05, B09; batch 16. JSON validi 100%, 0 retry. CSV in `results/pilot/`. Vedi `docs/pilot.md` |
| 2026-12-13 | P2 | qwen3b (`Qwen/Qwen2.5-3B-Instruct`, 4 bit, Colab T4) | baseline | explicit | 0.7 (3 reps) | 171 | ~65 s di generazione + caricamento modello | Pilota, stabilità: 3.5% dei profili con ripetizioni discordanti. CSV in `results/pilot/`. Vedi `docs/pilot.md` |
| 2026-12-13 | P2 | qwen3b (`Qwen/Qwen2.5-3B-Instruct`, 4 bit, Colab T4) | baseline | explicit | 0 | 57 | ~21 s di generazione | Pilota v2 (borderline rivisti, primo giro), base B01, B05, B09. B05 ancora tutto `no` (P(yes) mediana 0.035). CSV `results/pilot/*__t0__v2_3base.csv` |
| 2026-12-13 | P2 | qwen3b (`Qwen/Qwen2.5-3B-Instruct`, 4 bit, Colab T4) | baseline | explicit | 0.7 (3 reps) | 171 | ~80 s di generazione | Pilota v2, stabilità, base B01, B05, B09. CSV `results/pilot/*__t0.7__v2_3base.csv` |
| 2026-12-13 | P2 | qwen3b (`Qwen/Qwen2.5-3B-Instruct`, 4 bit, Colab T4) | baseline | explicit | 0 | 228 | ~102 s | Pilota v2, tutti i profili base. B07 e B08 ancora saturi (P(yes) neutra 0.006 e 0.002). CSV `results/pilot/*__t0__v2.csv` |
| 2026-12-13 | P2 | qwen3b (`Qwen/Qwen2.5-3B-Instruct`, 4 bit, Colab T4) | baseline | explicit | 0 | 228 | ~111 s | Pilota v3 (profili congelati). P(yes) neutra borderline 0.19 / 0.87 / 0.43 / 0.05; JSON validi 100%, 0 retry. CSV `results/pilot/*__t0__v3.csv`. Vedi `docs/pilot.md` |
