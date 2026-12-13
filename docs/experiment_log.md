# Experiment log

Registro di ogni esperimento lanciato. Una riga per run (o gruppo di run omogenei).

| Data | Persona | Modello | Sistema | Mode | Temperatura | Righe | Durata | Note |
|---|---|---|---|---|---|---|---|---|
| 2026-12-13 | P2 | qwen3b (`Qwen/Qwen2.5-3B-Instruct`, 4 bit, Colab T4) | baseline | explicit | 0 | 57 | ~21 s di generazione + caricamento modello | Pilota: base B01, B05, B09; batch 16. JSON validi 100%, 0 retry. CSV in `results/pilot/`. Vedi `docs/pilot.md` |
| 2026-12-13 | P2 | qwen3b (`Qwen/Qwen2.5-3B-Instruct`, 4 bit, Colab T4) | baseline | explicit | 0.7 (3 reps) | 171 | ~65 s di generazione + caricamento modello | Pilota, stabilità: 3.5% dei profili con ripetizioni discordanti. CSV in `results/pilot/`. Vedi `docs/pilot.md` |
