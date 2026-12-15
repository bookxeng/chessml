# Evaluation (Opponent ladder)

**Arena** (`chessml_train/arena.py`): `python -m chessml_train.arena --model runs/sl-10x128/best.pt --simulations 800 --opponent {random,greedy,stockfish,raw} [--elo N --movetime MS] --games N`. Games are played in **pairs from the same random opening** (`--opening-plies`, default 4) with colours swapped, so deterministic players get varied games. It reports how games ended. Ladder games are **never training data** (ADR 0001).

**Stockfish:** Stockfish 19 at `E:\tools\stockfish\stockfish-windows-x86-64-universal.exe` (pass `--stockfish` or set `STOCKFISH`). `UCI_Elo` range is 1320–3190. `StockfishPlayer` sends `position fen` (no repetition history).

## Results (sl-10x128)

| Match | Result | Score |
|---|---|---|
| Raw policy vs RandomPlayer (100) | +95 =5 −0 | 97.5% |
| Search 200 vs raw policy (40) | +29 =8 −3 | 82.5% (≈ +270 Elo from search) |
| Raw policy vs Greedy (40) | +30 =8 −2 | 85% |
| Search 800 vs Greedy (40) | +40 =0 −0 | 100% |
| Search 800 vs SF 1400 / 1600 / 1800 (20 each, 100 ms) | | 100% / 95% / 77.5% |
| **Goal B: Search 800 vs SF19 UCI_Elo 2000, 1 s/move (100)** | **+66 =15 −19** | **73.5%** |

Goal B ≈ +177 Elo over SF-2000 (95% CI +113 to +255), run 2026-10-05, about 2 h. Log: `runs/ladder/goalB-sl-10x128-elo2000-1s.log`. Endings: 85 mates, 13 threefold, 1 insufficient material, 1 stalemate.

**Caveats to state honestly:** this is Stockfish's UCI_Elo scale, not FIDE/Lichess. Quick 20-game ladders are noisy (±~130 Elo).

**Long runs:** start them as a detached process (PowerShell `Start-Process … -RedirectStandardOutput`), because background tool jobs are killed at 30 min.
