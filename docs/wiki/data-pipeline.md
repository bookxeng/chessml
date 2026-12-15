# Data pipeline (Lichess → shards)

**Command:** `python -m chessml_train.lichess --month 2026-08 --games 500000 --out data/lichess-2026-08` (needs Python 3.14 for stdlib `compression.zstd`; runs on the PC, not Colab).

**How it works** (`chessml_train/lichess.py`): streams `database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst` over HTTP, decompresses while reading, filters headers in the main process, parses moves with the chessml engine in worker processes, and **stops once enough games are kept** (only ~3 GB of the 30 GB month is read).

**Filter** (`GameFilter`): both players ≥ 2000; Event starts with "Rated Blitz" or "Rated Rapid" (tournaments included, bullet excluded); Termination in Normal / Time forfeit / Insufficient material (Abandoned dropped); result not `*`; no custom FEN. About 5% of games pass.

**Format** (ADR 0003): `POSITION_DTYPE`, 71 bytes per position: `squares int8[64]`, `turn`, `castling`, `ep` (−1 none), `halfmove` (clipped 255), `action int16` (oriented), `result int8` (+1/0/−1 for the side to move). Planes are built at training time by `encode_batch` (numpy, ~425K positions/s on one core), never stored (they would be ~195 GB).

**Split:** every 50th game goes to `val-*.npy`, so no game is split. Shards hold 10K games each.

## The built dataset

| | Games | Positions |
|---|---|---|
| Train (49 shards) | 490,000 | 37,988,037 |
| Val (1 shard) | 10,000 | 779,841 |

2.6 GB. 0 parse errors. Results (side to move): ~45% win / 10% draw / 45% loss. Built in ~19 min.

**Locations:** `E:\code\chessml\data\lichess-2026-08\` (local, gitignored) and `D:\My Drive\chessml\data\lichess-2026-08\` (Google Drive for desktop → Colab sees `/content/drive/MyDrive/chessml/data/...`).

**Verified** by replaying games from shards against the engine. A first build was wrong (see [lessons.md](lessons.md) #1).
