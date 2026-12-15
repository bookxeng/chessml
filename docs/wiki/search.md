# Search (MCTS)

`chessml_train/mcts.py`: AlphaZero-style PUCT. Each simulation: **select** by max Q + U → **expand + evaluate** the leaf with one network call (Policy priors + scalar Value = P(win) − P(loss)) → **backup**, flipping the sign each ply.

**Conventions**
- Edge stats N, W, Q at a node are from the point of view of the side to move **at that node**. The leaf value is negated onto the last edge.
- Exact terminal values from `chessml.rules.outcome` (mated = −1, draw = 0).
- First-play urgency: an unvisited move's Q = node value − 0.25.
- `U = c_puct · P · √(ΣN + 1) / (1 + N)`, c_puct = 2.0.
- The most-visited root move is played.

**Batching:** leaves are collected up to `batch_size` with a **virtual loss** (N += 1, W −= 1 along the path). Backup adds `v + 1` so N isn't double-counted. If two paths in a batch reach the same unexpanded leaf, the batch is evaluated early.

**Main lines:** `SearchResult.lines[i]` = root move i followed by the most-visited reply at each ply (≤ 8 plies); `SearchResult.main_line` is the best move's line.

**`SearchResult`:** moves, visits, q (nan if unvisited), priors, value, simulations, lines, best.

**Players** (`player.py`): `NetEvaluator` (batched GPU calls, fp16) and `SearchPlayer(model, simulations=800, batch_size=32, c_puct=2.0)`. Note: the bare `MCTS` class defaults to `batch_size=16` (`mcts.py`). Everything that plays goes through `SearchPlayer`, so 32 is the effective default.

## Speed (RTX 3050, 800 simulations, sl-10x128)

Measured 2026-10-03 with a one-off timing script (not in the repo) on a middlegame position, second of two runs. Re-measure after search or model changes.

| Batch | Sims/s | Time per move |
|---|---|---|
| 1 | 177 | 4.52 s |
| 16 | 1,599 | 0.50 s |
| **32 (default)** | 2,052 | **0.39 s** |
| 64 | 2,274 | 0.35 s |

Not yet implemented (deliberately, for self-play later): tree reuse, Dirichlet noise, temperature.
