# Architecture

Two Python packages in one repo (`pyproject.toml`):

| Package | Depends on | Rule |
|---|---|---|
| `chessml` | numpy only | The rules engine. **Must never import torch** (enforced by `tests/test_dependencies.py`). |
| `chessml_train` | torch + optional extras | Everything ML: data, model, search, evaluation, LLM, web. |

Extras: `[dev]` pytest · `[train]` torch · `[llm]` openai, transformers, accelerate · `[web]` fastapi, uvicorn.

## Module map

| Module | Purpose |
|---|---|
| `chessml/board.py` | Position state, FEN, push/pop, Zobrist hash, attacks |
| `chessml/movegen.py` | Legal move generation, perft |
| `chessml/rules.py` | `outcome()`: mate, stalemate, 50-move, threefold, insufficient material (auto-applied) |
| `chessml/san.py` | SAN format/parse (lenient about + # x =) |
| `chessml/encoding.py` | Observation planes + action index ↔ Move |
| `chessml/env.py` | Gym-style `ChessEnv` |
| `chessml/players.py` | `RandomPlayer`, `GreedyPlayer` (2-ply material), `HumanPlayer`, `parse_move` |
| `chessml_train/positions.py` | 71-byte `POSITION_DTYPE`, vectorized `encode_batch` |
| `chessml_train/pgn.py`, `lichess.py` | PGN → positions; streaming Lichess dataset builder |
| `chessml_train/model.py` | `ChessNet` ResNet (Policy + W/D/L Value) |
| `chessml_train/data.py`, `train.py` | Shard loader, resumable trainer |
| `chessml_train/mcts.py` | Search (PUCT, batched, virtual loss, main lines) |
| `chessml_train/player.py` | `load_model`, `PolicyPlayer`, `NetEvaluator`, `SearchPlayer` |
| `chessml_train/arena.py`, `stockfish.py` | Matches, Opponent ladder, Stockfish UCI player |
| `chessml_train/explain.py` | LLM Explanations (engine facts → prompt → guardrail) |
| `chessml_train/session.py` | `GameSession`: UI-independent game logic (play + analysis board) |
| `chessml_train/play.py` | Terminal game on GameSession |
| `chessml_train/web.py` + `static/` | FastAPI app + plain HTML/CSS/JS board |
| `chessml_train/pgnio.py` | PGN parsing + chess.com public API |
| `chessml_train/review.py` | Stockfish game review: Lichess win%/accuracy, move labels |

## Data flow

```
Lichess .pgn.zst ─stream─► lichess.py ─► data/*.npy shards ─► train.py (Colab) ─► best.pt
best.pt ─► player.py (NetEvaluator) ─► mcts.py (Search) ─► arena.py / session.py
session.py ─► play.py (terminal) | web.py (browser) ─► explain.py ─► LLM backend
```

See also: [engine.md](engine.md), [search.md](search.md), [web-app.md](web-app.md).
