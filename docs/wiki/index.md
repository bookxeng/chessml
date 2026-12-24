# chessml wiki

The project's knowledge base for agents and humans. **Read this page first, then only the pages you need.** It is cheaper than re-reading code or old conversations.

**Rules**
- Code wins: if a page disagrees with the code, the code is right. Fix the page in the same change.
- Every change that alters behaviour, commands, results or decisions updates the matching page (and `Last verified`).
- Terms follow `CONTEXT.md` (glossary). Decisions live in `docs/adr/`; pages link to them instead of repeating them.

## Pages

| Page | Read it for |
|---|---|
| [architecture.md](architecture.md) | Package layout, module map, how the pieces connect |
| [engine.md](engine.md) | Rules engine, board encoding (19×8×8), action space (4672), perspective |
| [data-pipeline.md](data-pipeline.md) | Lichess streaming, filters, compact 71-byte format, shard locations |
| [training.md](training.md) | ChessNet ResNet, train.py, Colab notebook, Supervised model results |
| [search.md](search.md) | MCTS/PUCT, batching + virtual loss, main lines, speed numbers |
| [evaluation.md](evaluation.md) | Arena, Opponent ladder, Stockfish harness, goal-B result |
| [llm-explainer.md](llm-explainer.md) | Explanations: engine facts, guardrail, Ollama / Hugging Face backends |
| [web-app.md](web-app.md) | GameSession, FastAPI endpoints, browser UI, how to run it |
| [game-review.md](game-review.md) | PGN / chess.com import, stepping through games, Stockfish review: labels, accuracy, eval graph |
| [runbook.md](runbook.md) | Every command, local paths, environment setup |
| [lessons.md](lessons.md) | Bugs found and gotchas: read before touching the same area |
| [roadmap.md](roadmap.md) | Milestone status, what's next, open decisions |
| [agent-workflow.md](agent-workflow.md) | How big tasks run: Haiku researchers → Opus judge → implement → judge review |

## Project in one paragraph

A chess rules engine written from scratch in Python (`chessml`), plus a training/play stack (`chessml_train`). A 3.5M-parameter AlphaZero-style ResNet trained on 38.8M positions from 500K Lichess games (≥2000 Elo) predicts strong players' moves 53% of the time. With MCTS at 800 simulations it scored **73.5% over 100 games vs Stockfish 19 limited to 2000 Elo** (goal B). A local LLM (Qwen3 8B via Ollama) explains moves using only engine facts, and a FastAPI web app lets you play, analyse, ask for explanations, and import and review games (chess.com or PGN) with Stockfish in the browser.

_Last verified: 2026-12-19 (branch game-review, 130 fast tests passing)._
