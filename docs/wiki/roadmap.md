# Roadmap and status

## Goals

| Goal | Status |
|---|---|
| A: working pipeline (data → network → games) | ✅ done |
| B: ≥ 50% over 100 games vs Stockfish UCI_Elo 2000 (800 sims) | ✅ 73.5% (2026-10-05) |
| C: Zero model by tabula-rasa self-play (ADR 0001, 0002) | ⏸ deferred by the user (fully planned; resume later) |

## Done (merged PRs)

#1 dataset snapshot fix · #2 Supervised model training · #3 terminal play · #4 Search, greedy bot, Stockfish ladder · #5 LLM explanations · #6 web app + GameSession (+ board-input fix) · #7 wiki + agent workflow · #8 game review: stepping, PGN/chess.com import, Stockfish labels/accuracy/eval graph ([game-review.md](game-review.md)) · move sounds ([web-app.md](web-app.md)).

## Next (proposed, not started)

1. **LLM coach for game review** (optional): explain a reviewed mistake with the LLM, grounded in Stockfish facts. Game review itself is done (see below).
2. **Hugging Face backend real test.** Download Qwen3-1.7B (~3.4 GB), run one real explanation. "Hugging Face" is already on the user's resume, so do this before they apply.
3. **Docker.** A Dockerfile for the web app, so Docker on the resume has evidence.
4. Make the GitHub repo public + add the link to the resume (user's decision).

## Context

The user is applying to **Sertis: AI/ML Engineer Intern (Winter 2026)**: LLM APIs, inference APIs, MLOps, agentic systems, Docker. Prefer work that is honest, demonstrable evidence for those.
