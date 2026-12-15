# Web app

**Run:** `python -m chessml_train.web --model runs/sl-10x128/best.pt --device cuda --llm ollama` opens http://localhost:8000. The browser-pane preview uses `.claude/launch.json` (config `chessml-web`). Wait ~10–20 s for the model to load before the board appears.

## GameSession (`chessml_train/session.py`)

UI-independent game logic, shared by the terminal `play` and the web app.
- Modes: **play** (`human` = WHITE/BLACK vs the model) and **analysis board** (`human` = None; both sides, any FEN).
- `play(move|text)` (turn-checked; UCI or SAN), `model_move()` → `Decision(position, search|None, move, san)`, `undo()` (back to the human's turn in play mode, 1 ply in analysis), `evaluate()`, `analyse()`, `explain_last()`, `explain_position()`, `set_simulations(n)` (0 = raw policy).

## API (`chessml_train/web.py`)

One session in server memory behind a lock. Every response carries the full `state`. `ValueError` → HTTP 400.

| Endpoint | Does |
|---|---|
| `GET /api/state` | Current state (fen, pieces[64], sans, legal moves, eval W/D/L from white's view, …) |
| `POST /api/new` | `{mode, color, fen}` |
| `POST /api/move` | `{move}` UCI or SAN |
| `POST /api/engine-move` | Model moves; returns the search table (engine facts top 5) |
| `POST /api/analyse` | Search the current position (Hint) |
| `POST /api/undo` | Undo |
| `POST /api/explain` | `{target: "last"|"position"}` |
| `POST /api/settings` | `{simulations, audience}` |

**Every POST must send a JSON body** (even `{}`): the JS helper sends a GET when the body is omitted ([lessons.md](lessons.md) #5).

## UI (`chessml_train/static/`)

Plain HTML/CSS/JS, no build step. Click-or-drag moves using **pointer events** (not HTML5 drag-and-drop), last-move/check/target/hint highlights, promotion picker, flip, eval bar, search table with main lines, Explain card (LLM vs template badge, guardrail notes, facts), light/dark themes.

**Not yet:** stepping through a game (◀ ▶), PGN import, full-game review (see [roadmap.md](roadmap.md)).

Tests: `tests/test_web.py` (tiny untrained net + fake LLM).
