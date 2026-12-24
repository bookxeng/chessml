# Web app

**Run:** `python -m chessml_train.web --model runs/sl-10x128/best.pt --device cuda --llm ollama [--stockfish PATH]` opens http://localhost:8000. The browser-pane preview uses `.claude/launch.json` (config `chessml-web`). Wait ~10–20 s for the model to load before the board appears.

## GameSession (`chessml_train/session.py`)

UI-independent game logic, shared by the terminal `play` and the web app.
- Modes: **play** (`human` = WHITE/BLACK vs the model) and **analysis board** (`human` = None; both sides, any FEN).
- `load_game(start_fen, sans, headers)` (imported game → analysis board; sets `headers`, `imported_sans`, `import_note`), `history()` (board per ply).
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
| `POST /api/import` | `{pgn}` → loads the game onto an analysis board |
| `POST /api/chesscom` | `{username, limit}` → recent games with PGN (no session lock) |
| `POST /api/review` | `{depth}` starts a background Stockfish review of the current game |
| `GET /api/review` | `{available, status idle/running/done/error, done, total, result}` |

State also carries `history` (per-ply pieces, last move, check, turn), `headers`, `at_imported_end` and `import_note`. Review details: [game-review.md](game-review.md).

**Every POST must send a JSON body** (even `{}`): the JS helper sends a GET when the body is omitted ([lessons.md](lessons.md) #5).

## UI (`chessml_train/static/`)

Plain HTML/CSS/JS, no build step. Click-or-drag moves using **pointer events** (not HTML5 drag-and-drop), last-move/check/target/hint highlights, promotion picker, flip, eval bar, search table with main lines, Explain card (LLM vs template badge, guardrail notes, facts), light/dark themes.

Also: ⏮ ◀ ▶ ⏭ + clickable move list + arrow keys to step through the game, Import card (chess.com username or pasted PGN), Game review card (accuracy, eval graph, label counts, per-move verdict).

**Sounds** (`static/sounds.js`, loaded before `app.js`): synthesised with the Web Audio API, no audio files, so nothing to license.
- `soundsFor(san, ending)` reads the SAN: one base sound (`move` / `capture` / `castle`) plus accents (`promote`, then one of `mate` / `end` / `check`). `end` = a draw, or the last move of an imported game that ended by resignation or on time. Also `start` (new or loaded game) and `illegal` (a piece dropped on a square it can't go to).
- Played for your move, the model's reply (queued ≥ 0.25 s after yours) and stepping forward; stepping back and Undo play a plain `move`. A new step cuts off the previous sound, so holding an arrow key doesn't pile up.
- Mute button + volume slider in the settings card, saved in `localStorage` (`chessml.muted`, `chessml.volume`; default 0.7).
- To tune a sound, edit `EFFECTS`. `Sound.schedule(ac, names, t, out)` also works on an `OfflineAudioContext`, to measure peak and length without listening.

Tests: `tests/test_web.py` (tiny untrained net + fake LLM; the SAN → sound test runs `sounds.js` in node and is skipped without it).
