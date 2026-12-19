# Game review (chess.com-style)

Import a game, step through it, and let Stockfish label every move and score each player's accuracy. Lives in the web app ([web-app.md](web-app.md)).

**Run:** start the web app with `--stockfish PATH` (or set `STOCKFISH`, or put `stockfish` on PATH). Without Stockfish everything works except the Review button. Locally: `E:\tools\stockfish\stockfish-windows-x86-64-universal.exe` (already in `.claude/launch.json`).

## Modules

| Module | Does |
|---|---|
| `chessml_train/pgnio.py` | `parse_pgn(text)` → `PgnGame(headers, start_fen, sans)`: first game only; strips comments (incl. chess.com `{[%clk …]}`), variations, NAGs, `!?`, move numbers (also `1.e4`), result; supports `[FEN]`; rejects non-standard `[Variant]`. `chesscom_recent_games(user, limit)`: newest-first standard games via the public API. |
| `chessml_train/review.py` | `Score` (white's view, cp or mate), Lichess formulas, `StockfishAnalyser` (full strength, `go depth N`, Threads 4, Hash 128), `review_game(start_fen, sans, analyse, progress)` |
| `web.py` `ReviewJob` | Runs one review in a background thread; the page polls `GET /api/review` |

## Formulas (verified against lila / scalachess source, 2026-12-19)

- **Win%** (scalachess `eval.scala` `WinPercent`): `50 + 50·(2/(1+e^(−0.00368208·cp)) − 1)`, cp clamped to ±1000; a mate counts as ±1000.
- **Move accuracy** (lila `AccuracyPercent.fromWinPercents`): 100 if the mover's win% didn't drop, else `103.1668100711649·e^(−0.04354415386753951·Δ) − 3.166924740191411 + 1`, clamped 0..100.
- **Game accuracy** (lila `gameAccuracy`): per colour, mean of (volatility-weighted mean, harmonic mean with each value floored at 1). Window = `clamp(plies/10, 2, 8)`; weight = population stdev of white win% in the window, clamped 0.5..12; the first `window−2` moves reuse the first window.
- **Ply 0** uses Stockfish's eval of the actual start position; Lichess prepends a fixed +15 cp (`Cp.initial`). Ours is better for custom-FEN games; accuracies can differ by a hair.
- **Labels** by the mover's win% loss: Lichess judgements are winning-chances drops of 0.1/0.2/0.3 on a −1..1 scale = **5/10/15 win%** → Inaccuracy/Mistake/Blunder. Below that, our own bands (chess.com publishes none): Best = engine's move or loss < 0.5, Excellent < 2, Good < 5. **Forced** = only one legal move. No "Brilliant/Great/Book" labels.

## Behaviour

- Positions where the game is over are scored directly (mate → `1-0`/`0-1`, draw → 0.00) and never sent to Stockfish (`bestmove (none)`).
- Stockfish gets `position fen <start> moves …` so it sees repetitions. UCI scores are side-to-move; `analyse()` flips them to white's view. Lines with `lowerbound`/`upperbound` or `multipv ≠ 1` are ignored.
- A review belongs to its game (key = start FEN + moves). After any move/undo/new game the old result is hidden (status `idle`); re-reviewing the same game at the same or lower depth returns the cached result. Starting a review of a different game cancels the running one at its next position (`ReviewJob.generation`).
- The engine name comes from the UCI `id name` line and is shown on the card.
- Speed (16-core desktop): depth 14 ≈ 12 s for 33 plies, ≈ 10 s for 63; depth 18 is a few times slower.
- Navigation is client-side: `state.history` holds pieces/last move/check per ply. While viewing an old ply the board is read-only (purple outline) and Hint/Explain are disabled. Keys: ← → Home End.

## Gotchas

- **Our rules end games automatically** on threefold repetition and the 50-move rule (`chessml/rules.py`). A PGN where play continued after an unclaimed repetition is cut there; `PgnGame.dropped` counts the ignored moves and the page shows a note.
- A `[FEN]` where the side not to move is in check is rejected (Stockfish crashes on it).

- **Python + broken IPv6 = 50 s stalls.** api.chess.com resolves to IPv6 first and this machine's IPv6 route hangs; curl/browsers race IPv4 but Python doesn't. `pgnio._connect` tries IPv4 first with a 5 s connect timeout ([lessons.md](lessons.md) #12).
- chess.com archives can be large (thousands of games for busy players); we fetch only the newest months until `limit` games.
- chess.com games ending on time/resignation have no board outcome; the status line shows the PGN's `Result`/`Termination` while the moves are exactly the imported ones (`at_imported_end`).

Tests: `tests/test_review.py` (formulas, PGN, fake analyser, fake chess.com), `tests/test_web.py` (import, history, background review with a fake Stockfish).

_Last verified: 2026-12-19._
