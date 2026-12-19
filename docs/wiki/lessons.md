# Lessons learned (bugs and gotchas)

Read the entries for the area you're touching. Add one whenever a bug teaches something non-obvious.

1. **Shared mutable board state.** `position_record` stored `board.squares` (a list) by reference; after replaying the game every record held the final board. The first 500K-game dataset was silently wrong. **Snapshot** (`tuple(board.squares)`), and test that each record matches the board *at that ply*.
2. **Python stdout is block-buffered into pipes.** `python … | grep` showed nothing on Colab for thousands of steps. Use `python -u` and `grep --line-buffered`.
3. **Google Drive syncs a file only when it is closed.** A file kept open (`metrics.jsonl`) doesn't appear on other machines. Reopen it per write.
4. **A hidden overlay blocked the whole board.** `.promo { display:flex }` overrode the `hidden` attribute, so an invisible 45%-black layer swallowed every click and drag (and made the board look washed out). Global fix: `[hidden] { display:none !important; }`. **Test UI clicks by hit-testing** (`document.elementFromPoint`), not `el.click()`.
5. **`fetch` with no body was a GET.** The `api()` helper sends POST only when a body is given, so `/api/engine-move` got a 405. Always pass `{}`.
6. **Re-rendering during HTML5 drag cancels the drag.** Removing the dragged element aborts it. We use pointer events with a ghost piece and update classes in place.
7. **Windows quirks.** Piped stdout is cp1252, so chess glyphs crash: `sys.stdout.reconfigure(encoding="utf-8")`. Python one-liners in bash heredocs can turn `\\n` into real newlines; prefer the Edit tool for multi-line code edits.
8. **Background tool jobs die at 30 min.** Long matches and trainings must run as a detached process with output redirected to a log.
9. **Caches.** Browsers cache `/static/*.js`; after edits, reload with `fetch(…, {cache:'reload'})` or Ctrl+F5.
10. **Measure before believing.** A first 20-game ladder said SF-2000 was easier than SF-1800. That was noise plus Stockfish at only 100 ms/move. The official test used 1 s/move and 100 games.
11. **Search-quality settings vs speed.** Batch 32 gives the same move choices as batch 1 in our checks and is 12× faster. Re-check if c_puct or FPU change.
12. **Python HTTP and broken IPv6.** api.chess.com resolves to IPv6 first; this machine's IPv6 route hangs ~50 s before Python falls back (curl and browsers race both). Connect IPv4-first with a short timeout (`pgnio._connect`). Symptom: a fetch that is instant in curl takes a minute in Python.
13. **Verify formulas against source, not summaries.** Researcher summaries of lila were second-hand; reading `AccuracyPercent.scala`, `Advice.scala` and scalachess `eval.scala` with `gh api` showed the window padding, the harmonic-mean floor of 1, and that 0.1/0.2/0.3 thresholds are on a −1..1 scale (= 5/10/15 win%).
