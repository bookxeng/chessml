# chessml: instructions for Claude

**Start every task at `docs/wiki/index.md`** and read only the pages you need. The wiki is the project's memory (architecture, numbers, commands, decisions, past bugs). Prefer it to re-reading code or old conversation.

- Terms: `CONTEXT.md`. Decisions: `docs/adr/`. Past bugs: `docs/wiki/lessons.md`. Status and next steps: `docs/wiki/roadmap.md`.
- Code beats wiki. If they disagree, fix the wiki page in the same change.
- **Every change that alters behaviour, commands, results or decisions updates the matching wiki page.**

## Big work: use the agent workflow (`docs/wiki/agent-workflow.md`)

For new features, refactors, design questions or external research:
1. Several `researcher` agents (**Haiku**) in parallel, one focused question each, with cited answers.
2. A `judge` agent (**Opus**) verifies the research and picks one plan; open decisions go to the user.
3. Implement and test in the main session.
4. The `judge` reviews the diff before commit; fix its findings; update the wiki.

Small fixes don't need agents.

## Project rules

- `chessml` stays numpy-only (never import torch there). ML code goes in `chessml_train`.
- Before claiming done: `python -m pytest -m "not slow" -q`; for UI changes, exercise the real page in the browser (hit-testing, not `el.click()`).
- Git: feature branch from fresh `main`, PR via `gh`, the user merges. Commit or open a PR only when the user asks.
- Long jobs (training, 100-game matches) run as detached processes; background tool jobs die at 30 min.
