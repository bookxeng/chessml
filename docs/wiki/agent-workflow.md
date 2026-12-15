# Agent workflow for big work

Use this for any **big task**: a new feature over roughly 3 files, a refactor, a design question with real options, or research into external libraries or APIs. Small fixes skip it.

Agents live in `.claude/agents/`:

| Agent | Model | Role | Tools |
|---|---|---|---|
| `researcher` | **Haiku** | Cheap fact-finding. One focused question each; several run in parallel. Wiki first, then code, then web. Cited findings only | Read, Grep, Glob, WebSearch, WebFetch (read-only) |
| `judge` | **Opus** | Verifies researchers' claims, picks one plan, later reviews the implementation | Read, Grep, Glob, Bash (read-only use) |

## The loop

```
1. Main session: split the task into 2–4 focused questions
2. researcher ×N (Haiku, parallel) → cited reports
3. judge (Opus): verify claims → choose ONE plan → list decisions for the user
4. Main session: ask the user any open decisions, then implement + test
5. judge (Opus): review diff + test run → APPROVE / CHANGES / REJECT
6. Main session: fix findings → update docs/wiki pages → commit / PR
```

## Rules

- Researchers never decide; the judge never edits. The main session implements.
- Give every agent the wiki entry point (`docs/wiki/index.md`) and the exact question. Each agent starts with no context, so say what you already know.
- The judge's "decisions for the user" go to the user. They are not settled silently.
- Any researcher-reported **stale wiki** line is fixed in the same change.
- Keep reports short (the researcher format caps them at about 400 words); the point is to save the main session's context.

## Context budget

The project setting `autoCompactWindow: 400000` (`.claude/settings.json`) makes the session auto-compact at a 400K-token window. After a compaction, re-orient from `docs/wiki/index.md` and [roadmap.md](roadmap.md) instead of re-reading code.
