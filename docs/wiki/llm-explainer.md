# LLM Explanations

**Rule (ADR 0004):** the LLM never analyses chess. It only puts engine facts into words.

**Pipeline** (`chessml_train/explain.py`):
1. `engine_facts(board, SearchResult, top=4)`: candidates in SAN with expected_score `(q+1)/2`, search_effort (visit share), policy_prior, notes (captures X, gives check, checkmate, castles, promotes), main_line in SAN, material_after_main_line; plus material_now and side_to_move.
2. `build_messages(facts, audience)`: system prompt "use ONLY the facts … only mention moves in the facts … 3–5 sentences … /no_think"; audience is `club` or `beginner`.
3. **Guardrail** `unknown_moves`: rejects named moves not in any candidate's main line. It only checks unambiguous SAN (piece moves, captures, castling, promotions); plain pawn pushes like "e4" look like squares and aren't checked. It does not check numbers.
4. `explain()`: one retry that tells the model what it got wrong, then `template_explanation` as a fallback. Backend exceptions also fall back. `strip_thinking` removes `<think>…</think>`.

**Backends** (`LLMBackend` protocol, `make_backend(kind, model)`):

| kind | Class | Default model | Notes |
|---|---|---|---|
| `ollama` | `OpenAICompatibleBackend` | `qwen3:8b` | `http://localhost:11434/v1` (env `OLLAMA_URL`) |
| `openai` | `OpenAICompatibleBackend` | (required `--llm-model`) | `OPENAI_API_KEY` |
| `hf` | `TransformersBackend` | `Qwen/Qwen3-1.7B` | FP16 in-process, lazy load, `enable_thinking=False`. **Never run with the real model yet** (download pending) |

**Status:** Ollama 0.40.x installed, `qwen3:8b` (5.2 GB, Q4) pulled, ~15–20 s per explanation on the RTX 3050 (first call loads the model). Verified end to end in the web app.

**Known quality issues:** Qwen uses `**bold**` (the UI renders it); it once called a 48% score an "advantage" (the guardrail doesn't check numbers).

**CLI:** `python -m chessml_train.explain --model runs/sl-10x128/best.pt --llm ollama --show-facts [--fen …]`.
Tests use a fake backend (`tests/test_explain.py`).
