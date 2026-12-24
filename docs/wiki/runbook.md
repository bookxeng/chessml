# Runbook

## Environment (dev PC)

- Windows 11, Python 3.14 (Colab: 3.13), RTX 3050 **8 GB**, 16 cores, PyTorch 2.14 + CUDA 13 (`cu130` wheels).
- Repo `E:\code\chessml` (GitHub `bookxeng/chessml`, private). `gh` is installed and logged in (`C:\Program Files\GitHub CLI\gh.exe`).
- Google Drive for desktop: `D:\My Drive\chessml\{data,selfplay,checkpoints}`.
- Stockfish 19: `E:\tools\stockfish\stockfish-windows-x86-64-universal.exe`.
- Ollama: `%LOCALAPPDATA%\Programs\Ollama\ollama.exe`, models: `qwen3:8b`.
- Obsidian vault with ML notes: `E:\code\note\100 Machine Learning\`.

## Commands

| Task | Command |
|---|---|
| Install | `pip install -e ".[dev,train,llm,web]"` (CUDA torch: `pip install torch --index-url https://download.pytorch.org/whl/cu130`) |
| Fast tests (~30 s) | `python -m pytest -m "not slow" -q` |
| All tests | `python -m pytest` |
| GPU check | `python -m chessml_train.env_check` |
| Build dataset | `python -m chessml_train.lichess --month 2026-08 --games 500000 --out data/lichess-2026-08` |
| Train / resume | `python -m chessml_train.train --data data/lichess-2026-08 --out runs/sl-10x128` |
| Match | `python -m chessml_train.arena --model runs/sl-10x128/best.pt --simulations 800 --opponent stockfish --elo 2000 --movetime 1000 --games 100` |
| Terminal play | `python -m chessml_train.play --model runs/sl-10x128/best.pt --simulations 800 --device cuda --llm ollama` |
| Explain one position | `python -m chessml_train.explain --model runs/sl-10x128/best.pt --llm ollama --show-facts` |
| Web app | `python -m chessml_train.web --model runs/sl-10x128/best.pt --device cuda --llm ollama --stockfish E:\tools\stockfish\stockfish-windows-x86-64-universal.exe` (Stockfish only needed for game review) |
| Engine-only CLI | `python -m chessml` |

## Git workflow

Feature branch from fresh `main` → commit (`Co-Authored-By: Claude …` trailer) → push → PR with `gh pr create` → the user merges. Commit messages explain *why*. Never push to `main` directly.
