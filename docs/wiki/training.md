# Training (Supervised model)

## ChessNet (`chessml_train/model.py`)

```
input 19×8×8 → stem conv3×3 + BN + ReLU → N residual blocks (conv-BN-ReLU-conv-BN + skip)
  ├─ Policy head: conv3×3 → conv3×3 to 73 planes → flatten_policy → 4672 logits (square×73+plane)
  └─ Value head:  conv1×1 → dense → dense → 3 logits (win, draw, loss for the side to move)
```

`NetConfig(blocks=10, filters=128, value_channels=32, value_hidden=128)` gives **3,475,084 parameters** (`sl-10x128`). The policy head is convolutional so its output lines up with the action layout without a dense layer.

## Trainer (`chessml_train/train.py`)

- Loss = policy cross-entropy (vs the human move) + value cross-entropy (W/D/L target = 1 − result). No legal-move mask in the loss (too slow on Colab's 2 CPUs; the player masks at play time).
- AdamW lr 1e-3, wd 1e-4, 1,000 warmup steps then cosine decay; batch 1024; fp16 autocast + GradScaler on CUDA.
- Writes `latest.pt` (full state) and `best.pt` (lowest val loss) every `--eval-every` steps, plus `metrics.jsonl` (reopened per write so Google Drive syncs it). **Rerunning the same command resumes.**
- Data order is a pure function of (seed, epoch), so resuming skips exactly the batches already seen.

## Colab

`notebooks/train_supervised.ipynb` (T4): set `BRANCH`, copy shards from Drive to `/content/data`, train with `--out "{DRIVE}/checkpoints/{RUN}"`, plot curves, run the 100-game check. `notebooks/colab_setup.ipynb` needs a `GITHUB_TOKEN` Colab secret (fine-grained, read-only, this repo). Colab is Python 3.13: code that runs there must avoid 3.14-only features.

## Result: `sl-10x128` (2 epochs, 74,000 of 74,194 steps)

| | step 2k | step 74k |
|---|---|---|
| Val move accuracy | 38.5% | **53.2%** |
| Val policy loss | 2.08 | 1.41 |
| Val value loss | 0.911 | 0.845 |

No overfitting (train ≈ val). Plateaued after ~64K steps. Speed: ~6,300 pos/s on the RTX 3050, ~6,900–7,200 on the T4 (CPU-bound). Raw policy vs RandomPlayer: +95 =5 −0 (97.5%).

**Checkpoint:** `runs/sl-10x128/best.pt` (local copy) and `D:\My Drive\chessml\checkpoints\sl-10x128\`.
