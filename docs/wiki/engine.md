# Engine, encoding and actions

**Board** (`chessml/board.py`): squares 0..63 with a1 = 0, h8 = 63. Pieces are signed ints: +white / −black; 1 P, 2 N, 3 B, 4 R, 5 Q, 6 K. `turn` is +1 (white) / −1 (black). Castling rights are bits 1 WK, 2 WQ, 4 BK, 8 BQ. `board.squares` is a **mutable list**: copy it (`tuple(board.squares)`) before storing it (see [lessons.md](lessons.md)).

**Correctness:** perft matches the standard reference positions (`tests/test_perft.py`, the deep ones are `-m slow`). 0 parse errors on 8.1M real Lichess games.

**Speed (pure Python, one core):** about 7,300 plies/s of random play; about 6,800 SAN-parse+push/s.

## Observation: float32 (19, 8, 8), always from the side to move

When black is to move the board is mirrored (`sq ^ 56`), so one network plays both colours.

| Planes | Content |
|---|---|
| 0–5 | Our pieces P N B R Q K |
| 6–11 | Their pieces |
| 12 | All ones if white to move |
| 13–14 / 15–16 | Our / their castling rights (kingside, queenside) |
| 17 | En passant target square |
| 18 | Halfmove clock / 100 |

## Action: int in [0, 4672) = from_square × 73 + plane (AlphaZero layout, oriented)

| Planes | Meaning |
|---|---|
| 0–55 | Queen-like moves: direction × 7 + (distance − 1); dirs N, NE, E, SE, S, SW, W, NW. Queen promotions use these |
| 56–63 | Knight moves |
| 64–72 | Underpromotions: piece (N, B, R) × 3 + direction (capture-left, push, capture-right) |

Functions: `encode_board`, `move_to_action`, `action_to_move` (may return an illegal move: check legality), `legal_action_mask`.

**Rewards in `ChessEnv`:** +1 for delivering mate, else 0; draws auto-applied; `max_plies` truncates.
