"""Game review: Stockfish analyses every position of a finished game, then each move gets a
label (Best ... Blunder), each player an accuracy %, and the game an eval graph.

Formulas follow Lichess (lila, modules/analyse: WinPercent.scala, AccuracyPercent.scala,
Advice.scala); see docs/wiki/game-review.md. Stockfish is only ever an analyser here, never a
source of training data (ADR 0001).

    python -m chessml_train.review game.pgn --depth 14
"""
from __future__ import annotations

import math
import statistics
import subprocess
from dataclasses import dataclass, field
from typing import Callable

from chessml import Board, Move, WHITE, parse_san

# ------------------------------------------------------------------ formulas (Lichess)

WIN_K = 0.00368208          # WinPercent: logistic slope per centipawn
CP_CEILING = 1000           # cp is clamped to +-1000 before conversion
MATE_CP = 1000              # a forced mate counts as the ceiling


@dataclass(frozen=True)
class Score:
    """An engine evaluation from WHITE's point of view: centipawns, or mate in N (+ = white mates)."""
    cp: int | None = None
    mate: int | None = None
    final: str | None = None   # "1-0" / "0-1" / "1/2-1/2" when the game is over in this position

    def capped_cp(self) -> int:
        if self.mate is not None:
            return MATE_CP if self.mate > 0 else -MATE_CP
        return max(-CP_CEILING, min(CP_CEILING, self.cp or 0))

    def win_percent(self) -> float:
        """White's winning chances, 0..100."""
        return 50 + 50 * (2 / (1 + math.exp(-WIN_K * self.capped_cp())) - 1)

    def label(self) -> str:
        if self.final:
            return self.final
        if self.mate is not None:
            return f"#{self.mate}" if self.mate > 0 else f"#-{-self.mate}"
        return f"{self.cp / 100:+.2f}"

    def as_json(self) -> dict:
        return {"cp": self.cp, "mate": self.mate, "label": self.label(),
                "win": round(self.win_percent(), 2)}


def move_accuracy(win_before: float, win_after: float) -> float:
    """Accuracy of one move from the mover's win% before and after it (Lichess)."""
    if win_after >= win_before:
        return 100.0
    diff = win_before - win_after
    raw = 103.1668100711649 * math.exp(-0.04354415386753951 * diff) - 3.166924740191411
    return max(0.0, min(100.0, raw + 1))  # +1: uncertainty bonus, as Lichess does


def game_accuracy(wins_white: list[float], white_first: bool) -> tuple[float | None, float | None]:
    """Per-player game accuracy, as Lichess computes it (AccuracyPercent.gameAccuracy): the mean
    of a volatility-weighted mean and a harmonic mean of the move accuracies.
    `wins_white` = white's win% for every position, ply 0..n. Returns (white, black)."""
    n = len(wins_white) - 1
    if n < 1:
        return None, None
    window = max(2, min(8, n // 10))
    first = wins_white[:window]
    windows = [first] * (min(window, len(wins_white)) - 2)
    windows += [wins_white[i:i + window] for i in range(len(wins_white) - window + 1)] or [wins_white]
    weights = [max(0.5, min(12.0, statistics.pstdev(w))) for w in windows]
    per_colour: dict[bool, list[tuple[float, float]]] = {True: [], False: []}
    for i in range(n):
        is_white = (i % 2 == 0) == white_first
        before, after = wins_white[i], wins_white[i + 1]
        if not is_white:
            before, after = 100 - before, 100 - after
        per_colour[is_white].append((move_accuracy(before, after), weights[i]))
    out = []
    for is_white in (True, False):
        pairs = per_colour[is_white]
        if not pairs:
            out.append(None)
            continue
        weighted = sum(a * w for a, w in pairs) / sum(w for _, w in pairs)
        harmonic = len(pairs) / sum(1 / max(1.0, a) for a, _ in pairs)
        out.append((weighted + harmonic) / 2)
    return out[0], out[1]


# Labels, from the mover's loss in win% (chess.com-style names, Lichess thresholds for the
# bad ones: winning-chances drop 0.1 / 0.2 / 0.3 on a -1..1 scale = 5 / 10 / 15 win%).
LABELS = ["best", "excellent", "good", "inaccuracy", "mistake", "blunder", "forced"]


def classify(loss: float, played_best: bool, forced: bool) -> str:
    if forced:
        return "forced"
    if played_best or loss < 0.5:
        return "best"
    if loss < 2:
        return "excellent"
    if loss < 5:
        return "good"
    if loss < 10:
        return "inaccuracy"
    if loss < 15:
        return "mistake"
    return "blunder"


# ------------------------------------------------------------------ Stockfish analyser

@dataclass
class Analysis:
    score: Score            # from WHITE's point of view
    best: str | None        # UCI of the engine's best move, None in terminal positions
    pv: list[str] = field(default_factory=list)
    depth: int = 0


class StockfishAnalyser:
    """Full-strength Stockfish for analysis (no UCI_LimitStrength), searching to a fixed depth."""

    def __init__(self, path: str, depth: int = 14, threads: int = 4, hash_mb: int = 128):
        self.depth = depth
        self.proc = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.name = "Stockfish"
        self._send("uci")
        while (line := self._wait("id name ", "uciok")).startswith("id name "):
            self.name = line[len("id name "):]
        self._send(f"setoption name Threads value {threads}")
        self._send(f"setoption name Hash value {hash_mb}")
        self._send("ucinewgame")
        self._send("isready")
        self._wait("readyok")

    def _send(self, line: str) -> None:
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _wait(self, *prefixes: str) -> str:
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Stockfish exited unexpectedly")
            if line.startswith(prefixes):
                return line.strip()

    def analyse(self, start_fen: str, moves: list[str], turn: int) -> Analysis:
        """Analyse the position after `moves` (UCI) from `start_fen`. The move history is sent
        so Stockfish sees repetitions. `turn` is the side to move (to flip the score to white)."""
        cmd = f"position fen {start_fen}" + (" moves " + " ".join(moves) if moves else "")
        self._send(cmd)
        self._send(f"go depth {self.depth}")
        score, pv, depth = None, [], 0
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Stockfish exited unexpectedly")
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "bestmove":
                best = parts[1] if len(parts) > 1 and parts[1] != "(none)" else None
                break
            if parts[0] != "info" or "score" not in parts or "lowerbound" in parts or "upperbound" in parts:
                continue
            if "multipv" in parts and parts[parts.index("multipv") + 1] != "1":
                continue
            i = parts.index("score")
            kind, value = parts[i + 1], int(parts[i + 2])
            score = Score(cp=value) if kind == "cp" else Score(mate=value)
            depth = int(parts[parts.index("depth") + 1]) if "depth" in parts else depth
            pv = parts[parts.index("pv") + 1:] if "pv" in parts else pv
        if score is None:
            score = Score(cp=0)
        if turn != WHITE:  # UCI scores are from the side to move
            score = Score(cp=None if score.cp is None else -score.cp,
                          mate=None if score.mate is None else -score.mate)
        return Analysis(score, best, pv, depth)

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self._send("quit")
                self.proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):  # don't mask the real error
                self.proc.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ------------------------------------------------------------------ the review

def _terminal_score(board: Board) -> Score | None:
    outcome = board.outcome()
    if outcome is None:
        return None
    if outcome.winner is None:
        return Score(cp=0, final="1/2-1/2")
    # A mate counts as +-1000 cp, like Lichess.
    return Score(mate=1, final="1-0") if outcome.winner == WHITE else Score(mate=-1, final="0-1")


def review_game(start_fen: str, sans: list[str], analyse: Callable[[str, list[str], int], Analysis],
                progress: Callable[[int, int], None] | None = None) -> dict:
    """Analyse every position of the game and label every move.

    `analyse(start_fen, uci_moves, turn)` returns an Analysis from white's point of view
    (StockfishAnalyser.analyse, or a fake in tests)."""
    from chessml import move_to_san

    board = Board(start_fen)
    white_first = board.turn == WHITE
    ucis: list[str] = []
    boards: list[Board] = [board.copy()]
    forced: list[bool] = []
    for san in sans:
        legal = board.legal_moves()
        move = parse_san(board, san)
        forced.append(len(legal) == 1)
        ucis.append(move.uci())
        board.push(move)
        boards.append(board.copy())

    total = len(boards)
    analyses: list[Analysis] = []
    for i, b in enumerate(boards):
        term = _terminal_score(b)
        analyses.append(Analysis(term, None) if term is not None else analyse(start_fen, ucis[:i], b.turn))
        if progress:
            progress(i + 1, total)

    wins = [a.score.win_percent() for a in analyses]
    moves = []
    for i, san in enumerate(sans):
        before = boards[i]
        mover_white = before.turn == WHITE
        wb, wa = wins[i], wins[i + 1]
        if not mover_white:
            wb, wa = 100 - wb, 100 - wa
        loss = max(0.0, wb - wa)
        best_uci = analyses[i].best
        played_best = best_uci == ucis[i]
        acc = move_accuracy(wb, wa)
        label = classify(loss, played_best, forced[i])
        best_san = None
        if best_uci and not played_best:
            best_move = Move.from_uci(best_uci)
            if best_move in before.legal_moves():
                best_san = move_to_san(before, best_move)
        moves.append({
            "ply": i + 1, "san": san, "uci": ucis[i], "color": "white" if mover_white else "black",
            "label": label, "loss": round(loss, 2), "accuracy": round(acc, 1),
            "best_san": best_san, "best_uci": None if played_best else best_uci,
            "eval_before": analyses[i].score.as_json(), "eval_after": analyses[i + 1].score.as_json(),
        })

    acc_white, acc_black = game_accuracy(wins, white_first)
    counts = {c: {l: 0 for l in LABELS} for c in ("white", "black")}
    for m in moves:
        counts[m["color"]][m["label"]] += 1
    return {
        "moves": moves,
        "evals": [a.score.as_json() for a in analyses],   # one per position, ply 0..n
        "accuracy": {"white": None if acc_white is None else round(acc_white, 1),
                     "black": None if acc_black is None else round(acc_black, 1)},
        "counts": counts,
        "depth": max((a.depth for a in analyses), default=0),
    }
