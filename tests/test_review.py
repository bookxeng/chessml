import math

import pytest

from chessml import Board, Move, STARTING_FEN
from chessml_train.pgnio import chesscom_recent_games, movetext_tokens, parse_pgn
from chessml_train.review import (Analysis, Score, classify, game_accuracy, move_accuracy,
                                  review_game)

OPERA = """[Event "Paris"]
[White "Morphy"]
[Black "Duke Karl / Count Isouard"]
[Result "1-0"]

1. e4 e5 2. Nf3 d6 3. d4 Bg4 {pin} 4. dxe5 Bxf3 5. Qxf3 dxe5 6. Bc4 Nf6 7. Qb3 Qe7
8. Nc3 c6 9. Bg5 b5 10. Nxb5 cxb5 11. Bxb5+ Nbd7 12. O-O-O Rd8 13. Rxd7 Rxd7
14. Rd1 Qe6 15. Bxd7+ Nxd7 16. Qb8+ Nxb8 17. Rd8# 1-0
"""

CHESSCOM = """[Event "Live Chess"]
[Site "Chess.com"]
[White "alice"]
[Black "bob"]
[Result "0-1"]
[WhiteElo "1200"]
[BlackElo "1250"]

1. f3 {[%clk 0:09:58.1]} 1... e5 {[%clk 0:09:57.3]} 2. g4 {[%clk 0:09:55.0]} 2... Qh4# {[%clk 0:09:50.2]} 0-1

[Event "Live Chess"]
[White "carol"]
[Black "dave"]
[Result "1-0"]

1. e4 1-0
"""


# ------------------------------------------------------------------ PGN

def test_parse_pgn_strips_comments_numbers_and_result():
    g = parse_pgn(OPERA)
    assert g.headers["White"] == "Morphy" and g.result == "1-0"
    assert len(g.sans) == 33 and g.sans[-1] == "Rd8#" and g.sans[22] == "O-O-O"
    assert "Morphy vs Duke" in g.title()


def test_parse_pgn_chesscom_clock_comments_and_first_game_only():
    g = parse_pgn(CHESSCOM)
    assert g.sans == ["f3", "e5", "g4", "Qh4#"]
    assert g.headers["White"] == "alice" and g.headers["BlackElo"] == "1250"


def test_movetext_tokens_variations_nags_annotations():
    toks = movetext_tokens("1.e4 $1 e5!? (1...c5 2.Nf3 (2.c3)) 2. Nf3?! Nc6 ; comment\n3.Bb5 *")
    assert toks == ["e4", "e5!?", "Nf3?!", "Nc6", "Bb5"]


def test_parse_pgn_custom_start_position():
    g = parse_pgn('[SetUp "1"]\n[FEN "8/P6k/8/8/8/8/8/K7 w - - 0 1"]\n\n1. a8=Q *')
    assert g.start_fen.startswith("8/P6k") and g.sans == ["a8=Q"]


@pytest.mark.parametrize("text, msg", [
    ("", "empty"),
    ("1. e4 e5 2. Ke3", "move 2"),
    ('[Variant "Chess960"]\n\n1. e4', "standard"),
    ('[Event "x"]\n\n*', "no moves"),
])
def test_parse_pgn_errors(text, msg):
    with pytest.raises(ValueError, match=msg):
        parse_pgn(text)


def test_chesscom_recent_games_newest_first_and_standard_only():
    data = {
        "https://api.chess.com/pub/player/alice/games/archives":
            {"archives": ["https://api.chess.com/pub/player/alice/games/2026/11",
                          "https://api.chess.com/pub/player/alice/games/2026/12"]},
        "https://api.chess.com/pub/player/alice/games/2026/11":
            {"games": [{"rules": "chess", "pgn": "1. e4 *", "white": {"username": "old"}, "black": {}}]},
        "https://api.chess.com/pub/player/alice/games/2026/12":
            {"games": [{"rules": "chess", "pgn": "1. d4 *", "white": {"username": "a", "rating": 1}, "black": {"username": "b"}},
                       {"rules": "chess960", "pgn": "1. e4 *", "white": {}, "black": {}},
                       {"rules": "chess", "pgn": "1. c4 *", "white": {"username": "new"}, "black": {}}]},
    }
    games = chesscom_recent_games("Alice", limit=10, get_json=data.__getitem__)
    assert [g["white"] for g in games] == ["new", "a", "old"]
    assert len(chesscom_recent_games("alice", limit=1, get_json=data.__getitem__)) == 1
    with pytest.raises(ValueError):
        chesscom_recent_games("bad name!", get_json=data.__getitem__)


# ------------------------------------------------------------------ formulas (Lichess)

def test_win_percent_matches_lichess():
    assert Score(cp=0).win_percent() == pytest.approx(50)
    assert Score(cp=100).win_percent() == pytest.approx(50 + 50 * (2 / (1 + math.exp(-0.368208)) - 1))
    assert Score(cp=5000).win_percent() == Score(cp=1000).win_percent()   # clamped
    assert Score(mate=3).win_percent() == Score(cp=1000).win_percent()    # mate = ceiling
    assert Score(mate=-2).win_percent() == pytest.approx(100 - Score(mate=2).win_percent())
    assert Score(mate=-2).label() == "#-2" and Score(cp=-35).label() == "-0.35"


def test_move_accuracy_curve():
    assert move_accuracy(60, 60) == 100 and move_accuracy(40, 70) == 100
    assert move_accuracy(100, 0) == 0
    assert move_accuracy(60, 50) == pytest.approx(103.1668100711649 * math.exp(-0.4354415386753951) - 3.166924740191411 + 1)


def test_classify_thresholds():
    assert classify(0, True, False) == "best"
    assert classify(1, False, False) == "excellent"
    assert classify(3, False, False) == "good"
    assert classify(5, False, False) == "inaccuracy"     # Lichess: 0.1 winning chances = 5 win%
    assert classify(10, False, False) == "mistake"
    assert classify(15, False, False) == "blunder"
    assert classify(40, False, True) == "forced"


def test_game_accuracy_perfect_and_blundering_sides():
    flat = [50.0] * 21
    assert game_accuracy(flat, True) == pytest.approx((100, 100))
    # Black loses 4 win% with each of its moves (move accuracy ~84.5); white never loses any.
    wins = [50.0]
    for _ in range(10):
        wins += [wins[-1], wins[-1] + 4]
    white, black = game_accuracy(wins, True)
    assert white == pytest.approx(100) and black == pytest.approx(84.5, abs=0.1)
    assert game_accuracy([50.0], True) == (None, None)


# ------------------------------------------------------------------ review_game

def fake_analyse(best_for: dict[str, str] | None = None, cp_after: dict[int, int] | None = None):
    """An analyser that says 0.00 everywhere except `cp_after[ply]` (white's view)."""
    calls = []

    def analyse(start_fen, moves, turn):
        calls.append(len(moves))
        board = Board(start_fen)
        for m in moves:
            board.push(Move.from_uci(m))
        legal = board.legal_moves()
        best = (best_for or {}).get(board.fen().split(" ")[0], legal[0].uci())
        return Analysis(Score(cp=(cp_after or {}).get(len(moves), 0)), best, [best], 12)
    analyse.calls = calls
    return analyse


def test_review_game_labels_a_blunder_and_finds_mate():
    sans = ["f3", "e5", "g4", "Qh4#"]
    an = fake_analyse(cp_after={2: -100, 3: -1000})   # g4 walks into mate in one
    r = review_game(STARTING_FEN, sans, an)
    assert an.calls == [0, 1, 2, 3]          # the mated final position is not sent to Stockfish
    labels = [m["label"] for m in r["moves"]]
    assert labels[2] == "blunder"             # -1.00 -> -10.00
    assert r["evals"][-1]["label"] == "0-1" and r["evals"][-1]["win"] < 5
    assert r["moves"][1]["color"] == "black" and r["moves"][1]["label"] in {"best", "excellent", "good"}
    assert r["counts"]["white"]["blunder"] == 1
    assert r["accuracy"]["black"] > r["accuracy"]["white"]
    assert r["moves"][2]["best_san"] is not None and r["moves"][3]["eval_after"]["label"] == "0-1"


def test_review_game_forced_move_and_progress():
    seen = []
    fen = "7k/6Q1/8/8/8/8/8/K7 b - - 0 1"   # in check; the only legal move is Kxg7
    assert len(Board(fen).legal_moves()) == 1
    r = review_game(fen, ["Kxg7"], fake_analyse(), lambda d, t: seen.append((d, t)))
    assert seen[-1] == (2, 2)
    assert r["moves"][0]["label"] == "forced" and r["moves"][0]["color"] == "black"
    assert r["accuracy"]["white"] is None and r["accuracy"]["black"] == pytest.approx(100)


def test_parse_pgn_more_edge_cases():
    g = parse_pgn("1. e4 {a comment\n[%clk 0:01:00]} 1. ... e5 2. Nf3 Nc6 3. Bb5 a6 *")
    assert g.sans == ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6"]
    with pytest.raises(ValueError, match="not to move is in check"):
        parse_pgn('[FEN "7k/8/8/8/8/8/1q6/K7 b - - 0 1"]\n\n1... Kg7 *')


def test_parse_pgn_reports_moves_after_an_automatic_draw():
    shuffle = "1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6 4. Ng1 Ng8 5. e4 e5 *"   # threefold after 4...Ng8
    g = parse_pgn(shuffle)
    assert len(g.sans) == 8 and g.dropped == 2


class FakeProc:
    """Plays back canned Stockfish output for StockfishAnalyser."""

    def __init__(self, replies):
        import io
        self.stdin = io.StringIO()
        self.stdout = io.StringIO("".join(line + "\n" for line in replies))

    def poll(self):
        return None

    def wait(self, timeout=None):
        return 0


def analyser_with(replies, monkeypatch):
    from chessml_train import review
    monkeypatch.setattr(review.subprocess, "Popen", lambda *a, **k: FakeProc(replies))
    return review.StockfishAnalyser("fake", depth=12)


HANDSHAKE = ["id name Stockfish 19", "id author the Stockfish developers", "uciok", "readyok"]


def test_stockfish_analyser_parses_uci_and_flips_black_scores(monkeypatch):
    sf = analyser_with(HANDSHAKE + [
        "info depth 10 seldepth 12 multipv 1 score cp 40 nodes 1 pv e7e5 g1f3",
        "info depth 11 multipv 2 score cp -900 pv a7a6",          # not the main line
        "info depth 12 multipv 1 score cp 999 lowerbound pv h7h5",  # only a bound
        "info depth 12 multipv 1 score cp 55 pv e7e5 g1f3 b8c6",
        "bestmove e7e5 ponder g1f3",
    ], monkeypatch)
    assert sf.name == "Stockfish 19"
    a = sf.analyse(STARTING_FEN, ["e2e4"], turn=-1)      # black to move: +55 for black
    assert a.score == Score(cp=-55) and a.best == "e7e5" and a.depth == 12
    assert a.pv == ["e7e5", "g1f3", "b8c6"]
    assert "position fen " + STARTING_FEN + " moves e2e4" in sf.proc.stdin.getvalue()


def test_stockfish_analyser_mate_scores_and_no_best_move(monkeypatch):
    from chessml import BLACK, WHITE
    sf = analyser_with(HANDSHAKE + [
        "info depth 5 multipv 1 score mate 1 pv d8h4", "bestmove d8h4",   # black (to move) mates in 1
        "bestmove (none)",
    ], monkeypatch)
    a = sf.analyse(STARTING_FEN, ["f2f3", "e7e5", "g2g4"], turn=BLACK)
    assert a.score == Score(mate=-1) and a.score.label() == "#-1" and a.best == "d8h4"
    b = sf.analyse(STARTING_FEN, [], turn=WHITE)
    assert b.best is None and b.score == Score(cp=0)
