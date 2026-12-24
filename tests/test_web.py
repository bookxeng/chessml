import json
import shutil
import subprocess

import pytest

pytest.importorskip("torch")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from chessml import BLACK, WHITE
from chessml_train.model import ChessNet, NetConfig
from chessml_train.session import GameSession
from chessml_train.web import STATIC, create_app

TINY = NetConfig(blocks=1, filters=8, value_channels=2, value_hidden=8)
PROMOTION = "8/P6k/8/8/8/8/8/K7 w - - 0 1"


class FakeLLM:
    name = "fake-llm"

    def complete(self, messages):
        return f"{json.loads(messages[1]['content'])['best_move']} is best."


@pytest.fixture
def game():
    return GameSession(ChessNet(TINY).eval(), simulations=16, llm=FakeLLM())


@pytest.fixture
def client(game):
    return TestClient(create_app(game))


def test_session_play_mode_turns_and_undo(game):
    game.new_game(WHITE)
    assert not game.model_to_move
    game.play("e4")
    assert game.model_to_move
    with pytest.raises(ValueError):
        game.play("e5")  # not the human's turn
    decision = game.model_move()
    assert decision.search is not None and decision.position.fen() != game.board.fen()
    assert len(game.sans) == 2 and not game.model_to_move
    assert game.undo() == 2 and game.sans == [] and game.last_decision is None


def test_session_analysis_mode_moves_both_sides(game):
    game.new_game(None)
    for move in ("e4", "e5", "Nf3"):
        game.play(move)
    assert game.mode == "analysis" and not game.model_to_move
    assert game.undo() == 1 and game.sans == ["e4", "e5"]


def test_session_raw_policy_and_explain_rules(game):
    game.set_simulations(0)
    game.new_game(BLACK)
    d = game.model_move()
    assert d.search is None
    with pytest.raises(ValueError):
        game.explain_last()  # raw policy has no search to explain
    with pytest.raises(ValueError):
        game.analyse()


def test_index_and_static(client):
    assert "chessml" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    page = client.get("/").text
    assert client.get("/static/sounds.js").status_code == 200
    assert page.index("sounds.js") < page.index("app.js")  # app.js uses Sound


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_sounds_follow_the_move_notation():
    cases = [("e4", False), ("Nxf7", False), ("exd6", False), ("O-O-O+", False), ("Bb5+", False),
             ("Qxf7#", True), ("exd8=Q+", False), ("Kh1", True), ("Qg6+", True)]
    script = ("const {soundsFor, Sound} = require(process.argv[1]);"
              "const out = JSON.parse(process.argv[2]).map(([san, end]) => soundsFor(san, end));"
              "console.log(JSON.stringify({out, names: Sound.names}));")
    run = subprocess.run(["node", "-e", script, str(STATIC / "sounds.js"), json.dumps(cases)],
                         capture_output=True, text=True, check=True)
    got = json.loads(run.stdout)
    assert got["out"] == [["move"], ["capture"], ["capture"], ["castle", "check"], ["move", "check"],
                          ["capture", "mate"], ["capture", "promote", "check"], ["move", "end"], ["move", "end"]]
    assert {name for effects in got["out"] for name in effects} <= set(got["names"])


def test_state_at_start(client):
    s = client.get("/api/state").json()
    assert s["turn"] == "white" and s["mode"] == "play" and len(s["legal"]) == 20
    assert abs(sum(s["eval"].values()) - 1) < 1e-4 and s["llm"] == "fake-llm"


def test_play_engine_move_undo_flow(client):
    s = client.post("/api/move", json={"move": "e2e4"}).json()
    assert s["san"] == "e4" and s["state"]["model_to_move"]
    r = client.post("/api/engine-move").json()
    assert r["state"]["turn"] == "white" and len(r["state"]["sans"]) == 2
    assert r["search"]["candidates"][0]["engine_choice"]
    assert client.post("/api/undo", json={}).json()["sans"] == []


def test_illegal_move_is_a_400(client):
    r = client.post("/api/move", json={"move": "e2e5"})
    assert r.status_code == 400 and "illegal" in r.json()["detail"]


def test_analysis_board_with_fen_and_promotion(client):
    s = client.post("/api/new", json={"mode": "analysis", "fen": PROMOTION}).json()
    promos = [m["uci"] for m in s["legal"] if m["from"] == "a7"]
    assert sorted(promos) == ["a7a8b", "a7a8n", "a7a8q", "a7a8r"]
    r = client.post("/api/analyse", json={}).json()
    assert r["search"]["best"] in {m["uci"] for m in s["legal"]}
    s = client.post("/api/move", json={"move": "a7a8n"}).json()["state"]
    assert s["sans"] == ["a8=N"] and s["turn"] == "black"


def test_bad_fen_is_a_400(client):
    assert client.post("/api/new", json={"mode": "analysis", "fen": "not a fen"}).status_code == 400


def test_new_game_as_black_waits_for_model(client):
    s = client.post("/api/new", json={"mode": "play", "color": "black"}).json()
    assert s["human"] == "black" and s["model_to_move"]


def test_explain_last_and_position(client):
    assert client.post("/api/explain", json={"target": "last"}).status_code == 400  # model hasn't moved
    client.post("/api/move", json={"move": "d2d4"})
    client.post("/api/engine-move")
    x = client.post("/api/explain", json={"target": "last"}).json()["explanation"]
    assert x["source"] == "llm" and x["text"].endswith("is best.")
    client.post("/api/new", json={"mode": "analysis"})
    x = client.post("/api/explain", json={"target": "position"}).json()["explanation"]
    assert x["move"] == x["facts"]["best_move"]


def test_settings(client):
    s = client.post("/api/settings", json={"simulations": 0, "audience": "beginner"}).json()
    assert s["simulations"] == 0 and s["audience"] == "beginner"
    assert client.post("/api/settings", json={"audience": "grandmaster"}).status_code == 400


# ------------------------------------------------------------------ game review features

FOOLS_MATE = '[White "alice"]\n[Black "bob"]\n[Result "0-1"]\n\n1. f3 {[%clk 0:09:58]} e5 2. g4 Qh4# 0-1'


def test_state_history_for_stepping_through(client):
    client.post("/api/new", json={"mode": "analysis"})
    client.post("/api/move", json={"move": "e4"})
    s = client.post("/api/move", json={"move": "e5"}).json()["state"]
    h = s["history"]
    assert len(h) == 3 and h[0]["last_move"] is None and h[0]["turn"] == "white"
    assert h[1]["last_move"] == {"from": "e2", "to": "e4"} and h[2]["pieces"] == s["pieces"]


def test_import_pgn(client):
    s = client.post("/api/import", json={"pgn": FOOLS_MATE}).json()
    assert s["mode"] == "analysis" and s["sans"] == ["f3", "e5", "g4", "Qh4#"]
    assert s["outcome"]["result"] == "0-1" and s["headers"]["White"] == "alice"
    assert len(s["history"]) == 5 and s["history"][4]["in_check"]
    r = client.post("/api/import", json={"pgn": "1. e4 e5 2. Ke3"})
    assert r.status_code == 400 and "move 2" in r.json()["detail"]
    assert client.post("/api/new", json={"mode": "analysis"}).json()["headers"] == {}


def test_review_without_stockfish_is_a_400(client):
    client.post("/api/import", json={"pgn": FOOLS_MATE})
    assert client.get("/api/review").json()["available"] is False
    r = client.post("/api/review", json={"depth": 10})
    assert r.status_code == 400 and "Stockfish" in r.json()["detail"]


def test_review_runs_in_background_and_belongs_to_its_game(game, monkeypatch):
    import time

    from chessml_train import web
    from chessml_train.review import Analysis, Score

    class FakeStockfish:
        name = "FakeFish 1"

        def __init__(self, path, depth):
            pass

        def analyse(self, start_fen, moves, turn):
            return Analysis(Score(cp=-50 * len(moves)), None, [], 8)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    monkeypatch.setattr(web, "StockfishAnalyser", FakeStockfish)
    client = TestClient(create_app(game, stockfish="fake-stockfish"))
    client.post("/api/import", json={"pgn": FOOLS_MATE})
    assert client.post("/api/review", json={"depth": 10}).json()["status"] in {"running", "done"}
    for _ in range(100):
        r = client.get("/api/review").json()
        if r["status"] == "done":
            break
        time.sleep(0.02)
    res = r["result"]
    assert r["status"] == "done" and len(res["moves"]) == 4 and len(res["evals"]) == 5
    assert res["evals"][-1]["label"] == "0-1" and set(res["accuracy"]) == {"white", "black"}
    assert res["engine"] == "FakeFish 1"
    # A different game: the old review no longer applies.
    client.post("/api/new", json={"mode": "analysis"})
    assert client.get("/api/review").json()["status"] == "idle"
    assert client.post("/api/review", json={}).status_code == 400   # no moves


def test_chesscom_endpoint_reports_bad_usernames(client):
    r = client.post("/api/chesscom", json={"username": "not a name!"})
    assert r.status_code == 400


def test_new_review_cancels_a_running_one(game, monkeypatch):
    import threading
    import time

    from chessml_train import web
    from chessml_train.review import Analysis, Score

    gate = threading.Event()

    class SlowStockfish:
        name = "slow"

        def __init__(self, path, depth):
            pass

        def analyse(self, start_fen, moves, turn):
            gate.wait(2)
            return Analysis(Score(cp=0), None, [], 1)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    monkeypatch.setattr(web, "StockfishAnalyser", SlowStockfish)
    client = TestClient(create_app(game, stockfish="fake"))
    client.post("/api/import", json={"pgn": FOOLS_MATE})
    assert client.post("/api/review", json={}).json()["status"] == "running"
    client.post("/api/import", json={"pgn": "1. e4 e5 *"})
    assert client.post("/api/review", json={}).status_code == 200   # no "still running" error
    gate.set()
    for _ in range(100):
        r = client.get("/api/review").json()
        if r["status"] == "done":
            break
        time.sleep(0.02)
    assert r["status"] == "done" and len(r["result"]["moves"]) == 2


def test_import_note_and_imported_end(client):
    s = client.post("/api/import", json={"pgn": "1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6 4. Ng1 Ng8 5. e4 e5 1-0"}).json()
    assert "2 later move" in s["import_note"] and s["at_imported_end"]
    client.post("/api/undo", json={})
    assert not client.get("/api/state").json()["at_imported_end"]
