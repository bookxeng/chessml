"""Read one game from PGN text (pasted, or downloaded from chess.com) for the game review.

Handles headers, a custom start position ([SetUp "1"] [FEN "..."]), comments including
chess.com clock comments ({[%clk 0:09:57.6]}), variations (skipped), NAGs ($1), move
annotations (!, ?!) and the result token. Variants other than standard chess are rejected.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from chessml import Board, STARTING_FEN, move_to_san, parse_san

_HEADER = re.compile(r'^\s*\[(\w+)\s+"((?:[^"\\]|\\.)*)"\]\s*$', re.M)
_COMMENT = re.compile(r"\{[^}]*\}|;[^\n]*")
_MOVE_NUMBER = re.compile(r"^\d+\.+")
_SKIP = re.compile(r"^(\$\d+|1-0|0-1|1/2-1/2|\*|[!?]+|\.+|e\.p\.)$")
STANDARD_VARIANTS = {"", "standard", "chess", "from position"}


@dataclass
class PgnGame:
    headers: dict[str, str] = field(default_factory=dict)
    start_fen: str = STARTING_FEN
    sans: list[str] = field(default_factory=list)   # as normalised by our SAN writer
    dropped: int = 0     # moves after an automatic end (threefold / 50 moves) that were ignored

    @property
    def result(self) -> str:
        return self.headers.get("Result", "*")

    def title(self) -> str:
        h = self.headers
        white, black = h.get("White", "?"), h.get("Black", "?")
        we, be = h.get("WhiteElo"), h.get("BlackElo")
        w = f"{white} ({we})" if we else white
        b = f"{black} ({be})" if be else black
        return f"{w} vs {b} · {self.result}"


def _strip_variations(text: str) -> str:
    out, depth = [], 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def movetext_tokens(movetext: str) -> list[str]:
    """SAN tokens from PGN movetext: no comments, variations, move numbers, NAGs or result."""
    text = _strip_variations(_COMMENT.sub(" ", movetext))
    tokens = []
    for tok in text.split():
        tok = _MOVE_NUMBER.sub("", tok)   # "1.e4" and "12...Nf6" written without a space
        if tok and not _SKIP.match(tok):
            tokens.append(tok)
    return tokens


def parse_pgn(text: str) -> PgnGame:
    """Parse the first game in `text`. Raises ValueError with a readable message."""
    text = text.replace("\r\n", "\n").strip()
    if not text:
        raise ValueError("the PGN is empty")
    # Only the first game: its header block, then its movetext up to the next header block.
    lines = text.split("\n")
    i = 0
    while i < len(lines) and (not lines[i].strip() or lines[i].lstrip().startswith("[")):
        i += 1
    headers = {k: v.replace('\\"', '"') for k, v in _HEADER.findall("\n".join(lines[:i]))}
    rest = _COMMENT.sub(" ", "\n".join(lines[i:])).split("\n")   # a comment line may start with "["
    j = next((k for k, line in enumerate(rest) if line.lstrip().startswith("[")), len(rest))
    movetext = "\n".join(rest[:j])
    variant = headers.get("Variant", "").strip().lower()
    if variant not in STANDARD_VARIANTS:
        raise ValueError(f"only standard chess is supported, not {headers['Variant']!r}")
    start_fen = headers.get("FEN") or STARTING_FEN
    try:
        board = Board(start_fen)
    except Exception as e:
        raise ValueError(f"bad [FEN] header: {e}") from None
    fields = board.fen().split()
    fields[1], fields[3] = ("b" if fields[1] == "w" else "w"), "-"
    if Board(" ".join(fields)).in_check():   # the side NOT to move is in check: impossible
        raise ValueError("bad [FEN] header: the side not to move is in check")
    game = PgnGame(headers, start_fen)
    tokens = movetext_tokens(movetext)
    for i, tok in enumerate(tokens):
        try:
            move = parse_san(board, tok)
        except ValueError as e:
            n = i // 2 + 1
            raise ValueError(f"move {n} ({tok!r}): {e}") from None
        game.sans.append(move_to_san(board, move))
        board.push(move)
        if board.outcome() is not None:   # e.g. an unclaimed threefold: our rules end the game here
            game.dropped = len(tokens) - i - 1
            break
    if not game.sans:
        raise ValueError("the PGN has no moves")
    return game


# ------------------------------------------------------------------ chess.com

CHESSCOM_API = "https://api.chess.com/pub/player/{user}/games/archives"
USER_AGENT = "chessml-game-review (local app)"
_USERNAME = re.compile(r"^[A-Za-z0-9_-]{2,30}$")


def _connect(host: str, port: int, timeout: float):
    """TCP connect trying IPv4 addresses first, each with a short timeout. Python (unlike
    browsers and curl) does not race IPv4 and IPv6, so a broken IPv6 route stalls ~50 s."""
    import socket

    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    infos.sort(key=lambda info: info[0] != socket.AF_INET)
    error: OSError | None = None
    for family, kind, proto, _, addr in infos:
        sock = socket.socket(family, kind, proto)
        sock.settimeout(min(timeout, 5))
        try:
            sock.connect(addr)
            sock.settimeout(timeout)
            return sock
        except OSError as e:
            error = e
            sock.close()
    raise error or OSError(f"cannot resolve {host}")


def _get_json(url: str, timeout: float = 20) -> dict:
    import http.client
    import json
    import ssl
    from urllib.parse import urlsplit

    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname != "api.chess.com":
        raise ValueError(f"unexpected URL from chess.com: {url}")

    class Conn(http.client.HTTPSConnection):
        def connect(self):
            self.sock = ssl.create_default_context().wrap_socket(
                _connect(self.host, self.port, timeout), server_hostname=self.host)

    conn = Conn(parts.hostname, 443, timeout=timeout)
    try:
        conn.request("GET", parts.path, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        r = conn.getresponse()
        body = r.read()
    except OSError as e:
        raise ValueError(f"could not reach chess.com: {e}") from None
    finally:
        conn.close()
    if r.status in (404, 410):
        raise ValueError("chess.com has no such player (or no games)")
    if r.status == 429:
        raise ValueError("chess.com is rate-limiting requests; try again in a minute")
    if r.status != 200:
        raise ValueError(f"chess.com answered HTTP {r.status}")
    return json.loads(body)


def chesscom_recent_games(username: str, limit: int = 20, get_json=_get_json) -> list[dict]:
    """The player's most recent standard-chess games from chess.com's public API, newest first.

    Requests are made one at a time (chess.com never rate-limits serial access)."""
    username = username.strip()
    if not _USERNAME.match(username):
        raise ValueError("enter a chess.com username (letters, digits, _ or -)")
    archives = get_json(CHESSCOM_API.format(user=username.lower())).get("archives", [])
    games: list[dict] = []
    for url in reversed(archives):            # newest month first
        month = get_json(url).get("games", [])
        for g in reversed(month):
            if g.get("rules", "chess") != "chess" or not g.get("pgn"):
                continue
            white, black = g.get("white", {}), g.get("black", {})
            games.append({
                "white": white.get("username", "?"), "white_rating": white.get("rating"),
                "black": black.get("username", "?"), "black_rating": black.get("rating"),
                "white_result": white.get("result"), "black_result": black.get("result"),
                "end_time": g.get("end_time"), "time_control": g.get("time_control"),
                "time_class": g.get("time_class"), "url": g.get("url"), "pgn": g["pgn"],
            })
            if len(games) >= limit:
                return games
    return games
