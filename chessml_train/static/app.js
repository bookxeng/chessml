// chessml web app: renders the server's game state and sends user actions to the API.
"use strict";

const GLYPH = { 1: "♟", 2: "♞", 3: "♝", 4: "♜", 5: "♛", 6: "♚" };
const FILES = "abcdefgh";
const $ = (id) => document.getElementById(id);

let S = null;            // latest state from the server
let flipped = false;     // board orientation (white at the bottom when false)
let selected = null;     // selected square name, e.g. "e2"
let busy = false;        // a request is running
let hintMove = null;     // {from, to} of the engine's suggested move
let viewPly = null;      // ply shown on the board while stepping through the game; null = live
let review = null;       // latest GET /api/review answer
let reviewTimer = null;

const LABEL_TEXT = { best: "Best", excellent: "Excellent", good: "Good", inaccuracy: "Inaccuracy",
                     mistake: "Mistake", blunder: "Blunder", forced: "Forced" };
const LABEL_MARK = { best: "★", excellent: "!", good: "✓", inaccuracy: "?!", mistake: "?", blunder: "??", forced: "□" };
const LIST_MARKED = new Set(["inaccuracy", "mistake", "blunder"]);  // marked in the move list

const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const sqName = (i) => FILES[i % 8] + (Math.floor(i / 8) + 1);
const sqIndex = (name) => FILES.indexOf(name[0]) + 8 * (Number(name[1]) - 1);

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || res.statusText);
  return data;
}

function setStatus(text, kind = "") {
  const el = $("status");
  el.textContent = text;
  el.className = "status " + kind;
}

const lastPly = () => S.history.length - 1;
const viewing = () => viewPly !== null && viewPly < lastPly();
const shownPly = () => (viewing() ? viewPly : lastPly());
const reviewMoves = () => (review && review.result ? review.result.moves : null);

function moveNumber(ply) {  // "12." or "12…" for the move that reaches `ply`
  const blackFirst = S.start_fen.split(" ")[1] === "b";
  const start = Number(S.start_fen.split(" ")[5]) || 1;
  const k = ply - 1 + (blackFirst ? 1 : 0);
  return `${start + Math.floor(k / 2)}${k % 2 === 0 ? "." : "…"}`;
}

function statusText() {
  if (viewing()) {
    const ply = viewPly;
    return ply === 0 ? "Viewing the start position (press ⏭ or End to return)"
      : `Viewing after ${moveNumber(ply)} ${S.sans[ply - 1]} (press ⏭ or End to return)`;
  }
  if (S.outcome) {
    const r = S.outcome.reason.replaceAll("_", " ");
    return `Game over: ${S.outcome.result} (${r})`;
  }
  const side = S.turn === "white" ? "White" : "Black";
  const check = S.in_check ? " — check!" : "";
  const h = S.headers || {};
  if (h.Result && h.Result !== "*" && S.at_imported_end) {  // e.g. a chess.com game lost on time
    return `Game ended ${h.Result}${h.Termination ? " (" + h.Termination + ")" : ""} — ${side} to move here`;
  }
  if (S.mode === "analysis") return `Analysis board: ${side} to move${check}`;
  return (S.turn === S.human ? `Your move (${side})` : `Model to move (${side})`) + check;
}

// ------------------------------------------------------------------ board

function canMoveFrom(name) {
  if (busy || !S || S.outcome || S.model_to_move || viewing()) return false;
  const p = S.pieces[sqIndex(name)];
  if (!p || (p > 0 ? "white" : "black") !== S.turn) return false;
  return S.legal.some((m) => m.from === name);
}

function renderBoard() {
  const board = $("board");
  board.innerHTML = "";
  const V = viewing() ? S.history[viewPly] : S;   // the position on the board
  board.classList.toggle("viewing", viewing());
  const targets = selected && !viewing() ? new Set(S.legal.filter((m) => m.from === selected).map((m) => m.to)) : new Set();
  const kingInCheck = V.in_check
    ? sqName(V.pieces.findIndex((p) => p === (V.turn === "white" ? 6 : -6))) : null;
  const ply = shownPly();
  const rm = reviewMoves();
  const label = rm && ply > 0 ? rm[ply - 1] : null;  // review label of the move that led here
  for (let row = 0; row < 8; row++) {
    for (let col = 0; col < 8; col++) {
      const rank = flipped ? row : 7 - row;
      const file = flipped ? 7 - col : col;
      const i = rank * 8 + file;
      const name = sqName(i);
      const p = V.pieces[i];
      const sq = document.createElement("div");
      sq.className = "sq " + ((rank + file) % 2 ? "light" : "dark");
      sq.dataset.sq = name;
      if (V.last_move && (V.last_move.from === name || V.last_move.to === name)) sq.classList.add("last");
      if (label && V.last_move && V.last_move.to === name) {
        sq.insertAdjacentHTML("beforeend", `<span class="lbl sq-lbl ${label.label}" title="${LABEL_TEXT[label.label]}">${LABEL_MARK[label.label]}</span>`);
      }
      if (selected === name) sq.classList.add("sel");
      if (hintMove && !viewing() && (hintMove.from === name || hintMove.to === name)) sq.classList.add("hint");
      if (targets.has(name)) sq.classList.add("target", ...(p ? ["occupied"] : []));
      if (kingInCheck === name) sq.classList.add("check");
      if (col === 0) sq.insertAdjacentHTML("beforeend", `<span class="coord rank">${rank + 1}</span>`);
      if (row === 7) sq.insertAdjacentHTML("beforeend", `<span class="coord file">${FILES[file]}</span>`);
      if (p) {
        const piece = document.createElement("span");
        piece.className = "piece " + (p > 0 ? "w" : "b");
        piece.textContent = GLYPH[Math.abs(p)];
        if (canMoveFrom(name)) {
          piece.addEventListener("pointerdown", (e) => startDrag(e, name, piece));
        } else {
          piece.classList.add("fixed");
        }
        sq.appendChild(piece);
      }
      sq.addEventListener("click", () => onSquare(name));
      board.appendChild(sq);
    }
  }
}

// Dragging uses pointer events (mouse, touch, pen). The board is NOT re-rendered while a
// piece is being dragged: removing the dragged element would cancel the drag.
let drag = null;          // {from, piece, ghost, startX, startY, moved}
let suppressClick = false;

function showTargets(from) {
  const targets = new Set(S.legal.filter((m) => m.from === from).map((m) => m.to));
  for (const sq of $("board").children) {
    const name = sq.dataset.sq;
    sq.classList.toggle("sel", name === from);
    sq.classList.toggle("target", targets.has(name));
    sq.classList.toggle("occupied", targets.has(name) && !!sq.querySelector(".piece"));
  }
}

function startDrag(e, from, piece) {
  if (busy || e.button > 0) return;
  e.preventDefault();  // no text selection or native image drag
  drag = { from, piece, ghost: null, startX: e.clientX, startY: e.clientY, moved: false };
  window.addEventListener("pointermove", onDragMove);
  window.addEventListener("pointerup", onDragEnd, { once: true });
  window.addEventListener("pointercancel", cancelDrag, { once: true });
}

function onDragMove(e) {
  if (!drag) return;
  if (!drag.moved) {
    if (Math.hypot(e.clientX - drag.startX, e.clientY - drag.startY) < 4) return;  // still a click
    drag.moved = true;
    const rect = drag.piece.getBoundingClientRect();
    const ghost = drag.piece.cloneNode(true);
    ghost.classList.add("ghost");
    ghost.style.width = `${rect.width}px`;
    ghost.style.fontSize = getComputedStyle(drag.piece).fontSize;
    document.body.appendChild(ghost);
    drag.ghost = ghost;
    drag.piece.classList.add("dragging");
    selected = drag.from;
    showTargets(drag.from);
  }
  drag.ghost.style.left = `${e.clientX}px`;
  drag.ghost.style.top = `${e.clientY}px`;
}

function onDragEnd(e) {
  window.removeEventListener("pointermove", onDragMove);
  const d = drag;
  drag = null;
  if (!d || !d.moved) return;  // a plain click: the square's click handler selects the piece
  d.ghost.remove();
  suppressClick = true;        // the browser still fires a click after this pointerup
  setTimeout(() => { suppressClick = false; }, 0);
  const target = document.elementFromPoint(e.clientX, e.clientY)?.closest(".sq");
  if (target && target.dataset.sq !== d.from) {
    tryMove(d.from, target.dataset.sq);
  } else {
    selected = null;
    renderBoard();
  }
}

function cancelDrag() {
  window.removeEventListener("pointermove", onDragMove);
  if (drag?.ghost) drag.ghost.remove();
  drag = null;
  selected = null;
  renderBoard();
}

function onSquare(name) {
  if (busy || suppressClick) return;
  if (selected && S.legal.some((m) => m.from === selected && m.to === name)) {
    tryMove(selected, name);
  } else if (canMoveFrom(name) && selected !== name) {
    selected = name;
    renderBoard();
  } else {
    selected = null;
    renderBoard();
  }
}

function tryMove(from, to) {
  const options = S.legal.filter((m) => m.from === from && m.to === to);
  selected = null;
  if (options.length === 0) {
    Sound.play(["illegal"]);
    return renderBoard();
  }
  if (options.length === 1) return doMove(options[0].uci);
  // Promotion: let the user pick the piece.
  const promo = $("promo");
  const white = S.turn === "white";
  promo.innerHTML = "";
  for (const [letter, kind] of [["q", 5], ["r", 4], ["b", 3], ["n", 2]]) {
    const b = document.createElement("button");
    b.innerHTML = `<span class="piece ${white ? "w" : "b"}">${GLYPH[kind]}</span>`;
    b.onclick = () => { promo.hidden = true; doMove(from + to + letter); };
    promo.appendChild(b);
  }
  promo.hidden = false;
}

// ------------------------------------------------------------------ panel

function renderEval() {
  const e = S.eval;
  $("ev-w").style.width = `${e.white * 100}%`;
  $("ev-d").style.width = `${e.draw * 100}%`;
  $("ev-b").style.width = `${e.black * 100}%`;
  $("ev-wt").textContent = `White ${(e.white * 100).toFixed(0)}%`;
  $("ev-dt").textContent = `Draw ${(e.draw * 100).toFixed(0)}%`;
  $("ev-bt").textContent = `Black ${(e.black * 100).toFixed(0)}%`;
}

function renderMoves() {
  const rm = reviewMoves();
  const cur = shownPly();
  const parts = [];
  S.sans.forEach((san, i) => {
    const ply = i + 1;
    const num = moveNumber(ply);
    if (num.endsWith(".") || i === 0) parts.push(`<span class="num">${num}</span>`);
    const lab = rm && rm[i] && LIST_MARKED.has(rm[i].label)
      ? `<span class="lbl ${rm[i].label}" title="${LABEL_TEXT[rm[i].label]}">${LABEL_MARK[rm[i].label]}</span>` : "";
    parts.push(`<span class="mv${ply === cur ? " cur" : ""}" data-ply="${ply}">${san}${lab}</span>`);
  });
  $("moves").innerHTML = parts.join(" ") || '<span class="muted">No moves yet.</span>';
}

$("moves").addEventListener("click", (e) => {
  const el = e.target.closest(".mv");
  if (el) goTo(Number(el.dataset.ply));
});

// ------------------------------------------------------------------ sounds (sounds.js)

function playPly(ply, options) {  // the sound of the move that reached `ply`
  if (ply < 1) return;
  const h = S.headers || {};
  const ended = !!S.outcome || (S.at_imported_end && !!h.Result && h.Result !== "*");
  Sound.play(soundsFor(S.sans[ply - 1], ended && ply === lastPly()), options);
}

function renderSound() {
  const off = Sound.muted || Sound.volume === 0;
  $("mute").textContent = off ? "🔇" : "🔊";
  $("mute").title = off ? "Turn sound on" : "Turn sound off";
  $("mute").setAttribute("aria-pressed", String(off));
  $("volume").value = Sound.muted ? 0 : Math.round(Sound.volume * 100);
}

$("mute").onclick = () => {
  if (Sound.muted || Sound.volume === 0) {
    Sound.muted = false;
    if (Sound.volume === 0) Sound.volume = Sound.DEFAULT_VOLUME;
    Sound.play(["move"]);
  } else {
    Sound.muted = true;
  }
  renderSound();
};
$("volume").oninput = () => {
  Sound.volume = $("volume").value / 100;
  Sound.muted = false;
  renderSound();
};
$("volume").onchange = () => Sound.play(["move"]);  // let the user hear the new level
renderSound();

// ------------------------------------------------------------------ stepping through the game

function goTo(ply) {
  if (!S || busy) return;
  ply = Math.max(0, Math.min(lastPly(), ply));
  if (ply > shownPly()) playPly(ply);
  else if (ply < shownPly()) Sound.play(["move"]);   // taking moves back
  viewPly = ply === lastPly() ? null : ply;
  selected = null;
  renderView();
}

function renderView() {  // what changes when the shown ply changes
  renderBoard();
  renderMoves();
  renderNav();
  renderReviewMove();
  renderGraph();
  setStatus(statusText());
  $("hint").disabled = S.simulations === 0 || !!S.outcome || viewing();
  $("explain").disabled = !S.llm || S.simulations === 0 || viewing();
}

function renderNav() {
  const ply = shownPly(), n = lastPly();
  $("nav-pos").textContent = n === 0 ? "no moves" : ply === 0 ? `start / ${n}` : `ply ${ply} / ${n}`;
  $("nav-first").disabled = $("nav-prev").disabled = ply === 0;
  $("nav-next").disabled = $("nav-last").disabled = ply === n;
}

$("nav-first").onclick = () => goTo(0);
$("nav-prev").onclick = () => goTo(shownPly() - 1);
$("nav-next").onclick = () => goTo(shownPly() + 1);
$("nav-last").onclick = () => goTo(lastPly());
document.addEventListener("keydown", (e) => {
  if (!S || e.target.closest("input, textarea, select") || e.altKey || e.ctrlKey || e.metaKey) return;
  const go = { ArrowLeft: shownPly() - 1, ArrowRight: shownPly() + 1, Home: 0, End: lastPly() }[e.key];
  if (go === undefined) return;
  e.preventDefault();
  goTo(go);
});

// ------------------------------------------------------------------ game review

function renderReview() {
  const r = review;
  const running = r && r.status === "running";
  $("review-btn").disabled = busy || running || !r || !r.available || S.sans.length === 0;
  $("review-progress").hidden = !running;
  if (running) $("review-progress").firstElementChild.style.width = `${(100 * r.done) / Math.max(1, r.total)}%`;
  let msg = "";
  if (!r) msg = "";
  else if (!r.available) msg = "Stockfish not found: start the app with --stockfish PATH.";
  else if (running) msg = `Stockfish is analysing position ${r.done} of ${r.total} (depth ${r.depth})…`;
  else if (r.status === "error") msg = `Review failed: ${r.error}`;
  else if (r.status === "idle") msg = S.sans.length ? "Analyse every move with Stockfish: labels, accuracy and an eval graph." : "Play or import a game first.";
  else if (r.result) msg = `${r.result.engine ?? "Stockfish"}, depth ${r.result.depth}. Accuracy uses the Lichess formula.`;
  if (S.import_note) msg = `${S.import_note} ${msg}`;
  $("review-msg").textContent = msg;
  $("review-body").hidden = !(r && r.result);
  if (r && r.result) {
    const acc = r.result.accuracy, h = S.headers || {};
    $("acc-white").textContent = acc.white == null ? "–" : acc.white.toFixed(1);
    $("acc-black").textContent = acc.black == null ? "–" : acc.black.toFixed(1);
    $("acc-white-name").textContent = `White${h.White ? " · " + h.White : ""}`;
    $("acc-black-name").textContent = `Black${h.Black ? " · " + h.Black : ""}`;
    const counts = r.result.counts;
    $("review-counts").innerHTML = `<tr><th></th><th>White</th><th>Black</th></tr>` +
      Object.keys(LABEL_TEXT).map((k) => `<tr><td><span class="lbl ${k}">${LABEL_MARK[k]}</span> ${LABEL_TEXT[k]}</td>
        <td>${counts.white[k]}</td><td>${counts.black[k]}</td></tr>`).join("");
  }
  renderGraph();
  renderReviewMove();
}

function renderGraph() {
  const svg = $("graph");
  if (!review || !review.result) { svg.innerHTML = ""; return; }
  const ev = review.result.evals, n = ev.length - 1;
  const x = (i) => (n === 0 ? 0 : (400 * i) / n);
  const y = (e) => 100 - e.win;   // white's win% from the bottom
  const pts = ev.map((e, i) => `${x(i).toFixed(1)},${y(e).toFixed(1)}`).join(" ");
  const dots = review.result.moves.filter((m) => LIST_MARKED.has(m.label)).map((m) =>
    `<circle class="dot" cx="${x(m.ply)}" cy="${y(ev[m.ply])}" r="3.5" fill="var(--${m.label})" stroke="#fff" stroke-width="1"><title>${moveNumber(m.ply)} ${m.san}: ${LABEL_TEXT[m.label]}</title></circle>`).join("");
  const cx = x(shownPly());
  svg.innerHTML = `<polygon class="area" points="0,100 ${pts} 400,100"></polygon>
    <line class="mid" x1="0" y1="50" x2="400" y2="50"></line>
    <line class="cursor" x1="${cx}" y1="0" x2="${cx}" y2="100"></line>${dots}`;
}

$("graph").addEventListener("click", (e) => {
  if (!review || !review.result) return;
  const rect = $("graph").getBoundingClientRect();
  const n = review.result.evals.length - 1;
  goTo(Math.round(((e.clientX - rect.left) / rect.width) * n));
});

function renderReviewMove() {
  const el = $("review-move");
  if (!review || !review.result) { el.innerHTML = ""; return; }
  const ply = shownPly();
  const ev = review.result.evals[ply];
  if (ply === 0) { el.innerHTML = `Start position · eval <b>${ev.label}</b>`; return; }
  const m = review.result.moves[ply - 1];
  const bad = ["good", "inaccuracy", "mistake", "blunder"].includes(m.label);
  const best = m.best_san && bad ? ` Best was <b>${m.best_san}</b>.` : "";
  const loss = m.loss >= 0.5 ? ` <span class="muted">(−${m.loss.toFixed(1)}% win chance)</span>` : "";
  el.innerHTML = `${moveNumber(ply)} <b>${m.san}</b> <span class="lbl ${m.label}">${LABEL_MARK[m.label]}</span> ${LABEL_TEXT[m.label]}${loss}.${best}
    <div class="muted small">Eval ${m.eval_before.label} → <b>${m.eval_after.label}</b> · move accuracy ${m.accuracy.toFixed(0)}%</div>`;
}

async function loadReview() {
  try { review = await api("/api/review"); } catch { review = null; }
  renderReview();
  renderBoard();
  renderMoves();
  clearTimeout(reviewTimer);
  if (review && review.status === "running") reviewTimer = setTimeout(loadReview, 700);
}

$("review-btn").onclick = async () => {
  try {
    review = await api("/api/review", { depth: Number($("review-depth").value) });
    viewPly = viewPly ?? 0;   // start the walk-through at the first move
  } catch (err) {
    setStatus(err.message, "error");
    return;
  }
  loadReview();
};

// ------------------------------------------------------------------ importing games

function loadGame(pgn, flip) {
  hintMove = null;
  $("explain-card").hidden = true;
  run("Loading the game…", async () => {
    S = await api("/api/import", { pgn });
    Sound.play(["start"]);
    $("mode").value = "analysis";
    flipped = !!flip;
    viewPly = 0;
    window.scrollTo({ top: 0, behavior: "smooth" });
  });
}

$("load-pgn").onclick = () => loadGame($("pgn").value);
$("cc-user").addEventListener("keydown", (e) => { if (e.key === "Enter") $("cc-find").click(); });
$("cc-find").onclick = () => {
  const user = $("cc-user").value.trim();
  const box = $("cc-games");
  run("Fetching games from chess.com…", async () => {
    const { games } = await api("/api/chesscom", { username: user });
    box.innerHTML = "";
    if (!games.length) box.innerHTML = '<span class="muted small">No standard games found.</span>';
    for (const g of games) {
      const b = document.createElement("button");
      const date = g.end_time ? new Date(g.end_time * 1000).toLocaleDateString() : "";
      const userIsBlack = g.black.toLowerCase() === user.toLowerCase();
      const mine = userIsBlack ? g.black_result : g.white_result;
      const res = mine === "win" ? "won" : ["agreed", "repetition", "stalemate", "insufficient", "50move", "timevsinsufficient"].includes(mine) ? "draw" : "lost";
      b.innerHTML = `${esc(g.white)} (${esc(g.white_rating ?? "?")}) vs ${esc(g.black)} (${esc(g.black_rating ?? "?")})
        <span class="res">${res} · ${esc(g.time_class ?? g.time_control ?? "")} · ${esc(date)}</span>`;
      b.onclick = () => loadGame(g.pgn, userIsBlack);
      box.appendChild(b);
    }
  });
};

function renderSearch(search, title) {
  $("search-title").textContent = title;
  if (!search) {
    $("search").innerHTML = '<span class="muted">Raw policy: no search was run.</span>';
    return;
  }
  const rows = search.candidates.map((c) => `
    <tr class="${c.engine_choice ? "best" : ""}">
      <td class="mv">${c.move}</td>
      <td>${c.expected_score ?? "–"}</td>
      <td><span class="effort" style="width:${parseInt(c.search_effort) * 0.6}px"></span>${c.search_effort}</td>
      <td>${c.policy_prior}</td>
    </tr>
    <tr class="${c.engine_choice ? "best" : ""}"><td></td><td colspan="3">
      <span class="line">${c.main_line.join(" ")}</span>
      ${c.notes.map((n) => `<span class="note">${n}</span>`).join("")}
    </td></tr>`).join("");
  $("search").innerHTML = `
    <table><thead><tr><th>Move</th><th>Score</th><th>Search effort</th><th>Policy</th></tr></thead>
    <tbody>${rows}</tbody></table>
    <div class="muted small" style="margin-top:6px">${search.simulations} simulations · score = expected result for the side to move</div>`;
}

function renderExplanation(x) {
  $("explain-card").hidden = false;
  $("explain-move").textContent = x.move;
  // LLMs often use **bold** despite being asked for plain text: escape HTML, then render bold.
  const safe = x.text.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);
  $("explain-text").innerHTML = safe.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  const badge = $("explain-badge");
  badge.textContent = x.source === "llm" ? "LLM" : "template";
  badge.className = "badge " + x.source;
  $("explain-note").textContent = x.rejected.length
    ? `Guardrail: ${x.rejected.join("; ")}` + (x.source === "llm" ? " — fixed on retry." : " — fell back to the template.")
    : "";
  $("explain-facts").textContent = JSON.stringify(x.facts, null, 2);
}

function render() {
  if (viewPly !== null && viewPly >= lastPly()) viewPly = null;
  renderBoard();
  renderEval();
  renderMoves();
  renderNav();
  renderReview();
  setStatus(statusText());
  $("sims").value = String(S.simulations);
  $("audience").value = S.audience;
  $("fen-box").hidden = S.mode !== "analysis";
  $("llm-name").textContent = S.llm ? `LLM: ${S.llm}` : "LLM: off (start the server with --llm ollama)";
  $("explain").disabled = !S.llm || S.simulations === 0 || viewing();
  const h = S.headers || {};
  $("game-title").hidden = !h.White;
  $("game-title").textContent = h.White ? `${h.White}${h.WhiteElo ? " (" + h.WhiteElo + ")" : ""} vs ${h.Black}${h.BlackElo ? " (" + h.BlackElo + ")" : ""} · ${h.Result ?? ""}${h.Date ? " · " + h.Date : ""}` : "";
  $("hint").disabled = S.simulations === 0 || !!S.outcome || viewing();
  $("explain").textContent = S.mode === "analysis" ? "Explain best move" : "Explain model's move";
}

// ------------------------------------------------------------------ actions

async function run(label, fn) {
  if (busy) return;
  busy = true;
  setStatus(label, "thinking");
  renderBoard();
  try {
    await fn();
  } catch (err) {
    busy = false;
    render();
    setStatus(err.message, "error");
    return;
  }
  busy = false;
  render();
  loadReview();
}

async function engineMoveIfNeeded() {
  if (!S.model_to_move) return;
  setStatus("Model is thinking…", "thinking");
  const r = await api("/api/engine-move", {});
  S = r.state;
  playPly(lastPly(), { queue: true });
  renderSearch(r.search, `Why the model played ${r.san}: its search`);
}

function doMove(uci) {
  hintMove = null;
  viewPly = null;
  run("Moving…", async () => {
    S = (await api("/api/move", { move: uci })).state;
    playPly(lastPly());
    render();
    busy = true;
    await engineMoveIfNeeded();
  });
}

function newGame(fen) {
  const mode = $("mode").value;
  hintMove = null;
  viewPly = null;
  flipped = mode === "play-black";
  $("explain-card").hidden = true;
  run("Starting…", async () => {
    S = await api("/api/new", {
      mode: mode === "analysis" ? "analysis" : "play",
      color: mode === "play-black" ? "black" : "white",
      fen: fen || null,
    });
    Sound.play(["start"]);
    render();
    busy = true;
    await engineMoveIfNeeded();
  });
}

$("new").onclick = () => newGame();
$("load-fen").onclick = () => newGame($("fen").value.trim());
$("mode").onchange = () => { $("fen-box").hidden = $("mode").value !== "analysis"; };
$("flip").onclick = () => { flipped = !flipped; renderBoard(); };
$("undo").onclick = () => run("Undoing…", async () => {
  hintMove = null;
  viewPly = null;
  S = await api("/api/undo", {});
  Sound.play(["move"]);
});
$("hint").onclick = () => run("Searching…", async () => {
  const r = await api("/api/analyse", {});
  S = r.state;
  const best = r.search.best;
  hintMove = { from: best.slice(0, 2), to: best.slice(2, 4) };
  renderSearch(r.search, "Engine's top moves here");
});
$("explain").onclick = () => run(`Asking the LLM…`, async () => {
  const target = S.mode === "analysis" ? "position" : "last";
  const r = await api("/api/explain", { target });
  S = r.state;
  renderSearch(r.search, `Search behind ${r.explanation.move}`);
  renderExplanation(r.explanation);
});
$("sims").onchange = () => run("Saving…", async () => {
  S = await api("/api/settings", { simulations: Number($("sims").value) });
});
$("audience").onchange = () => run("Saving…", async () => {
  S = await api("/api/settings", { audience: $("audience").value });
});

(async () => {
  try {
    S = await api("/api/state");
    $("mode").value = S.mode === "analysis" ? "analysis" : (S.human === "black" ? "play-black" : "play-white");
    flipped = S.human === "black";
    render();
    loadReview();
  } catch (err) {
    setStatus("Could not reach the chessml server: " + err.message, "error");
  }
})();
