// chessml sounds: every effect is synthesised with the Web Audio API (no audio files).
//
//   Sound.play(["capture", "check"])   layers effects that belong to one move
//   soundsFor(san, ending)             which effects a move makes
"use strict";

// SAN already says what happened on the board. `ending`: the game is over after this move
// (a draw, or an imported game that ended by resignation or on time).
function soundsFor(san, ending = false) {
  const out = [san.startsWith("O-O") ? "castle" : san.includes("x") ? "capture" : "move"];
  if (san.includes("=")) out.push("promote");
  if (san.includes("#")) out.push("mate");
  else if (ending) out.push("end");
  else if (san.includes("+")) out.push("check");
  return out;
}

const Sound = (() => {
  const VOLUME_KEY = "chessml.volume", MUTED_KEY = "chessml.muted";
  const DEFAULT_VOLUME = 0.7;
  const load = (key, fallback) => { try { return localStorage.getItem(key) ?? fallback; } catch { return fallback; } };
  const save = (key, value) => { try { localStorage.setItem(key, value); } catch { /* private mode */ } };

  const stored = Number(load(VOLUME_KEY, DEFAULT_VOLUME));
  let volume = stored >= 0 && stored <= 1 ? stored : DEFAULT_VOLUME;
  let muted = load(MUTED_KEY, "0") === "1";
  let ctx = null;
  let noise = null;       // one second of white noise, shared by every knock
  let current = null;     // gain node of the move that is sounding now
  let nextFree = 0;       // earliest time the next queued move may start

  // ---- building blocks: `ac` is any BaseAudioContext, `t` a time on its clock

  function envelope(ac, out, t, peak, attack, decay) {
    const g = ac.createGain();
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(peak, t + attack);
    g.gain.exponentialRampToValueAtTime(0.0001, t + attack + decay);
    g.connect(out);
    return g;
  }

  // A piece landing on wood: a short filtered click plus a low thump that drops in pitch.
  function knock(ac, out, t, { click = 1700, thump = 210, gain = 1 } = {}) {
    const src = ac.createBufferSource();
    src.buffer = noise;
    const band = ac.createBiquadFilter();
    band.type = "bandpass";
    band.frequency.value = click;
    band.Q.value = 1.1;
    src.connect(band).connect(envelope(ac, out, t, 0.9 * gain, 0.001, 0.045));
    src.start(t, Math.random() * 0.5, 0.08);
    const osc = ac.createOscillator();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(thump, t);
    osc.frequency.exponentialRampToValueAtTime(thump * 0.55, t + 0.09);
    osc.connect(envelope(ac, out, t, 0.6 * gain, 0.002, 0.11));
    osc.start(t);
    osc.stop(t + 0.15);
  }

  // A soft bell: the note plus a quieter octave.
  function bell(ac, out, t, freq, gain, decay) {
    for (const [mult, level] of [[1, 1], [2, 0.25]]) {
      const osc = ac.createOscillator();
      osc.frequency.value = freq * mult;
      osc.connect(envelope(ac, out, t, gain * level, 0.006, decay / mult));
      osc.start(t);
      osc.stop(t + decay + 0.05);
    }
  }

  const EFFECTS = {
    move: (ac, out, t) => knock(ac, out, t),
    capture: (ac, out, t) => {        // two pieces meeting: a sharp hit, then the heavier landing
      knock(ac, out, t, { click: 3000, thump: 330, gain: 0.8 });
      knock(ac, out, t + 0.05, { click: 1300, thump: 170, gain: 1 });
    },
    castle: (ac, out, t) => {         // king, then rook
      knock(ac, out, t);
      knock(ac, out, t + 0.13, { click: 1450, thump: 185, gain: 0.9 });
    },
    promote: (ac, out, t) => [523, 659, 784, 1047].forEach((f, i) => bell(ac, out, t + 0.08 + i * 0.07, f, 0.2, 0.3)),
    check: (ac, out, t) => [784, 1047].forEach((f, i) => bell(ac, out, t + 0.06 + i * 0.09, f, 0.3, 0.28)),
    mate: (ac, out, t) => {
      [392, 523, 659].forEach((f, i) => bell(ac, out, t + 0.08 + i * 0.12, f, 0.24, 0.4));
      [262, 523, 784].forEach((f) => bell(ac, out, t + 0.46, f, 0.2, 1.1));
    },
    end: (ac, out, t) => [523, 392].forEach((f, i) => bell(ac, out, t + 0.12 + i * 0.2, f, 0.26, 0.55)),
    start: (ac, out, t) => [392, 587].forEach((f, i) => bell(ac, out, t + i * 0.1, f, 0.2, 0.3)),
    illegal: (ac, out, t) => [0, 0.1].forEach((d) => {
      const osc = ac.createOscillator();
      osc.type = "triangle";
      osc.frequency.value = 130;
      osc.connect(envelope(ac, out, t + d, 0.5, 0.005, 0.08));
      osc.start(t + d);
      osc.stop(t + d + 0.12);
    }),
  };

  function makeNoise(ac) {
    const buf = ac.createBuffer(1, ac.sampleRate, ac.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1;
    return buf;
  }

  function schedule(ac, names, t, out) {
    noise ??= makeNoise(ac);
    for (const name of names) EFFECTS[name](ac, out, t);
  }

  // ---- playing

  // Browsers allow audio only after the user has touched the page, so the context is
  // created on the first click or key press.
  function unlock() {
    try {
      ctx ??= new AudioContext();
      if (ctx.state === "suspended") ctx.resume().catch(() => {});
    } catch { /* no audio device or API: stay silent */ }
  }

  // queue: wait for the previous move's knock (your move, then an instant reply).
  // Otherwise the previous sound is cut off, so holding an arrow key doesn't pile up.
  async function play(names, { queue = false } = {}) {
    if (muted || volume === 0) return;
    try {
      unlock();
      if (!ctx) return;
      if (ctx.state !== "running") await ctx.resume();
      const now = ctx.currentTime;
      if (!queue && current) current.gain.setTargetAtTime(0, now, 0.01);
      const t = queue ? Math.max(now, nextFree) : now;
      nextFree = t + 0.25;
      const out = ctx.createGain();
      out.gain.value = volume * volume;   // squared: loudness follows the slider more evenly
      out.connect(ctx.destination);
      current = out;
      schedule(ctx, names, t + 0.005, out);
    } catch (err) {
      console.warn("sound failed:", err);  // a sound must never break a move
    }
  }

  if (typeof window !== "undefined") {
    for (const type of ["pointerdown", "keydown"]) window.addEventListener(type, unlock, { capture: true, once: true });
  }

  return {
    play, schedule, DEFAULT_VOLUME, names: Object.keys(EFFECTS),
    get volume() { return volume; },
    set volume(v) { volume = Math.max(0, Math.min(1, v)); save(VOLUME_KEY, String(volume)); },
    get muted() { return muted; },
    set muted(m) { muted = !!m; save(MUTED_KEY, muted ? "1" : "0"); },
  };
})();

if (typeof module !== "undefined") module.exports = { soundsFor, Sound };  // for the tests (node)
