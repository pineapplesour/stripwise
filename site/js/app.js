import { FS, preprocess, highpass, resample, detectBeats, rhythmStats, parseEcgText } from "./signal.js";
import { loadModel, run } from "./model.js";

const $ = (id) => document.getElementById(id);
const SHORT = ["Normal", "AF", "Other", "Too noisy"];
const LONG = ["Normal sinus rhythm", "Atrial fibrillation", "Other rhythm", "Too noisy to read"];
const PER_SESSION = 20;
const MIX = [7, 5, 5, 3]; // strips per class in one session (N, AF, Other, Noisy)
const UNSURE = 0.6;       // below this top probability the model says it is unsure

const LEARN = [
  ["The RR dots under the strip sit on a flat line: the beats are evenly spaced.", "Each QRS has a small upright P wave in front of it.", "At rest the rate is usually 60 to 100 per minute."],
  ["Irregularly irregular: the RR dots scatter with no repeating pattern.", "No clear P waves. The baseline between beats may wobble (fibrillatory waves).", "The rate is often fast, but it can be normal."],
  ["In this dataset, \"Other\" collects many rhythms that are neither normal nor AF: early (ectopic) beats, sinus tachycardia or bradycardia, heart block, flutter and more.", "A common pattern: a regular rhythm interrupted by early beats, so the RR dots drop and then jump back up.", "Because the class is so mixed, it is the hardest one for people and for the model."],
  ["Movement, poor contact or electrical noise hides the waves.", "If you can't find the QRS complexes reliably, don't guess the rhythm.", "In practice the right move is to record again."],
];

let model, deck, session, cur, choice = null, mark = null;

// ---------- drawing ----------
const PXS = 100;      // px per second (25 mm/s at 4 px/mm)
const PXMV = 40;      // px per mV (10 mm/mV)
const STRIP_H = 200, RR_H = 76;

function drawStrip(canvas, mv, opts = {}) {
  const n = mv.length, dur = n / FS;
  const W = Math.ceil(dur * PXS), H = STRIP_H + RR_H + 18;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = W * dpr; canvas.height = H * dpr;
  canvas.style.width = W + "px"; canvas.style.height = H + "px";
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.fillStyle = "#fff"; g.fillRect(0, 0, W, H);
  // ECG paper: 1 mm = 4 px, bold every 5 mm
  for (let x = 0; x <= W; x += 4) { g.fillStyle = x % 20 === 0 ? "#f4b9bc" : "#fbe3e4"; g.fillRect(x, 0, 1, STRIP_H); }
  for (let y = 0; y <= STRIP_H; y += 4) { g.fillStyle = y % 20 === 0 ? "#f4b9bc" : "#fbe3e4"; g.fillRect(0, y, W, 1); }
  // second ticks
  g.fillStyle = "#5d6673"; g.font = "12px system-ui, sans-serif";
  for (let s = 0; s <= dur; s += 1) g.fillText(s % 5 === 0 ? s + " s" : String(s), s * PXS + 3, STRIP_H + RR_H + 14);

  const y0 = STRIP_H * 0.58;
  const ys = (v) => Math.max(2, Math.min(STRIP_H - 2, y0 - v * PXMV));
  const ev = opts.local; // per-step probability for the highlighted class, or undefined
  // evidence band behind the trace
  if (ev) {
    const step = 128 / FS * PXS;
    for (let t = 0; t < ev.length; t++) {
      const a = Math.max(0, (ev[t] - 0.25) / 0.75);
      if (a <= 0) continue;
      g.fillStyle = `rgba(49,130,246,${(0.14 * a).toFixed(3)})`;
      g.fillRect(t * step, 0, step + 0.5, STRIP_H);
      // strength is also coded as bar height (not colour alone); solid #1b64da keeps >= 3:1 on the paper
      const bh = 2 + 10 * a;
      g.fillStyle = "#1b64da"; g.fillRect(t * step, STRIP_H - bh, step + 0.5, bh);
    }
  }
  // trace
  g.lineWidth = 1.6; g.lineJoin = "round"; g.strokeStyle = "#191f28";
  g.beginPath();
  for (let i = 0; i < n; i++) { const x = i / FS * PXS, y = ys(mv[i]); i ? g.lineTo(x, y) : g.moveTo(x, y); }
  g.stroke();

  // RR tachogram, aligned with the beats above
  const top = STRIP_H + 8, h = RR_H - 16;
  g.fillStyle = "#f2f4f6"; g.fillRect(0, top - 4, W, h + 8);
  for (const v of [0.5, 1.0, 1.5]) {
    const yy = top + h - ((v - 0.3) / 1.3) * h;
    g.fillStyle = "#e5e8eb"; g.fillRect(0, Math.round(yy), W, 1);
  }
  const rr = opts.rr || [], beats = opts.beats || [];
  const ry = (v) => top + h - Math.max(0, Math.min(1, (v - 0.3) / 1.3)) * h;
  g.fillStyle = "#4e5968";
  for (let i = 1; i < beats.length; i++) {
    g.beginPath(); g.arc(beats[i] / FS * PXS, ry(rr[i - 1]), 3, 0, 7); g.fill();
  }
  // student's mark and model's strongest evidence
  if (opts.mark != null) {
    g.fillStyle = "#191f28"; g.fillRect(opts.mark * PXS - 1, 0, 2, STRIP_H);
    g.beginPath(); g.moveTo(opts.mark * PXS - 6, 0); g.lineTo(opts.mark * PXS + 6, 0); g.lineTo(opts.mark * PXS, 9); g.fill();
  }
  if (opts.peak != null) {
    g.fillStyle = "#191f28"; g.strokeStyle = "#fff"; g.lineWidth = 2;
    g.beginPath(); g.moveTo(opts.peak * PXS - 8, STRIP_H); g.lineTo(opts.peak * PXS + 8, STRIP_H); g.lineTo(opts.peak * PXS, STRIP_H - 16); g.closePath(); g.stroke(); g.fill();
  }
  canvas._view = { mv, opts };
  drawMini(canvas);
}

// Whole-strip overview above the paper: the trace, the model's evidence once revealed, and the visible window.
// Tap or drag on it to move the strip.
function drawMini(canvas) {
  const mini = document.getElementById(canvas.id + "Mini"), v = canvas._view;
  if (!mini || !v || !mini.clientWidth) return;
  const sc = canvas.parentElement, W = mini.clientWidth, H = mini.clientHeight, dpr = window.devicePixelRatio || 1;
  if (mini.width !== W * dpr) { mini.width = W * dpr; mini.height = H * dpr; }
  const g = mini.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  const n = v.mv.length, per = n / W;
  if (v.opts.local) {
    const L = v.opts.local;
    for (let x = 0; x < W; x++) {
      const a = Math.max(0, (L[Math.min(L.length - 1, Math.floor((x * per) / 128))] - 0.25) / 0.75);
      if (a > 0) { const bh = 1 + 5 * a; g.fillStyle = "#1b64da"; g.fillRect(x, H - bh, 1, bh); }
    }
  }
  g.strokeStyle = "#4e5968"; g.lineWidth = 1; g.beginPath();
  for (let x = 0; x < W; x++) {
    let lo = Infinity, hi = -Infinity;
    for (let i = Math.floor(x * per); i < Math.min(n, Math.floor((x + 1) * per)); i++) { if (v.mv[i] < lo) lo = v.mv[i]; if (v.mv[i] > hi) hi = v.mv[i]; }
    const y = (u) => Math.max(1, Math.min(H - 8, (H - 6) * 0.6 - u * 12));
    g.moveTo(x + 0.5, y(hi)); g.lineTo(x + 0.5, y(lo) + 0.5);
  }
  g.stroke();
  const vw = (sc.clientWidth / canvas.clientWidth) * W, vx = (sc.scrollLeft / canvas.clientWidth) * W;
  g.fillStyle = "rgba(49,130,246,.10)"; g.fillRect(vx, 0, vw, H);
  g.strokeStyle = "#3182f6"; g.lineWidth = 2; g.strokeRect(vx + 1, 1, Math.max(4, vw - 2), H - 2);
  if (!mini._wired) {
    mini._wired = true;
    const go = (e) => { const r = mini.getBoundingClientRect(); const f = (e.clientX - r.left) / r.width; sc.scrollLeft = f * canvas.clientWidth - sc.clientWidth / 2; };
    let down = false;
    mini.addEventListener("pointerdown", (e) => { down = true; mini.setPointerCapture(e.pointerId); go(e); });
    mini.addEventListener("pointermove", (e) => { if (down) go(e); });
    mini.addEventListener("pointerup", () => { down = false; });
    sc.addEventListener("scroll", () => drawMini(canvas), { passive: true });
    window.addEventListener("resize", () => drawMini(canvas));
  }
}

function describe(a, revealed) {
  let t = `${Math.round(a.hp.length / FS)} second ECG strip. ${a.st.beats} beats detected`;
  if (a.st.hr) t += `, heart rate ${Math.round(a.st.hr)} per minute, beat-to-beat change ${Math.round(100 * a.st.irregularity)} percent`;
  if (revealed && earlyBeats(a).length) t += `, early beats at ${earlyBeats(a).map((x) => x.toFixed(1)).join(", ")} seconds`;
  if (revealed) t += `. Model: ${LONG[a.top]}, ${Math.round(100 * a.probs[a.top])} percent` + (a.top === 2 ? `; strongest evidence at ${a.peakSec.toFixed(1)} seconds` : "; evidence spread across the strip");
  return t + ".";
}

function analyse(mv) {
  const t0 = performance.now();
  const x = preprocess(mv);
  const out = run(model, x);
  window.__analyseMs = performance.now() - t0; // read by e2e/smoke.py to report in-browser speed
  const top = out.probs.indexOf(Math.max(...out.probs));
  const T = model.meta.temperature;
  // local class probability at each step: softmax over classes of that step's evidence
  const local = new Float32Array(out.evidence[0].length);
  let peak = 0;
  for (let t = 0; t < local.length; t++) {
    const z = out.evidence.map((e) => e[t] / T), m = Math.max(...z);
    const ex = z.map((v) => Math.exp(v - m)), s = ex.reduce((a, b) => a + b, 0);
    local[t] = ex[top] / s;
    if (out.evidence[top][t] - Math.max(...out.evidence.filter((_, c) => c !== top).map((e) => e[t])) >
        out.evidence[top][peak] - Math.max(...out.evidence.filter((_, c) => c !== top).map((e) => e[peak]))) peak = t;
  }
  const beats = detectBeats(mv);
  const st = rhythmStats(beats);
  return { ...out, top, local, peakSec: (peak + 0.5) * 128 / FS, beats, st, hp: highpass(mv) };
}

// Early beats as the classical detector sees them (independent of the model): an RR interval under 75% of the
// median. Only for strips with a few isolated early beats; a fast irregular run (e.g. AF) has no single "early" beat.
function earlyBeats(a) {
  const rr = a.st.rr || [];
  if (a.probs[3] >= 0.5 || a.st.hr == null || rr.length < 5) return [];
  const med = rr.slice().sort((x, y) => x - y)[rr.length >> 1];
  const e = [];
  // the first and last intervals are skipped: a beat cut by the recording edge looks falsely early
  for (let k = 1; k < rr.length - 1; k++) if (rr[k] < 0.75 * med) e.push(a.beats[k + 1] / FS);
  return e.length > rr.length / 3 ? [] : e;
}

// probabilities above 99.5% are shown as ">99%", never as a certain "100%"
const pct = (v) => (v > 0.995 ? ">99%" : v < 0.005 ? "<1%" : `${Math.round(100 * v)}%`);
// beat numbers come from a classical detector; on strips the model reads as noise they are not trustworthy
function beatFacts(a) {
  const shaky = a.probs[3] >= 0.5 || a.st.hr == null;
  const [irr, irrSub] = irregText(a.st);
  const note = "unreliable on this strip: too noisy for the beat detector";
  return fact("Heart rate", a.st.hr ? `${Math.round(a.st.hr)} /min` : "-", shaky ? "dim" : "", shaky ? note : `${a.st.beats} beats detected`) +
    fact("Beat-to-beat change", irr, shaky ? "dim" : "", shaky ? note : irrSub);
}

function fact(k, v, cls = "", sub = "") {
  return `<div class="fact"><span class="k">${k}</span><span class="v ${cls}">${v}${sub ? `<small>${sub}</small>` : ""}</span></div>`;
}
function probBars(p) {
  const top = p.indexOf(Math.max(...p));
  return `<div class="bars">${p.map((v, c) => `<div class="barrow${c === top ? " top" : ""}"><span>${SHORT[c]}</span><span class="track"><span class="fill" style="display:block;width:${(100 * v).toFixed(1)}%"></span></span><span class="pct">${pct(v)}</span></div>`).join("")}</div>`;
}
function irregText(st) {
  if (st.irregularity == null) return ["not enough beats found", ""];
  const r = deck.stats.irregularity;
  return [`${Math.round(100 * st.irregularity)}%`, `typical strip: normal ${Math.round(100 * r.N)}%, AF ${Math.round(100 * r.A)}%, other varies, ${Math.round(100 * deck.stats.iqr.O[0])}-${Math.round(100 * deck.stats.iqr.O[1])}% for the middle half`];
}

// ---------- practice ----------
function shuffle(a, rnd = Math.random) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }

function newSession() {
  // a fixed set can be shared as a link: ?strips=A00253,A00252 (teachers, demos)
  const fixed = new URLSearchParams(location.search).get("strips");
  if (fixed) {
    const items = fixed.split(",").map((id) => deck.records.find((r) => r.id === id.trim())).filter(Boolean);
    if (items.length) { session = { items, i: 0, answers: [] }; return; }
  }
  const seen = new Set(JSON.parse(localStorage.getItem("sw-seen") || "[]"));
  const pick = [];
  MIX.forEach((k, c) => {
    let pool = deck.records.filter((r) => r.label === c && !seen.has(r.id));
    if (pool.length < k) pool = deck.records.filter((r) => r.label === c);
    pick.push(...shuffle(pool.slice()).slice(0, k));
  });
  session = { items: shuffle(pick), i: 0, answers: [] };
}

function show(id) {
  for (const s of document.querySelectorAll(".screen")) s.hidden = s.id !== id;
  window.scrollTo(0, 0);
}

function loadStrip() {
  const r = session.items[session.i];
  cur = { rec: r, mv: Float64Array.from(deck.pcm.subarray(r.k * deck.length, (r.k + 1) * deck.length), (x) => x / deck.scale) };
  cur.a = analyse(cur.mv);
  choice = null; mark = null;
  $("count").textContent = `${session.i + 1} / ${session.items.length}`;
  $("bar").style.width = `${(100 * (session.i + 1)) / session.items.length}%`;
  $("stripmeta").textContent = `${Math.round(cur.mv.length / FS)} s, single lead`;
  $("taphint").hidden = false;
  for (const o of document.querySelectorAll(".opt")) o.setAttribute("aria-checked", "false");
  $("check").disabled = true;
  $("ask").hidden = false; $("reveal").hidden = true; $("learn").open = false;
  $("scroller").scrollLeft = 0;
  drawStrip($("strip"), cur.a.hp, { beats: cur.a.beats, rr: cur.a.st.rr });
  $("strip").setAttribute("aria-label", describe(cur.a, false));
}

function reveal() {
  const r = cur.rec, a = cur.a, label = r.label, mp = a.probs[a.top];
  const youRight = choice === label, modelRight = a.top === label;
  // A single "strongest spot" is meaningful for "other rhythm" (early beats and pauses are local events; on held-out
  // strips it lands within 1 s of an early beat 57-61% of the time, eval/localisation.json). AF, normal and noise are whole-strip patterns.
  const localised = a.top === 2;
  const markHit = mark != null && localised ? Math.abs(mark - a.peakSec) <= 1 : null;
  const early = earlyBeats(a);
  const earlyDist = mark != null && early.length ? Math.min(...early.map((t) => Math.abs(t - mark))) : null;
  session.answers.push({ id: r.id, label, you: choice, model: a.top, markHit, earlyHit: earlyDist == null ? null : earlyDist <= 0.5 });
  // labels come from the dataset's expert review; a few are debatable, so say so when the model disagrees confidently
  const disputed = !modelRight && mp >= 0.85;
  $("verdict").innerHTML = youRight ? `<span class="good">Correct.</span> It's ${LONG[label].toLowerCase()}.` : `Not quite. It's ${LONG[label].toLowerCase()}.`;
  const [irr, irrSub] = irregText(a.st);
  $("facts").innerHTML =
    fact("You", SHORT[choice], youRight ? "good" : "bad") +
    fact("Expert label", LONG[label]) +
    fact("AI model", `${SHORT[a.top]} ${pct(mp)}${mp < UNSURE ? " (unsure)" : ""}`, modelRight ? "good" : "bad", modelRight ? "" : (youRight ? "you beat the model on this one" : "the model got this one wrong too")) +
    probBars(a.probs) +
    beatFacts(a) +
    (early.length ? fact("Early beats (beat detector)", early.slice(0, 4).map((t) => `${t.toFixed(1)} s`).join(", ") + (early.length > 4 ? ` +${early.length - 4}` : ""), "",
      earlyDist == null ? "beats that come too soon (RR under 75% of usual); found without the AI" : earlyDist <= 0.5 ? `your mark ${mark.toFixed(1)} s is on one (within 0.5 s)` : `your mark is ${earlyDist.toFixed(1)} s from the nearest`) : "") +
    (localised
      ? fact("Strongest evidence", `${a.peakSec.toFixed(1)} s`, "blue",
          mark == null ? "tap the strip next time to compare" : markHit ? `your mark ${mark.toFixed(1)} s: near the AI's strongest step (within 1 s; a coarse region, not one beat)` : `your mark ${mark.toFixed(1)} s: ${Math.abs(mark - a.peakSec).toFixed(1)} s away`)
      : fact("Evidence", "spread across the strip", "blue", `${SHORT[a.top]} is a whole-strip pattern, not one spot`));
  $("learnbody").innerHTML = `<ul>${LEARN[label].map((s) => `<li>${s}</li>`).join("")}<li>The blue band marks the stretches the model leaned on; the taller the bar along the bottom edge, the stronger that step. Each step looks at about 10 s of signal, so it points to a region, not to one exact beat.</li>${disputed ? `<li>The model is confident in ${SHORT[a.top]} here. Expert labels in this dataset were revised several times, and a few are still debatable. Look again and decide for yourself.</li>` : ""}</ul>`;
  drawStrip($("strip"), a.hp, { beats: a.beats, rr: a.st.rr, local: a.local, mark, peak: localised ? a.peakSec : null });
  $("strip").setAttribute("aria-label", describe(a, true));
  // bring the strongest evidence into view
  const sc = $("scroller");
  sc.scrollTo({ left: localised ? Math.max(0, a.peakSec * PXS - sc.clientWidth / 2) : 0, behavior: "smooth" });
  $("taphint").hidden = true;
  $("ask").hidden = true; $("reveal").hidden = false;
  const seen = new Set(JSON.parse(localStorage.getItem("sw-seen") || "[]")); seen.add(r.id);
  localStorage.setItem("sw-seen", JSON.stringify([...seen]));
  $("next").focus({ preventScroll: true });
}

function finish() {
  const A = session.answers, you = A.filter((x) => x.you === x.label).length, mod = A.filter((x) => x.model === x.label).length;
  $("score").innerHTML = `You read <span class="accent">${you} of ${A.length}</span> strips correctly.`;
  let rows = fact("The AI model, same strips", `${mod} of ${A.length}`);
  for (let c = 0; c < 4; c++) {
    const S = A.filter((x) => x.label === c);
    if (!S.length) continue;
    rows += fact(LONG[c], `you ${S.filter((x) => x.you === c).length}/${S.length}`, "", `model ${S.filter((x) => x.model === c).length}/${S.length}`);
  }
  const M = A.filter((x) => x.markHit != null);
  const E = A.filter((x) => x.earlyHit != null);
  if (E.length) rows += fact("Your marks on an early beat", `${E.filter((x) => x.earlyHit).length} of ${E.length}`, "", "within 0.5 s of a beat the detector found early");
  if (M.length) rows += fact("Your marks on the AI's spot", `${M.filter((x) => x.markHit).length} of ${M.length}`, "", "within 1 s. The AI's spot is right about 6 times in 10, so treat it as a hint, not an answer key");
  $("scorefacts").innerHTML = rows;
  const miss = [0, 1, 2, 3].map((c) => [c, A.filter((x) => x.label === c && x.you !== c).length]).sort((p, q) => q[1] - p[1])[0];
  $("scorenote").textContent = miss[1] ? `Most missed: ${LONG[miss[0]].toLowerCase()}. Strips you haven't seen come first next time.` : "No misses. Strips you haven't seen come first next time.";
  show("result");
}

// ---------- own file ----------
async function analyseOwn(text, name) {
  $("err").hidden = true; $("ownout").hidden = true;
  try {
    const f = parseEcgText(text, Number($("fs").value) || 300);
    let mv = resample(f.mv, f.fs);
    let cut = "";
    if (mv.length > 120 * FS) { mv = mv.subarray(0, 120 * FS); cut = ", first 120 s"; }
    if (mv.length < 9 * FS) throw new Error("The recording is shorter than 9 seconds; the model needs at least 9.");
    const a = analyse(mv), mp = a.probs[a.top];
    $("ownmeta").textContent = `${name}: ${f.source}, ${f.fs} Hz${f.fs !== FS ? " resampled to 300" : ""}, ${Math.round(mv.length / FS)} s${cut}`;
    $("ownout").hidden = false;
    drawStrip($("ownstrip"), a.hp, { beats: a.beats, rr: a.st.rr, local: a.local, peak: a.top === 2 ? a.peakSec : null });
    $("ownstrip").setAttribute("aria-label", describe(a, true));
    $("ownverdict").innerHTML = mp < UNSURE ? `The model is unsure about this one.` : `The model reads this as <span class="accent">${LONG[a.top].toLowerCase()}</span>.`;
    const [irr, irrSub] = irregText(a.st);
    $("ownfacts").innerHTML = probBars(a.probs) +
      beatFacts(a) +
      (a.top === 2 ? fact("Strongest evidence", `${a.peakSec.toFixed(1)} s`, "blue") : fact("Evidence", "spread across the strip", "blue", "a whole-strip pattern"));
    $("ownout").hidden = false;
  } catch (e) {
    $("err").textContent = e.message; $("err").hidden = false;
  }
}

// ---------- wiring ----------
async function boot() {
  let pcm;
  [model, deck, pcm] = await Promise.all([loadModel("model/"), fetch("data/deck.json").then((r) => r.json()), fetch("data/deck.bin").then((r) => r.arrayBuffer())]);
  deck.pcm = new Int16Array(pcm);
  deck.records.forEach((r, k) => { r.k = k; });
}
const ready = boot();

$("start").onclick = async () => { await ready; newSession(); show("practice"); loadStrip(); };
$("again").onclick = () => $("start").onclick();
$("home2").onclick = () => show("home");
$("quit").onclick = () => show("home");
$("own").onclick = () => show("ownfile");
$("back2").onclick = () => show("home");
for (const o of document.querySelectorAll(".opt")) {
  o.onclick = () => {
    if (!$("reveal").hidden) return;
    choice = Number(o.dataset.c);
    for (const p of document.querySelectorAll(".opt")) p.setAttribute("aria-checked", String(p === o));
    $("check").disabled = false;
  };
}
$("check").onclick = reveal;
$("next").onclick = () => { session.i++; session.i < session.items.length ? loadStrip() : finish(); };
$("strip").addEventListener("click", (e) => {
  if (!$("reveal").hidden) return;
  const rect = e.target.getBoundingClientRect();
  mark = (e.clientX - rect.left) / PXS;
  drawStrip($("strip"), cur.a.hp, { beats: cur.a.beats, rr: cur.a.st.rr, mark });
});
document.addEventListener("keydown", (e) => {
  if ($("practice").hidden) return;
  if (!$("ask").hidden && "1234".includes(e.key)) document.querySelectorAll(".opt")[Number(e.key) - 1].click();
  else if (e.key === "Enter" && !$("ask").hidden && !$("check").disabled) reveal();
});
$("file").onchange = async (e) => { const f = e.target.files[0]; if (f) { await ready; analyseOwn(await f.text(), f.name); } };
const drop = $("drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", async (e) => { e.preventDefault(); drop.classList.remove("over"); const f = e.dataTransfer.files[0]; if (f) { await ready; analyseOwn(await f.text(), f.name); } });
$("sample").onclick = async () => { await ready; analyseOwn(await (await fetch("data/sample-applewatch-format.csv")).text(), "sample-applewatch-format.csv"); };
