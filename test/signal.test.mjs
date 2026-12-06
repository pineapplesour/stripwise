import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { FS, preprocess, resample, detectBeats, rhythmStats, parseEcgText } from "../site/js/signal.js";

// synthetic ECG-like signal: narrow 1.2 mV spikes at the given beat times (s) on a wandering baseline
function synth(times, dur = 30, wander = 0.3) {
  const n = dur * FS, x = new Float64Array(n);
  for (let i = 0; i < n; i++) x[i] = wander * Math.sin(2 * Math.PI * 0.25 * i / FS);
  for (const t of times) { const c = Math.round(t * FS); for (let k = -6; k <= 6; k++) if (c + k >= 0 && c + k < n) x[c + k] += 1.2 * Math.exp(-(k * k) / 8); }
  return x;
}

test("regular 75 /min rhythm: rate found, near-zero irregularity", () => {
  const times = []; for (let t = 0.5; t < 29.5; t += 0.8) times.push(t);
  const st = rhythmStats(detectBeats(synth(times)));
  assert.ok(Math.abs(st.hr - 75) < 1.5, "hr " + st.hr);
  assert.ok(st.irregularity < 0.02, "irregularity " + st.irregularity);
  assert.ok(Math.abs(st.beats - times.length) <= 1, `beats ${st.beats} vs ${times.length}`);
});

test("irregular rhythm: irregularity well above the regular case", () => {
  let s = 7; const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  const times = []; for (let t = 0.4; t < 29.5; t += 0.45 + 0.6 * rnd()) times.push(t);
  const st = rhythmStats(detectBeats(synth(times)));
  assert.ok(st.irregularity > 0.15, "irregularity " + st.irregularity);
});

test("inverted lead still finds the beats", () => {
  const times = []; for (let t = 0.5; t < 29.5; t += 1.0) times.push(t);
  const x = synth(times).map((v) => -v);
  assert.ok(Math.abs(rhythmStats(detectBeats(x)).hr - 60) < 1.5);
});

test("preprocess: flat signal gives finite output", () => {
  const y = preprocess(new Float64Array(3000).fill(0.2));
  assert.ok(y.every(Number.isFinite));
});

test("resample 512 -> 300 keeps duration", () => {
  const x = new Float64Array(512 * 30);
  assert.equal(resample(x, 512).length, Math.floor((x.length - 1) * 300 / 512) + 1);
});

test("Apple Health export: rate and microvolts are read from the header", () => {
  const txt = fs.readFileSync(new URL("../site/data/sample-applewatch-format.csv", import.meta.url), "utf8");
  const f = parseEcgText(txt);
  assert.equal(f.fs, 512);
  assert.equal(f.source, "Apple Health ECG export");
  const p = f.mv.slice().map(Math.abs).sort()[Math.floor(f.mv.length * 0.99)];
  assert.ok(p > 0.1 && p < 10, "amplitude in mV " + p);
});

test("plain one-column CSV in microvolts is detected by amplitude", () => {
  const vals = []; for (let i = 0; i < 3000; i++) vals.push((800 * Math.sin(i / 20)).toFixed(1));
  const f = parseEcgText(vals.join("\n"), 250);
  assert.equal(f.fs, 250);
  assert.ok(Math.max(...f.mv) < 1);
});

test("garbage file is rejected with a readable message", () => {
  assert.throws(() => parseEcgText("hello\nworld"), /numeric samples/);
});
