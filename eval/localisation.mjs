// Does the "strongest evidence" marker point at the beats that make a strip abnormal?
// Test split, records the model calls "Other" that contain early beats (an RR interval < 75% of the median RR,
// found by the classical detector, not by the model). Hit = strongest-evidence step within 1 s of an early beat.
// Chance = the same hit test for a time drawn uniformly over the record (exact, computed from interval coverage).
// usage: node eval/localisation.mjs DATA_DIR > eval/localisation.json
import fs from "node:fs";
import { openData } from "./data.mjs";
import { preprocess, detectBeats, rhythmStats, FS } from "../site/js/signal.js";
import { run } from "../site/js/model.js";
const site = new URL("../site/", import.meta.url);
const meta = JSON.parse(fs.readFileSync(new URL("model/model.json", site)));
const wb = fs.readFileSync(new URL("model/weights.bin", site));
const model = { meta, W: new Float32Array(wb.buffer, wb.byteOffset, wb.length / 4) };
const d = openData(process.argv[2]);
let n = 0, hits = 0, chance = 0; const dist = [];
for (let i = 0; i < d.n; i++) {
  if (d.split[i] !== "test" || d.labels[i] !== 2) continue;
  const mv = d.mv(i);
  const out = run(model, preprocess(mv));
  const top = out.probs.indexOf(Math.max(...out.probs));
  if (top !== 2) continue;
  const beats = detectBeats(mv), st = rhythmStats(beats);
  if (!st.hr || st.rr.length < 5) continue;
  const med = st.rr.slice().sort((a, b) => a - b)[st.rr.length >> 1];
  const early = [];
  for (let k = 0; k < st.rr.length; k++) if (st.rr[k] < 0.75 * med) early.push(beats[k + 1] / FS);
  if (!early.length || early.length > st.rr.length / 3) continue; // isolated early beats only, not a fast irregular run
  const e = out.evidence; let pk = 0, pv = -Infinity;
  for (let t = 0; t < e[0].length; t++) { const m = e[2][t] - Math.max(e[0][t], e[1][t], e[3][t]); if (m > pv) { pv = m; pk = t; } }
  const ps = (pk + 0.5) * 128 / FS, dur = mv.length / FS;
  const dmin = Math.min(...early.map((t) => Math.abs(t - ps)));
  n++; if (dmin <= 1) hits++; dist.push(dmin);
  // chance: share of the record within 1 s of any early beat
  const iv = early.map((t) => [Math.max(0, t - 1), Math.min(dur, t + 1)]).sort((a, b) => a[0] - b[0]);
  let cov = 0, cs = -1, ce = -1;
  for (const [a, b] of iv) { if (a > ce) { cov += ce - cs; cs = a; ce = b; } else ce = Math.max(ce, b); }
  cov += ce - cs; chance += cov / dur;
}
dist.sort((a, b) => a - b);
console.log(JSON.stringify({ records: n, hit_within_1s: hits / n, chance_within_1s: chance / n, median_distance_s: dist[dist.length >> 1] }, null, 1));
