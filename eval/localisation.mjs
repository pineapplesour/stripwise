// Does the "strongest evidence" marker point at the beats that make a strip abnormal?
// Test split, records labelled "Other" that contain isolated early beats (an RR interval < 75% of the median RR,
// found by the classical detector, not by the model). Strongest-evidence step = the step where the "other" logit most
// exceeds the best competing class (what the app marks). Hit = that step within TOL s of an early beat, TOL = 0.5/1/2.
// Reported twice: all such records (whatever the model answered) and the subset the model calls "Other" (the
// only case where the app shows the marker). Chance = the same test for a uniformly random time (exact coverage).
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
const TOLS = [0.5, 1, 2];
const groups = { all_labelled_other: [], model_says_other: [] };
for (let i = 0; i < d.n; i++) {
  if (d.split[i] !== "test" || d.labels[i] !== 2) continue;
  const mv = d.mv(i);
  const out = run(model, preprocess(mv));
  const top = out.probs.indexOf(Math.max(...out.probs));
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
  const dur2 = dur, row = { dmin, chance: {} };
  for (const tol of TOLS) {
    const iv = early.map((t) => [Math.max(0, t - tol), Math.min(dur2, t + tol)]).sort((a, b) => a[0] - b[0]);
    let cov = 0, cs = -1, ce = -1;
    for (const [a, b] of iv) { if (a > ce) { cov += ce - cs; cs = a; ce = b; } else ce = Math.max(ce, b); }
    cov += ce - cs; row.chance[tol] = cov / dur2;
  }
  groups.all_labelled_other.push(row); if (top === 2) groups.model_says_other.push(row);
}
const res = {};
for (const [g, rows] of Object.entries(groups)) {
  const ds = rows.map((r) => r.dmin).sort((a, b) => a - b), o = { records: rows.length, median_distance_s: ds[ds.length >> 1] };
  for (const tol of TOLS) {
    o[`hit_within_${tol}s`] = rows.filter((r) => r.dmin <= tol).length / rows.length;
    o[`chance_within_${tol}s`] = rows.reduce((a, r) => a + r.chance[tol], 0) / rows.length;
  }
  res[g] = o;
}
console.log(JSON.stringify(res, null, 1));
