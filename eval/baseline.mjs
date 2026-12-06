// Classical, no-learning baseline for AF: "AF if the beat-to-beat change is above a threshold".
// Threshold chosen on the training split (best AF F1), then scored once on the test split.
// usage: node eval/baseline.mjs DATA_DIR > eval/baseline.json
import { openData } from "./data.mjs";
import { detectBeats, rhythmStats } from "../site/js/signal.js";
const d = openData(process.argv[2]);
const rows = { train: [], test: [] };
for (let i = 0; i < d.n; i++) {
  if (d.split[i] === "val") continue;
  const st = rhythmStats(detectBeats(d.mv(i)));
  rows[d.split[i]].push([st.irregularity ?? 1, d.labels[i]]);
}
const f1 = (R, th) => { let tp = 0, fp = 0, fn = 0; for (const [v, y] of R) { const p = v > th; if (p && y === 1) tp++; else if (p) fp++; else if (y === 1) fn++; } return { f1: 2 * tp / (2 * tp + fp + fn), recall: tp / (tp + fn), precision: tp / (tp + fp) }; };
let best = [0, -1];
for (let th = 0.02; th < 0.5; th += 0.0025) { const f = f1(rows.train, th).f1; if (f > best[1]) best = [th, f]; }
console.log(JSON.stringify({ rule: "AF if median |RR(i) - RR(i-1)| / median RR > threshold", threshold: +best[0].toFixed(4), train: f1(rows.train, best[0]), test: f1(rows.test, best[0]), n_test: rows.test.length }, null, 1));
