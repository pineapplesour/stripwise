// Beat detector check against cardiologist beat annotations (MIT-BIH Arrhythmia Database, lead MLII).
// Each record is resampled 360 -> 300 Hz with the app's resample() and run through detectBeats() in 30 s windows,
// the length the app sees. A detection within 150 ms of an annotated beat is a match.
// usage: node eval/beats_mitdb.mjs MITDB_DIR > eval/beats_mitdb.json
import fs from "node:fs";
import path from "node:path";
import { FS, resample, detectBeats } from "../site/js/signal.js";
const dir = process.argv[2];
const idx = JSON.parse(fs.readFileSync(path.join(dir, "mitdb_index.json")));
const buf = fs.readFileSync(path.join(dir, "mitdb_int16.bin"));
const raw = new Int16Array(buf.buffer, buf.byteOffset, buf.length / 2);
const PACED = new Set(["102", "104", "107", "217"]);
const tol = 0.15 * FS, W = 30 * FS;
const per = [];
for (let r = 0; r < idx.names.length; r++) {
  const mv360 = Float64Array.from(raw.subarray(idx.offs[r], idx.offs[r + 1]), (v) => v / 1000);
  const mv = resample(mv360, 360, FS);
  const ref = idx.beats[r].map((s) => s * FS / 360);
  let tp = 0, fp = 0, fn = 0;
  for (let s0 = 0; s0 + W <= mv.length; s0 += W) {
    const det = detectBeats(mv.subarray(s0, s0 + W)).map((i) => i + s0);
    // ignore beats within 0.5 s of the window edges (the app cannot judge a cut beat either)
    const inWin = (t) => t >= s0 + 0.5 * FS && t < s0 + W - 0.5 * FS;
    const R = ref.filter(inWin), D = det.filter(inWin);
    let j = 0; const used = new Set();
    for (const t of R) {
      while (j < D.length && D[j] < t - tol) j++;
      let k = j, hit = -1;
      while (k < D.length && D[k] <= t + tol) { if (!used.has(k)) { hit = k; break; } k++; }
      if (hit >= 0) { used.add(hit); tp++; } else fn++;
    }
    fp += D.length - used.size;
  }
  per.push({ record: idx.names[r], paced: PACED.has(idx.names[r]), tp, fp, fn, se: tp / (tp + fn), ppv: tp / (tp + fp) });
}
const agg = (rows) => { const tp = rows.reduce((a, b) => a + b.tp, 0), fp = rows.reduce((a, b) => a + b.fp, 0), fn = rows.reduce((a, b) => a + b.fn, 0); return { records: rows.length, beats: tp + fn, sensitivity: tp / (tp + fn), ppv: tp / (tp + fp) }; };
const worst = per.slice().sort((a, b) => (a.se + a.ppv) - (b.se + b.ppv)).slice(0, 5).map((x) => ({ record: x.record, se: +x.se.toFixed(3), ppv: +x.ppv.toFixed(3) }));
console.log(JSON.stringify({ all: agg(per), non_paced: agg(per.filter((x) => !x.paced)), worst, per_record: per }, null, 1));
