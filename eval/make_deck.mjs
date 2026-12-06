// Build site/data/deck.json (practice pool, test split only) and the Apple-Watch-format sample file.
// usage: node eval/make_deck.mjs DATA_DIR SITE_DIR
import fs from "node:fs";
import path from "node:path";
import { openData } from "./data.mjs";
import { resample } from "../site/js/signal.js";
const [dir, site] = process.argv.slice(2);
const d = openData(dir);
const stats = JSON.parse(fs.readFileSync(path.join(site, "data", "stats.json")));
// deterministic PRNG
let s = 12345; const rnd = () => ((s = (s * 1103515245 + 12345) % 2147483648) / 2147483648);
const WANT = [21, 15, 15, 9];
const pools = [[], [], [], []];
for (let i = 0; i < d.n; i++) {
  const L = d.offs[i + 1] - d.offs[i];
  if (d.split[i] === "test" && L >= 9000 && L <= 9000) pools[d.labels[i]].push(i);
}
const records = [];
const used = new Set();
pools.forEach((p, c) => {
  for (let k = p.length - 1; k > 0; k--) { const j = Math.floor(rnd() * (k + 1)); [p[k], p[j]] = [p[j], p[k]]; }
  for (const i of p.slice(0, WANT[c])) {
    used.add(i);
    const r = d.rec(i);
    records.push({ id: d.names[i], label: c, mv: Buffer.from(r.buffer, r.byteOffset, r.byteLength).toString("base64") });
  }
});
fs.writeFileSync(path.join(site, "data", "deck.json"), JSON.stringify({
  source: "PhysioNet/Computing in Cardiology Challenge 2017 training set (ODC-By 1.0), labels REFERENCE-v3.csv, test split only",
  scale: 1000, fs: 300, stats, records }));
console.log("deck", records.length, pools.map((p) => p.length));
// sample file: an AF record from the test split that is not in the deck, written like an Apple Health export
const af = pools[1].find((i) => !used.has(i));
const up = resample(d.mv(af), 300, 512);
const lines = [`Name,Stripwise sample: PhysioNet 2017 record ${d.names[af]} (AliveCor, label AF) resampled to 512 Hz`,
  "Date of Birth,", "Recorded Date,", "Classification,", "Symptoms,", "Software Version,", "Device,", "Sample Rate,512 hertz", "Lead,Lead I", "Unit,µV", ""];
for (const v of up) lines.push((v * 1000).toFixed(3));
fs.writeFileSync(path.join(site, "data", "sample-applewatch-format.csv"), lines.join("\n") + "\n");
console.log("sample", d.names[af]);
