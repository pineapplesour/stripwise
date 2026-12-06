// Build site/data/deck.json + deck.bin (practice pool, test split only) and the Apple-Watch-format sample file.
// deck.bin = int16 samples (1000 per mV) of every strip, 9000 each, in the order of deck.json records.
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
const WANT = [80, 70, 90, 15]; // the first 21/15/15/9 of each shuffled pool are the round 1-4 deck (same seed)
const SAMPLE = "A03792";       // kept out of the deck: used for the Apple-Health-format sample file
const pools = [[], [], [], []];
for (let i = 0; i < d.n; i++) {
  const L = d.offs[i + 1] - d.offs[i];
  if (d.split[i] === "test" && L === 9000) pools[d.labels[i]].push(i);
}
const records = [], chunks = [];
const used = new Set();
pools.forEach((p, c) => {
  for (let k = p.length - 1; k > 0; k--) { const j = Math.floor(rnd() * (k + 1)); [p[k], p[j]] = [p[j], p[k]]; }
  for (const i of p.filter((i) => d.names[i] !== SAMPLE).slice(0, WANT[c])) {
    used.add(i);
    const r = d.rec(i);
    records.push({ id: d.names[i], label: c });
    chunks.push(Buffer.from(r.buffer, r.byteOffset, r.byteLength));
  }
});
fs.writeFileSync(path.join(site, "data", "deck.json"), JSON.stringify({
  source: "PhysioNet/Computing in Cardiology Challenge 2017 training set (ODC-By 1.0), labels REFERENCE-v3.csv, test split only",
  scale: 1000, fs: 300, length: 9000, stats, records }));
fs.writeFileSync(path.join(site, "data", "deck.bin"), Buffer.concat(chunks));
console.log("deck", records.length, pools.map((p) => p.length));
// sample file: an AF record from the test split that is not in the deck, written like an Apple Health export
const af = d.names.indexOf(SAMPLE);
const up = resample(d.mv(af), 300, 512);
const lines = [`Name,Stripwise sample: PhysioNet 2017 record ${d.names[af]} (AliveCor, label AF) resampled to 512 Hz`,
  "Date of Birth,", "Recorded Date,", "Classification,", "Symptoms,", "Software Version,", "Device,", "Sample Rate,512 hertz", "Lead,Lead I", "Unit,µV", ""];
for (const v of up) lines.push((v * 1000).toFixed(3));
fs.writeFileSync(path.join(site, "data", "sample-applewatch-format.csv"), lines.join("\n") + "\n");
console.log("sample", d.names[af]);
