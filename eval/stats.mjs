// Reference numbers shown next to a student's strip: median beat-to-beat change per class (training split only).
// usage: node eval/stats.mjs DATA_DIR > site/data/stats.json
import { openData } from "./data.mjs";
import { detectBeats, rhythmStats } from "../site/js/signal.js";
const d = openData(process.argv[2]);
const per = [[], [], [], []], hr = [[], [], [], []];
let none = 0;
for (let i = 0; i < d.n; i++) {
  if (d.split[i] !== "train") continue;
  const st = rhythmStats(detectBeats(d.mv(i)));
  if (st.irregularity == null) { none++; continue; }
  per[d.labels[i]].push(st.irregularity); hr[d.labels[i]].push(st.hr);
}
const q = (a, p) => { const s = a.slice().sort((x, y) => x - y); return s[Math.floor(p * (s.length - 1))]; };
const out = { irregularity: {}, iqr: {}, hr: {}, n: {}, no_beats: none };
"NAO~".split("").forEach((c, k) => {
  out.irregularity[c] = +q(per[k], 0.5).toFixed(4);
  out.iqr[c] = [+q(per[k], 0.25).toFixed(4), +q(per[k], 0.75).toFixed(4)];
  out.hr[c] = +q(hr[k], 0.5).toFixed(1); out.n[c] = per[k].length;
});
console.log(JSON.stringify(out, null, 1));
