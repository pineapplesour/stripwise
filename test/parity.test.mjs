// The browser model (pure JS, BatchNorm folded) must match PyTorch on every practice strip.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { preprocess } from "../site/js/signal.js";
import { run } from "../site/js/model.js";

const site = new URL("../site/", import.meta.url);
const meta = JSON.parse(fs.readFileSync(new URL("model/model.json", site)));
const wb = fs.readFileSync(new URL("model/weights.bin", site));
const model = { meta, W: new Float32Array(wb.buffer, wb.byteOffset, wb.length / 4) };
const deck = JSON.parse(fs.readFileSync(new URL("data/deck.json", site)));
const ref = JSON.parse(fs.readFileSync(new URL("./fixtures/parity.json", import.meta.url)));

test("JS inference matches PyTorch on all practice strips", () => {
  let worst = 0;
  for (const r of deck.records) {
    const b = Buffer.from(r.mv, "base64");
    const mv = Float64Array.from(new Int16Array(b.buffer, b.byteOffset, b.length / 2), (v) => v / deck.scale);
    const out = run(model, preprocess(mv));
    const py = ref[r.id];
    assert.equal(out.evidence[0].length, py.evidence_len, r.id + " evidence length");
    for (let c = 0; c < 4; c++) worst = Math.max(worst, Math.abs(out.probs[c] - py.probs[c]));
    assert.equal(out.probs.indexOf(Math.max(...out.probs)), py.probs.indexOf(Math.max(...py.probs)), r.id + " top class");
  }
  assert.ok(worst < 1e-3, "max probability difference " + worst);
  console.log("max |p_js - p_torch| =", worst.toExponential(2), "over", deck.records.length, "strips");
});
