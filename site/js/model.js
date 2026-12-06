// Pure-JS inference for the rhythm CNN (no ML runtime). Weights: site/model/weights.bin (BatchNorm folded).
export async function loadModel(base = "model/") {
  const meta = await (await fetch(base + "model.json")).json();
  const buf = await (await fetch(base + "weights.bin")).arrayBuffer();
  return { meta, W: new Float32Array(buf) };
}

function conv(x, cin, L, layer, W, relu) {
  const { cout, k, stride, pad } = layer;
  const Lo = Math.floor((L + 2 * pad - k) / stride) + 1;
  const y = new Float32Array(cout * Lo);
  const w = W.subarray(layer.w, layer.w + cout * cin * k), b = W.subarray(layer.b, layer.b + cout);
  for (let o = 0; o < cout; o++) {
    const yo = o * Lo;
    y.fill(b[o], yo, yo + Lo);
    for (let c = 0; c < cin; c++) {
      const xc = c * L, wo = (o * cin + c) * k;
      for (let j = 0; j < k; j++) {
        const wv = w[wo + j];
        if (wv === 0) continue;
        const sh = j - pad;
        // output t reads input t*stride + sh
        let t0 = Math.max(0, Math.ceil(-sh / stride)), t1 = Math.min(Lo, Math.floor((L - 1 - sh) / stride) + 1);
        for (let t = t0, xi = xc + t0 * stride + sh; t < t1; t++, xi += stride) y[yo + t] += wv * x[xi];
      }
    }
  }
  if (relu) for (let i = 0; i < y.length; i++) if (y[i] < 0) y[i] = 0;
  return { y, L: Lo };
}

// x: Float32Array (preprocessed). Returns { probs[4], logits[4], evidence: Float32Array[4][T], step }
export function run(model, x) {
  const { meta, W } = model;
  const by = Object.fromEntries(meta.layers.map((l) => [l.name, l]));
  let h = conv(x, 1, x.length, by.stem, W, true), C = by.stem.cout;
  for (let i = 0; i < meta.nblocks; i++) {
    const c1 = by[`b${i}.c1`], c2 = by[`b${i}.c2`], sc = by[`b${i}.sc`];
    const a = conv(h.y, C, h.L, c1, W, true);
    const b = conv(a.y, c1.cout, a.L, c2, W, false);
    const s = sc ? conv(h.y, C, h.L, sc, W, false) : h;
    for (let j = 0; j < b.y.length; j++) { const v = b.y[j] + s.y[j]; b.y[j] = v > 0 ? v : 0; }
    h = b; C = c2.cout;
  }
  const e = conv(h.y, C, h.L, by.head, W, false);
  const T = e.L, logits = [0, 0, 0, 0], evidence = [];
  for (let c = 0; c < 4; c++) {
    const row = e.y.subarray(c * T, (c + 1) * T);
    evidence.push(Float32Array.from(row));
    let s = 0; for (let t = 0; t < T; t++) s += row[t];
    logits[c] = s / T;
  }
  const z = logits.map((v) => v / meta.temperature), mx = Math.max(...z);
  const ex = z.map((v) => Math.exp(v - mx)), se = ex.reduce((a, b) => a + b, 0);
  return { logits, probs: ex.map((v) => v / se), evidence, step: 128 };
}
