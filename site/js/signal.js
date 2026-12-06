// Signal processing shared by the app, the tests and the parity check.
// preprocess() mirrors ml/common.py preprocess(); everything else is classical (no learning).

export const FS = 300;
const HP_A = 0.99; // one-pole high-pass, about 0.48 Hz at 300 Hz

function median(a) {
  const s = Float64Array.from(a).sort();
  const n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

// mV samples at 300 Hz -> high-passed, robustly scaled Float32Array (model input)
export function preprocess(mv) {
  const n = mv.length, y = new Float64Array(n);
  let px = mv[0], py = 0;
  for (let i = 0; i < n; i++) {
    py = HP_A * (py + mv[i] - px);
    px = mv[i];
    y[i] = py;
  }
  const med = median(y);
  const dev = new Float64Array(n);
  for (let i = 0; i < n; i++) dev[i] = Math.abs(y[i] - med);
  const mad = Math.max(median(dev) * 1.4826, 1e-3);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = Math.max(-40, Math.min(40, (y[i] - med) / mad));
  return out;
}

// baseline-removed mV for drawing (same high-pass, no scaling)
export function highpass(mv) {
  const n = mv.length, y = new Float32Array(n);
  let px = mv[0], py = 0;
  for (let i = 0; i < n; i++) { py = HP_A * (py + mv[i] - px); px = mv[i]; y[i] = py; }
  return y;
}

// linear resampling to 300 Hz
export function resample(x, fsIn, fsOut = FS) {
  if (fsIn === fsOut) return Float64Array.from(x);
  const n = Math.floor((x.length - 1) * fsOut / fsIn) + 1, y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const t = i * fsIn / fsOut, k = Math.floor(t), f = t - k;
    y[i] = k + 1 < x.length ? x[k] * (1 - f) + x[k + 1] * f : x[x.length - 1];
  }
  return y;
}

// Simple Pan-Tompkins style R-peak detector on a 300 Hz mV signal.
// Returns sample indices of detected beats.
export function detectBeats(mv) {
  const n = mv.length;
  const hp = highpass(mv);
  // band-limit: difference of moving averages (about 5-15 Hz), then derivative, square, integrate
  const ma = (x, w) => { const y = new Float32Array(x.length); let s = 0; for (let i = 0; i < x.length; i++) { s += x[i]; if (i >= w) s -= x[i - w]; y[i] = s / Math.min(i + 1, w); } return y; };
  const a = ma(hp, 6), b = ma(hp, 20);
  const bp = new Float32Array(n);
  for (let i = 0; i < n; i++) bp[i] = a[i] - b[i];
  const d = new Float32Array(n);
  for (let i = 2; i < n - 2; i++) { const v = (2 * bp[i + 2] + bp[i + 1] - bp[i - 1] - 2 * bp[i - 2]) / 8; d[i] = v * v; }
  const integ = ma(d, 45); // 150 ms
  // threshold from the median of 2 s block maxima: a few huge artefact blocks cannot raise it
  const blk = Math.round(2 * FS), bmax = [];
  for (let s0 = 0; s0 < n; s0 += blk) { let m = 0; for (let i = s0; i < Math.min(n, s0 + blk); i++) if (integ[i] > m) m = integ[i]; bmax.push(m); }
  const ref = median(bmax), thr = 0.3 * ref;
  const peaks = [];
  const refr = Math.round(0.25 * FS);
  for (let i = 1; i < n - 1; i++) {
    if (!(integ[i] >= integ[i - 1] && integ[i] > integ[i + 1]) || integ[i] < thr) continue;
    // locate the R peak: largest |hp| within 150 ms before the integrator peak
    let best = i, bv = -1;
    for (let j = Math.max(0, i - 45); j <= i; j++) { const v = Math.abs(hp[j]); if (v > bv) { bv = v; best = j; } }
    const last = peaks.length ? peaks[peaks.length - 1] : -Infinity;
    if (best - last < refr) {
      // two candidates too close: keep the stronger one
      if (bv > Math.abs(hp[last])) peaks[peaks.length - 1] = best;
      continue;
    }
    peaks.push(best);
  }
  return peaks;
}

// Rhythm numbers a student can check by eye on the strip.
export function rhythmStats(beats) {
  const rr = [];
  for (let i = 1; i < beats.length; i++) rr.push((beats[i] - beats[i - 1]) / FS);
  if (rr.length < 3) return { rr, beats: beats.length, hr: null, irregularity: null };
  const mrr = median(rr);
  const sd = [];
  for (let i = 1; i < rr.length; i++) sd.push(Math.abs(rr[i] - rr[i - 1]));
  return {
    rr,
    beats: beats.length,
    hr: 60 / mrr,
    // median beat-to-beat change in RR, as a share of the median RR
    irregularity: median(sd) / mrr,
    // share of successive RR changes larger than 50 ms
    pnn50: sd.filter((v) => v > 0.05).length / sd.length,
  };
}

// --- file parsing -------------------------------------------------------------

// Apple Health export (electrocardiograms/ecg_*.csv), generic one-column or two-column CSV.
// Returns { mv: Float64Array at the given rate, fs, source, note }
export function parseEcgText(text, fallbackFs = 300) {
  const lines = text.split(/\r?\n/);
  let fs = null, unit = null;
  const vals = [];
  let twoCol = false;
  for (const raw of lines) {
    const line = raw.trim();
    if (!line) continue;
    const m = line.match(/^"?sample rate"?\s*,\s*"?([\d.]+)/i);
    if (m) { fs = parseFloat(m[1]); continue; }
    const u = line.match(/^"?unit"?\s*,\s*"?([^",]+)/i);
    if (u) { unit = u[1].trim(); continue; }
    const parts = line.split(/[,;\t ]+/).filter(Boolean);
    const nums = parts.map(Number);
    if (nums.length && nums.every((v) => Number.isFinite(v))) {
      if (nums.length >= 2) twoCol = true;
      vals.push(nums[nums.length - 1]);
    }
  }
  if (vals.length < 3 * 60) throw new Error("Could not find enough numeric samples in the file.");
  let source = fs ? "Apple Health ECG export" : "CSV";
  fs = fs || fallbackFs;
  // unit: explicit, else guess from amplitude (ECG is a few mV peak to peak)
  let scale = 1;
  const isMicro = unit ? /µ|u|micro/i.test(unit) : null;
  if (isMicro === true) scale = 1 / 1000;
  else if (isMicro === null) {
    const s = vals.slice().map(Math.abs).sort((a, b) => a - b);
    const p99 = s[Math.floor(s.length * 0.99)];
    if (p99 > 50) scale = 1 / 1000; // looks like µV or ADC units
  }
  const mv = Float64Array.from(vals, (v) => v * scale);
  return { mv, fs, source, note: twoCol ? "used the last column as the signal" : "" };
}
