// Read the PhysioNet 2017 records dumped by ml/dump_for_node.py.
import fs from "node:fs";
import path from "node:path";
export function openData(dir) {
  const idx = JSON.parse(fs.readFileSync(path.join(dir, "index.json")));
  const buf = fs.readFileSync(path.join(dir, "raw_int16.bin"));
  const raw = new Int16Array(buf.buffer, buf.byteOffset, buf.length / 2);
  const rec = (i) => raw.subarray(idx.offs[i], idx.offs[i + 1]);
  const mv = (i) => Float64Array.from(rec(i), (v) => v / 1000);
  return { ...idx, n: idx.names.length, rec, mv };
}
