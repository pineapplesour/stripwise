"""Check WCAG text contrast of every visible text element on each screen (canvas drawings excluded).

usage: python e2e/contrast.py BASE_URL   -> prints the lowest ratios and exits 1 if any text is under its AA threshold
"""
import sys, os
from playwright.sync_api import sync_playwright

JS = r"""
() => {
  const lum = (c) => { const m = c.match(/[\d.]+/g).map(Number); const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }; return 0.2126 * f(m[0]) + 0.7152 * f(m[1]) + 0.0722 * f(m[2]); };
  const bg = (el) => { for (let e = el; e; e = e.parentElement) { const c = getComputedStyle(e).backgroundColor; const m = c.match(/[\d.]+/g); if (m && (m.length < 4 || +m[3] > 0.5)) return c; } return "rgb(255,255,255)"; };
  const out = [];
  for (const el of document.querySelectorAll("body *")) {
    if (!el.offsetParent && getComputedStyle(el).position !== "fixed") continue;
    const own = [...el.childNodes].filter((n) => n.nodeType === 3 && n.textContent.trim()).map((n) => n.textContent.trim()).join(" ");
    if (!own || el.closest("button:disabled")) continue;
    const cs = getComputedStyle(el); const a = lum(cs.color), b = lum(bg(el));
    const r = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
    const px = parseFloat(cs.fontSize), bold = +cs.fontWeight >= 700;
    const need = px >= 24 || (bold && px >= 18.66) ? 3 : 4.5;
    out.push({ text: own.slice(0, 40), ratio: +r.toFixed(2), need, px });
  }
  return out;
}"""
BASE = sys.argv[1].rstrip("/") + "/"
rows = []
with sync_playwright() as p:
    exe = os.path.expanduser("~/.cache/ms-playwright/chromium-1200/chrome-linux64/chrome")
    b = p.chromium.launch(executable_path=exe if os.path.exists(exe) else None)
    pg = b.new_page(viewport={"width": 1440, "height": 900})
    pg.goto(BASE + "?strips=A00253,A08332"); pg.wait_for_load_state("networkidle")
    rows += [("home", r) for r in pg.evaluate(JS)]
    pg.click("#start"); pg.wait_for_function("document.getElementById('strip').getAttribute('aria-label') !== 'ECG strip'"); pg.click('.opt[data-c="1"]'); pg.wait_for_timeout(400)
    rows += [("ask", r) for r in pg.evaluate(JS)]
    pg.click("#check"); pg.wait_for_selector("#reveal:not([hidden])"); pg.click("#learn summary")
    rows += [("reveal", r) for r in pg.evaluate(JS)]
    pg.click("#next"); pg.click('.opt[data-c="2"]'); pg.click("#check"); pg.click("#next"); pg.wait_for_selector("#result:not([hidden])")
    rows += [("result", r) for r in pg.evaluate(JS)]
    pg.click("#home2"); pg.click("#own"); pg.click("#sample"); pg.wait_for_selector("#ownout:not([hidden])")
    rows += [("own", r) for r in pg.evaluate(JS)]
    b.close()
fails = [(s, r) for s, r in rows if r["ratio"] < r["need"]]
rows.sort(key=lambda x: x[1]["ratio"] - x[1]["need"])
print(len(rows), "text elements; lowest margins:")
for s, r in rows[:6]: print(" ", s, r)
print("FAIL" if fails else "all pass", len(fails)); sys.exit(1 if fails else 0)
