"""Check WCAG contrast: every visible DOM text element on each screen (AA 4.5:1, or 3:1 for large text), plus the
colours the canvas uses for information (WCAG 1.4.11 non-text contrast 3:1; canvas text 4.5:1).

usage: python e2e/contrast.py BASE_URL   -> prints the lowest ratios and exits 1 if anything is under its threshold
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

def _lum(h):
    f = lambda v: v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def _ratio(a, b):
    a, b = _lum(a), _lum(b)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


# (what, foreground, background, need) - colours as drawn in site/js/app.js drawStrip()/drawMini().
# The light band tint behind the trace is decorative: strength is carried by the solid bar's height.
# "#d9b1c4" = darkest paper under the band tint: bold grid line #f4b9bc under rgba(49,130,246,.14).
CANVAS = [
    ("trace on paper grid line", "#191f28", "#f4b9bc", 3), ("trace on tinted band", "#191f28", "#d9b1c4", 3),
    ("evidence bar on paper", "#1b64da", "#fbe3e4", 3), ("evidence bar on white", "#1b64da", "#ffffff", 3),
    ("strongest-step triangle (white outline) on bar", "#191f28", "#ffffff", 3),
    ("student mark on paper", "#191f28", "#fbe3e4", 3), ("RR dots on panel", "#4e5968", "#f2f4f6", 3),
    ("second labels (12 px text)", "#5d6673", "#ffffff", 4.5), ("overview trace", "#4e5968", "#ffffff", 3),
    ("overview evidence bar", "#1b64da", "#ffffff", 3), ("overview window frame", "#3182f6", "#ffffff", 3),
]
rows += [("canvas", {"text": w, "ratio": round(_ratio(f, b), 2), "need": n, "px": None}) for w, f, b, n in CANVAS]
fails = [(s, r) for s, r in rows if r["ratio"] < r["need"]]
rows.sort(key=lambda x: x[1]["ratio"] - x[1]["need"])
print(len(rows) - len(CANVAS), "text elements +", len(CANVAS), "canvas colours; lowest margins:")
for s, r in rows[:8]: print(" ", s, r)
print("FAIL" if fails else "all pass", len(fails)); sys.exit(1 if fails else 0)
