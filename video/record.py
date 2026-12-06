"""Record the demo video by driving the real app, with narration timed to each scene.

usage: python video/record.py BASE_URL OUT_DIR
  1. edge-tts narrates each scene of video/scenes.json
  2. Playwright drives the app; CDP screencast frames are kept with wall-clock timestamps
  3. ffmpeg builds a constant 30 fps video and lays the narration under it -> OUT_DIR/demo.mp4 (+ demo.srt)
Captions are drawn on the page (bottom bar), so the video and the .srt say the same thing.
"""
import sys, os, json, time, subprocess, re, base64
from playwright.sync_api import sync_playwright

BASE, OUT = sys.argv[1].rstrip("/") + "/", os.path.abspath(sys.argv[2])
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)
W, H = 1280, 800
EDGE = os.path.expanduser("~/miniconda3/bin/edge-tts")
VOICE = "en-US-AndrewNeural"
CHROME = os.path.expanduser("~/.cache/ms-playwright/chromium-1200/chrome-linux64/chrome")
scenes = json.load(open(os.path.join(HERE, "scenes.json")))
for s in scenes:
    mp3 = os.path.join(OUT, f"tts_{s['id']}.mp3")
    if not os.path.exists(mp3):
        subprocess.run([EDGE, "--voice", VOICE, "--rate=+2%", "--text", s["say"], "--write-media", mp3], check=True, capture_output=True)
    s["dur"] = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", mp3], capture_output=True, text=True).stdout.strip())
    print(s["id"], round(s["dur"], 1), flush=True)

OVERLAY = """
(() => { if (document.getElementById('demo-cap')) return;
  const st = document.createElement('style');
  st.textContent = `#demo-cap{position:fixed;left:50%;bottom:22px;transform:translateX(-50%);max-width:1040px;width:max-content;background:rgba(25,31,40,.88);color:#fff;font:600 21px/1.4 -apple-system,Segoe UI,sans-serif;padding:12px 22px;border-radius:14px;z-index:2147483646;text-align:center;pointer-events:none}
  #demo-cap:empty{display:none} #demo-cur{position:fixed;left:640px;top:400px;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;background:rgba(49,130,246,.35);border:2px solid #3182f6;z-index:2147483647;pointer-events:none;transition:left .55s ease,top .55s ease}`;
  document.documentElement.appendChild(st);
  const c = document.createElement('div'); c.id = 'demo-cap'; document.documentElement.appendChild(c);
  const k = document.createElement('div'); k.id = 'demo-cur'; document.documentElement.appendChild(k);
})()"""
srt, PUMP = [], [None]
t0 = None


def now(): return time.time() - t0
def nap(sec=0.05):
    PUMP[0].wait_for_timeout(int(sec * 1000)) if PUMP[0] else time.sleep(sec)


def cap(pg, text):
    pg.evaluate(OVERLAY); pg.evaluate("t => { document.getElementById('demo-cap').textContent = t }", text)


def chunks(text):
    parts = re.split(r"(?<=[.!?:])\s+", text); out, cur = [], ""
    for p in parts:
        if len(cur) + len(p) > 110 and cur: out.append(cur); cur = p
        else: cur = (cur + " " + p).strip()
    return out + ([cur] if cur else [])


def scene(pg, sid, actions):
    s = next(x for x in scenes if x["id"] == sid); start = now(); s["start"] = start
    parts = chunks(s["say"]); total = sum(len(p) for p in parts); marks, acc = [], 0
    for p in parts: marks.append((start + s["dur"] * acc / total, p)); acc += len(p)
    st = {"i": 0}
    def tick():
        while st["i"] < len(marks) and now() >= marks[st["i"]][0]:
            cap(pg, marks[st["i"]][1]); st["i"] += 1
    tick(); actions(tick)
    while now() < start + s["dur"] + 0.6: tick(); nap()
    for k, (t, p) in enumerate(marks):
        srt.append((t, marks[k + 1][0] if k + 1 < len(marks) else start + s["dur"] + 0.3, p))


def wait(sec, tick):
    t = time.time()
    while time.time() - t < sec: tick(); nap(0.05)


def move(pg, sel, tick, dx=None, dy=None):
    box = pg.locator(sel).first.bounding_box()
    x = box["x"] + (box["width"] / 2 if dx is None else dx); y = box["y"] + (box["height"] / 2 if dy is None else dy)
    pg.evaluate(OVERLAY)
    pg.evaluate("([x,y]) => { const c = document.getElementById('demo-cur'); c.style.left = x + 'px'; c.style.top = y + 'px'; }", [x, y])
    wait(0.65, tick); return x, y


def click(pg, sel, tick, pause=0.5, dx=None, dy=None):
    x, y = move(pg, sel, tick, dx, dy)
    if dx is None: pg.locator(sel).first.click()
    else:  # re-measure after the cursor animation: a smooth scroll may still have been moving the page
        box = pg.locator(sel).first.bounding_box(); pg.mouse.click(box["x"] + dx, box["y"] + (box["height"] / 2 if dy is None else dy))
    wait(pause, tick)


def scroll_to(pg, y, tick, sec=0.8):
    pg.evaluate("y => window.scrollTo({top: y, behavior: 'smooth'})", y); wait(sec, tick)


CARD = """<html><body style="margin:0;height:100vh;display:flex;align-items:center;justify-content:center;background:#fff;font-family:-apple-system,Segoe UI,sans-serif;color:#191f28">
<div style="max-width:1000px;padding:40px">%s</div></body></html>"""
TITLE = CARD % """<div style="font-size:26px;font-weight:700;color:#3182f6;margin-bottom:24px">Stripwise</div>
<div style="font-size:60px;font-weight:800;line-height:1.15;letter-spacing:-.03em">Read the strip first.<br><span style="color:#3182f6">Then see where the AI looked.</span></div>
<div style="font-size:22px;color:#6b7684;margin-top:26px">A practice tool for single-lead ECG rhythm strips. For learning, not diagnosis.</div>"""
ROWS = [("As recorded", "0.81 / 81%", "0.81 / 86%"), ("Lead reversed", "0.83 / 85%", "0.82 / 88%"), ("300 → 512 → 300 Hz", "0.81 / 81%", "0.81 / 86%"), ("White noise, SNR 10 dB", "0.80 / 80%", "0.81 / 86%"), ("First 10 s only", "0.75 / 71%", "0.76 / 78%"), ("Real electrode motion, SNR 0 dB", "not run", "0.75 / 79%"), ("Baseline wander 0.5 mV, 0.3 Hz", "0.68 / 44%", "0.83 / 84%")]
TESTS = CARD % ("""<div style="font-size:40px;font-weight:800;letter-spacing:-.02em;margin-bottom:8px">Held-out test: 1,277 recordings</div>
<div style="font-size:22px;color:#6b7684;margin-bottom:26px">Challenge score (mean F1 of normal, AF, other). Score / AF recall. Classical RR rule on AF: F1 0.55. CNN: 0.77.</div>
<table style="font-size:24px;border-collapse:collapse;width:100%%;background:#f2f4f6;border-radius:18px"><tr style="color:#6b7684;font-size:18px"><td style="padding:14px 22px">Condition</td><td>Round 1 model</td><td>Shipped model</td></tr>""" +
    "".join(f"<tr style=\"border-top:1px solid #e5e8eb;{'font-weight:700' if i == len(ROWS) - 1 else ''}\"><td style=\"padding:12px 22px\">{a}</td><td style=\"padding:0 18px;{'color:#e5484d' if i == len(ROWS) - 1 else ''}\">{b}</td><td style=\"padding:0 18px;{'color:#1b8b4b' if i == len(ROWS) - 1 else ''}\">{c}</td></tr>" for i, (a, b, c) in enumerate(ROWS)) + "</table>")
CLOSE = CARD % """<div style="font-size:26px;font-weight:700;color:#3182f6;margin-bottom:24px">Stripwise</div>
<div style="font-size:52px;font-weight:800;line-height:1.2;letter-spacing:-.03em">Read the strip first.<br>Then see where the AI looked.</div>
<div style="font-size:22px;color:#6b7684;margin-top:26px">stripwise.pages.dev · github.com/pineapplesour/stripwise<br>Data: PhysioNet/CinC Challenge 2017 (ODC-By). Not a medical device.</div>"""

STRIPS = "A00253,A08332,A00252"
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=CHROME)
    ctx = b.new_context(viewport={"width": W, "height": H})
    pg = ctx.new_page(); PUMP[0] = pg
    pg.goto(BASE + "?strips=" + STRIPS); pg.wait_for_load_state("networkidle")
    fdir = os.path.join(OUT, "frames"); os.makedirs(fdir, exist_ok=True)
    for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
    frames = []; cdp = ctx.new_cdp_session(pg)
    def on_frame(ev):
        fn = os.path.join(fdir, f"{len(frames):05d}.jpg")
        open(fn, "wb").write(base64.b64decode(ev["data"])); frames.append((ev["metadata"]["timestamp"], fn))
        try: cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})
        except Exception: pass
    cdp.on("Page.screencastFrame", on_frame)
    home_html = None
    pg.set_content(TITLE)
    cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92, "maxWidth": W, "maxHeight": H, "everyNthFrame": 1})
    t0 = time.time()
    scene(pg, "title", lambda tick: None)

    def home(tick):
        pg.goto(BASE + "?strips=" + STRIPS); pg.wait_for_load_state("networkidle"); wait(1.5, tick)
        click(pg, "#start", tick, pause=0.3)
    scene(pg, "home", home)

    def ask(tick):
        wait(1.0, tick)
        pg.evaluate("document.getElementById('scroller').scrollTo({left: 900, behavior: 'smooth'})"); wait(2.0, tick)
        pg.evaluate("document.getElementById('scroller').scrollTo({left: 0, behavior: 'smooth'})"); wait(1.2, tick)
        click(pg, '.opt[data-c="1"]', tick, pause=0.6)
        click(pg, "#strip", tick, pause=0.6, dx=470, dy=110)
    scene(pg, "ask", ask)

    def reveal(tick):
        click(pg, "#check", tick, pause=1.5)
        move(pg, "#strip", tick, dx=600, dy=185); wait(4.0, tick)
        scroll_to(pg, 300, tick); move(pg, "#facts .fact:nth-of-type(3)", tick)
    scene(pg, "reveal", reveal)

    def rr(tick):
        scroll_to(pg, 0, tick)
        move(pg, "#strip", tick, dx=500, dy=255); wait(5, tick)
        scroll_to(pg, 420, tick)
        move(pg, "#facts .fact:nth-of-type(5)", tick)
    scene(pg, "rr", rr)

    def ectopic(tick):
        scroll_to(pg, 0, tick, 1.0)
        click(pg, "#next", tick, pause=1.0)
        pg.evaluate("window.scrollTo(0, 0)")
        pg.evaluate("document.getElementById('scroller').scrollTo({left: 500, behavior: 'smooth'})"); wait(1.0, tick)
        click(pg, "#strip", tick, pause=0.6, dx=915, dy=110)
        click(pg, '.opt[data-c="2"]', tick, pause=0.4)
        click(pg, "#check", tick, pause=2.0)
        move(pg, "#strip", tick, dx=pg.evaluate("9.6*100 - document.getElementById('scroller').scrollLeft"), dy=190)
        wait(2.0, tick)
        scroll_to(pg, 520, tick)
        move(pg, "#facts .fact:nth-of-type(7)", tick)
    scene(pg, "ectopic", ectopic)

    def wrong(tick):
        click(pg, "#next", tick, pause=1.0)
        click(pg, '.opt[data-c="1"]', tick, pause=0.4)
        click(pg, "#check", tick, pause=1.2)
        scroll_to(pg, 330, tick)
        move(pg, "#facts .fact:nth-of-type(3)", tick)
    scene(pg, "wrong", wrong)

    def result(tick):
        scroll_to(pg, 900, tick, 0.5)
        click(pg, "#next", tick, pause=1.0)
    scene(pg, "result", result)

    def own(tick):
        click(pg, "#home2", tick, pause=0.4)
        click(pg, "#own", tick, pause=1.0)
        click(pg, "#sample", tick, pause=1.5)
        click(pg, "#ownstripMini", tick, pause=1.2, dx=pg.locator("#ownstripMini").bounding_box()["width"] * 0.7, dy=26)
        scroll_to(pg, 380, tick, 1.5)
    scene(pg, "own", own)

    scene(pg, "tests", lambda tick: pg.set_content(TESTS))
    scene(pg, "close", lambda tick: pg.set_content(CLOSE))
    wait(1.0, lambda: None)
    t_end = time.time()
    cdp.send("Page.stopScreencast"); ctx.close(); b.close()

keep = sorted(frames)
seq = os.path.join(OUT, "seq"); os.makedirs(seq, exist_ok=True)
for f in os.listdir(seq): os.remove(os.path.join(seq, f))
j, nout = 0, int((t_end - t0) * 30)
for k in range(nout):
    t = t0 + k / 30
    while j + 1 < len(keep) and keep[j + 1][0] <= t: j += 1
    os.symlink(keep[j][1], os.path.join(seq, f"{k:06d}.jpg"))
vid = os.path.join(OUT, "screen.mp4")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", os.path.join(seq, "%06d.jpg"), "-vf", f"scale={W}:{H}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", vid], check=True)


def ts(t):
    t = max(t, 0); h = int(t // 3600); m = int(t % 3600 // 60); s = t % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")


with open(os.path.join(OUT, "demo.srt"), "w") as f:
    for i, (a, bb, txt) in enumerate(srt, 1): f.write(f"{i}\n{ts(a)} --> {ts(bb)}\n{txt}\n\n")
inputs, fl = ["-i", vid], []
for k, s in enumerate(scenes):
    inputs += ["-i", os.path.join(OUT, f"tts_{s['id']}.mp3")]; fl.append(f"[{k + 1}:a]adelay={int(s['start'] * 1000)}:all=1[a{k}]")
mix = "".join(f"[a{k}]" for k in range(len(scenes))) + f"amix=inputs={len(scenes)}:normalize=0,loudnorm=I=-16:TP=-1.5[a]"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", ";".join(fl) + ";" + mix, "-map", "0:v", "-map", "[a]",
                "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-r", "30", "-c:a", "aac", "-b:a", "160k",
                os.path.join(OUT, "demo.mp4")], check=True)
json.dump([{k: s[k] for k in ("id", "say", "start", "dur")} for s in scenes], open(os.path.join(OUT, "timeline.json"), "w"), indent=1)
print("done", os.path.join(OUT, "demo.mp4"), round(t_end - t0, 1), "s")
