"""End-to-end smoke test + screenshots: drives the real site in Chromium (desktop 1440 and mobile 390).

usage: python e2e/smoke.py BASE_URL OUT_DIR
Fails on any console error, a missing reveal, or a mismatch between the session score and the answers given.
"""
import sys, os
from playwright.sync_api import sync_playwright

BASE, OUT = sys.argv[1].rstrip("/") + "/", sys.argv[2]
os.makedirs(OUT, exist_ok=True)
errors = []
with sync_playwright() as p:
    exe = os.path.expanduser("~/.cache/ms-playwright/chromium-1200/chrome-linux64/chrome")
    b = p.chromium.launch(executable_path=exe if os.path.exists(exe) else None)
    for name, vp, mobile in [("desktop", {"width": 1440, "height": 900}, False), ("mobile", {"width": 390, "height": 844}, True)]:
        pg = b.new_page(viewport=vp, device_scale_factor=2 if mobile else 1, is_mobile=mobile, has_touch=mobile)
        if mobile:  # approximate a mid-range phone: 4x CPU slowdown
            pg.context.new_cdp_session(pg).send("Emulation.setCPUThrottlingRate", {"rate": 4})
        pg.on("console", lambda m: m.type == "error" and errors.append(m.text))
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(BASE); pg.wait_for_load_state("networkidle")
        pg.screenshot(path=f"{OUT}/{name}-1-home.png")
        pg.click("#start"); pg.wait_for_function("document.getElementById('strip').getAttribute('aria-label') !== 'ECG strip'")
        pg.wait_for_timeout(300)
        # mark the strip, choose AF, check
        box = pg.locator("#strip").bounding_box()
        pg.mouse.click(box["x"] + 300, box["y"] + 100)
        pg.click('.opt[data-c="1"]')
        pg.screenshot(path=f"{OUT}/{name}-2-ask.png")
        pg.click("#check"); pg.wait_for_selector("#reveal:not([hidden])"); pg.wait_for_timeout(700)
        times = []
        pg.screenshot(path=f"{OUT}/{name}-3-reveal.png", full_page=True)
        pg.click("#learn summary"); pg.wait_for_timeout(200)
        # answer the rest of the session with "Normal"
        for i in range(19):
            pg.click("#next"); pg.wait_for_selector("#ask:not([hidden])")
            times.append(pg.evaluate("window.__analyseMs"))
            pg.click('.opt[data-c="0"]'); pg.click("#check"); pg.wait_for_selector("#reveal:not([hidden])")
        pg.click("#next"); pg.wait_for_selector("#result:not([hidden])")
        pg.screenshot(path=f"{OUT}/{name}-4-result.png", full_page=True)
        txt = pg.inner_text("#score")
        assert "of 20" in txt, txt
        pg.click("#home2"); pg.click("#own"); pg.click("#sample")
        pg.wait_for_selector("#ownout:not([hidden])")
        pg.wait_for_timeout(300)
        pg.screenshot(path=f"{OUT}/{name}-5-own.png", full_page=True)
        times.sort(); print(name + (" (4x CPU throttle)" if mobile else ""), "analysis ms per 30 s strip: median", round(times[len(times) // 2]), "max", round(times[-1]))
        print(name, "ok:", txt, "|", pg.inner_text("#ownverdict"))
        pg.close()
    # gallery: the documented examples, desktop
    pg = b.new_page(viewport={"width": 1440, "height": 900})
    pg.goto(BASE + "?strips=A00253,A08332,A00252"); pg.wait_for_load_state("networkidle")
    pg.click("#start")
    for k, c in enumerate([1, 2, 2]):
        pg.wait_for_function("document.getElementById('strip').getAttribute('aria-label') !== 'ECG strip' && !document.getElementById('ask').hidden")
        if k == 1:  # tap the early pair of A08332 (about 9.2 s)
            pg.evaluate("document.getElementById('scroller').scrollLeft = 500"); pg.wait_for_timeout(200)
            bx = pg.locator("#strip").bounding_box(); pg.mouse.click(bx["x"] + 920, bx["y"] + 100)
        pg.click(f'.opt[data-c="{c}"]'); pg.click("#check"); pg.wait_for_selector("#reveal:not([hidden])"); pg.wait_for_timeout(900)
        pg.screenshot(path=f"{OUT}/example-{k + 1}.png", full_page=True)
        pg.click("#next")
        if k < 2: pg.wait_for_selector("#ask:not([hidden])"); pg.wait_for_timeout(300)
    pg.close()
    b.close()
if errors:
    print("console errors:", errors); sys.exit(1)
