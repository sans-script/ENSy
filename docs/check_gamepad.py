"""Gamepad behaviour check with a simulated DualShock 4 (no hardware).

Replaces ``navigator.getGamepads`` in the page with a controllable pad that
reports the W3C standard mapping and the DualShock 4's id, then checks the
behaviour listed in docs/TEST_PLAN.md, section 6, that can be checked without a
physical controller: detection, dead zone, flight, release, presentation mode
toggling, rising-edge buttons, non-standard mappings and disconnection. The
presentation panel is hidden until key P or a controller connection opens it.

It does NOT replace the hardware tests: it cannot tell whether the browser
really maps a DualShock 4 over USB or Bluetooth to the standard layout, nor how
the sticks feel. Those are GP-1..GP-13 with the physical controller.

    npm run build && python app.py
    python docs/check_gamepad.py [--url http://127.0.0.1:3000/]

The camera pose is read from the address bar, which the viewer updates 500 ms
after the camera stops (?camX=...).
"""
from __future__ import annotations

import argparse
import json
import sys
from urllib.parse import parse_qs, urlparse

PAD_ID = "Wireless Controller (STANDARD GAMEPAD Vendor: 054c Product: 09cc)"
STEPS = [{"id": f"s{i}", "label": w, "k": 10} for i, w in enumerate(["time", "people", "said"])]

INIT = """
window.__pad = { connected: false, mapping: 'standard', id: %s, index: 0, timestamp: 0,
  axes: [0, 0, 0, 0],
  buttons: Array.from({ length: 18 }, () => ({ pressed: false, touched: false, value: 0 })) };
navigator.getGamepads = () => [window.__pad.connected ? window.__pad : null, null, null, null];
try { localStorage.setItem('ensyPresentationSteps', %s); } catch (e) {}
""" % (json.dumps(PAD_ID), json.dumps(json.dumps(STEPS)))


def main(argv=None) -> int:
    from playwright.sync_api import sync_playwright

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://127.0.0.1:3000/?model=qwen&algorithm=pca")
    args = ap.parse_args(argv)
    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}{' -- ' + detail if detail else ''}", flush=True)

    with sync_playwright() as p:
        # same flags as bench_frontend.py: without --ignore-gpu-blocklist a software
        # GL driver is blocklisted and WebGL (hence the scene) never starts
        browser = p.chromium.launch(args=["--use-gl=angle", "--use-angle=gl-egl", "--ignore-gpu-blocklist",
                                          "--enable-gpu"])
        page = browser.new_page(viewport={"width": 1400, "height": 850})
        console: list[str] = []
        page.on("console", lambda m: console.append(f"{m.type}: {m.text}") if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: console.append(f"pageerror: {e}"))
        page.add_init_script(INIT)
        page.goto(args.url, wait_until="domcontentloaded")
        try:
            page.wait_for_function("typeof window.__focusCamera === 'function'", timeout=180_000)
        except Exception:
            print("viewer did not start; console:\n  " + "\n  ".join(console[-15:]))
            raise
        page.wait_for_timeout(2500)

        panel = page.locator('[data-hud="presentation-remote"]')

        def pad(js: str, wait: int = 0) -> None:
            page.evaluate(f"(() => {{ const p = window.__pad; {js}; p.timestamp++; }})()")
            if wait:
                page.wait_for_timeout(wait)

        def pose() -> tuple[float, ...] | None:
            q = parse_qs(urlparse(page.url).query)
            keys = ("camX", "camY", "camZ", "camRX", "camRY")
            return tuple(float(q[k][0]) for k in keys) if all(k in q for k in keys) else None

        def settled_pose() -> tuple[float, ...] | None:
            page.wait_for_timeout(900)  # > 500 ms URL settle timer
            return pose()

        def moved(a, b, tol=1e-3) -> bool:
            return a is None or b is None or max(abs(x - y) for x, y in zip(a, b)) > tol

        check("no controller: presentation panel hidden", panel.count() == 0)
        page.keyboard.press("p")
        page.wait_for_timeout(300)
        check("key P opens the panel, which reports no controller", "no controller" in panel.inner_text())
        page.keyboard.press("p")
        page.wait_for_timeout(300)

        pad("p.connected = true", 300)
        check("connecting a controller opens the panel", panel.count() == 1)
        text = panel.inner_text()
        check("detection: standard DualShock 4 recognised",
              "controller connected" in text and "DualShock 4 (054c:09cc)" in text, text.replace("\n", " | ")[:120])

        pad("p.axes[0] = 0.4", 300)
        pad("p.axes[0] = 0", 0)
        p0 = settled_pose()
        page.wait_for_timeout(1500)
        check("idle pad: camera does not drift", not moved(p0, pose()) and p0 is not None)

        pad("p.axes[0] = 0.12; p.axes[1] = -0.1", 1000)  # inside the 0.18 radial dead zone
        pad("p.axes[0] = 0; p.axes[1] = 0")
        p1 = settled_pose()
        check("dead zone: small deflection ignored", not moved(p0, p1))

        pad("p.axes[1] = -1", 800)  # left stick up: forward
        pad("p.axes[1] = 0")
        p2 = settled_pose()
        check("left stick moves the camera", moved(p1, p2))
        page.wait_for_timeout(1200)
        check("release: camera stops", not moved(p2, pose()))

        pad("p.axes[2] = 1", 500)  # right stick: look
        pad("p.axes[2] = 0")
        p3 = settled_pose()
        check("right stick turns the camera", p3 is not None and p2 is not None and abs(p3[4] - p2[4]) > 1e-3)

        pad("p.buttons[7].value = 1; p.buttons[7].pressed = true", 600)  # R2: ascend
        pad("p.buttons[7].value = 0; p.buttons[7].pressed = false")
        p4 = settled_pose()
        check("R2 ascends", p4 is not None and p3 is not None and p4[1] > p3[1] + 1e-3)

        # Triangle held for 1 s toggles presentation mode exactly once
        pad("p.buttons[3].pressed = true; p.buttons[3].value = 1", 1000)
        pad("p.buttons[3].pressed = false; p.buttons[3].value = 0", 300)
        check("Triangle held: presentation mode toggles once", "Stop (Esc, Y)" in panel.inner_text())

        pad("p.axes[1] = -1", 800)
        pad("p.axes[1] = 0")
        p5 = settled_pose()
        check("presentation mode: sticks do not move the camera", not moved(p4, p5))

        pad("p.buttons[5].pressed = true; p.buttons[5].value = 1", 1000)  # R1 held
        pad("p.buttons[5].pressed = false; p.buttons[5].value = 0", 300)
        t1 = panel.inner_text()
        pad("p.buttons[5].pressed = true; p.buttons[5].value = 1", 300)  # a short press; software WebGL can draw at under 10 fps
        pad("p.buttons[5].pressed = false; p.buttons[5].value = 0", 300)
        t2 = panel.inner_text()
        pad("p.buttons[4].pressed = true; p.buttons[4].value = 1", 300)  # L1
        pad("p.buttons[4].pressed = false; p.buttons[4].value = 0", 300)
        t3 = panel.inner_text()
        check("R1 held advances one step; R1 again advances; L1 goes back",
              "2 / 3" in t1 and "3 / 3" in t2 and "2 / 3" in t3,
              " -> ".join(next((ln for ln in t.splitlines() if " / " in ln), "?") for t in (t1, t2, t3)))

        pad("p.buttons[3].pressed = true; p.buttons[3].value = 1", 300)
        pad("p.buttons[3].pressed = false; p.buttons[3].value = 0", 300)
        check("Triangle again leaves presentation mode", "Start (Y)" in panel.inner_text())
        page.wait_for_timeout(2500)  # let the last step's camera glide finish

        pad("p.axes[1] = -1", 400)
        pad("p.connected = false", 300)  # unplugged mid-flight
        p6 = settled_pose()
        page.wait_for_timeout(1200)
        check("disconnect mid-flight: camera stops", not moved(p6, pose()))
        check("disconnect: panel says so", "no controller" in panel.inner_text())

        pad("p.axes[1] = 0; p.mapping = ''; p.connected = true", 300)
        check("non-standard mapping: reported", "without standard mapping" in panel.inner_text())
        pad("p.axes[1] = -1", 800)
        pad("p.axes[1] = 0")
        p7 = settled_pose()
        check("non-standard mapping: ignored (no movement)", not moved(p6, p7))
        browser.close()

    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
