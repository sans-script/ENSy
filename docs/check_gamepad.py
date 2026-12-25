"""Gamepad behaviour check with a simulated DualShock 4 (no hardware).

Replaces ``navigator.getGamepads`` in the page with a controllable pad that
reports the W3C standard mapping and the DualShock 4's id, then checks the
behaviour listed in docs/TEST_PLAN.md, section 6, that can be checked without a
physical controller: detection, dead zone, flight, release, non-standard
mappings and disconnection. The controller's status is shown in the navigation
HUD while one is connected.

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

INIT = """
window.__pad = { connected: false, mapping: 'standard', id: %s, index: 0, timestamp: 0,
  axes: [0, 0, 0, 0],
  buttons: Array.from({ length: 18 }, () => ({ pressed: false, touched: false, value: 0 })) };
navigator.getGamepads = () => [window.__pad.connected ? window.__pad : null, null, null, null];
""" % json.dumps(PAD_ID)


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

        panel = page.locator('[data-hud="gamepad"]')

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

        check("no controller: no gamepad status in the HUD", panel.count() == 0)

        pad("p.connected = true", 600)
        check("connecting a controller shows its status in the HUD", panel.count() == 1)
        text = panel.inner_text()
        check("detection: standard DualShock 4 recognised",
              "DualShock 4 (054c:09cc)" in text, text.replace("\n", " | ")[:120])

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

        # the face and shoulder buttons do nothing now (presentation mode was removed)
        for b in (3, 4, 5):
            pad(f"p.buttons[{b}].pressed = true; p.buttons[{b}].value = 1", 300)
            pad(f"p.buttons[{b}].pressed = false; p.buttons[{b}].value = 0", 300)
        check("Triangle, L1 and R1 do not move the camera", not moved(p4, settled_pose()))

        pad("p.axes[1] = -1", 400)
        pad("p.connected = false", 300)  # unplugged mid-flight
        p6 = settled_pose()
        page.wait_for_timeout(1200)
        check("disconnect mid-flight: camera stops", not moved(p6, pose()))
        check("disconnect: status leaves the HUD", panel.count() == 0)

        pad("p.axes[1] = 0; p.mapping = ''; p.connected = true", 600)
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
