"""Frontend performance benchmark (plan Sec. 8.4: profiling is engineering telemetry,
not a scientific result).

Opens the viewer in Chromium, keeps the camera moving by calling the app's own
``window.__focusCamera`` on a fixed list of tokens (the same LERP/SLERP path the
URL ``?focus=`` parameter and the presentation remote use), and measures, over a
fixed window:

* rendered frames per second (``requestAnimationFrame`` callbacks counted in the page);
* main-thread busy time per second, split into script, layout and style
  recalculation (Chrome DevTools Protocol ``Performance.getMetrics``);
* React commits per second, when the page exposes ``window.__ensyRenderCount``.

The server must already be running and serving the built frontend:

    npm run build
    python app.py                      # http://127.0.0.1:3000
    python docs/bench_frontend.py --url "http://127.0.0.1:3000/?model=qwen&algorithm=umap"

Results depend on the machine, the GPU and the browser; compare runs only on the
same machine. ``--json`` writes the numbers for the audit report.
"""
from __future__ import annotations

import argparse
import json
import time

FOCUS_TOKENS = ["time", "people", "said", "market", "would", "company", "which", "years"]


def _metrics(cdp) -> dict:
    return {m["name"]: m["value"] for m in cdp.send("Performance.getMetrics")["metrics"]}


def run(url: str, seconds: float, headless: bool, gpu: bool, profile: bool = False) -> dict:
    from playwright.sync_api import sync_playwright

    # ANGLE over EGL: the GPU driver when there is one; on headless Linux/WSL
    # without a GPU driver it falls back to Mesa llvmpipe (multi-threaded),
    # which is far closer to a real GPU than Chromium's SwiftShader default.
    args = ["--use-gl=angle", "--use-angle=gl-egl", "--ignore-gpu-blocklist", "--enable-gpu"] if gpu else []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless, args=args)
        page = browser.new_page(viewport={"width": 1600, "height": 900})
        page.goto(url, wait_until="domcontentloaded")
        # the viewer exposes __focusCamera once a projection is loaded
        page.wait_for_function("typeof window.__focusCamera === 'function'", timeout=180_000)
        page.wait_for_timeout(3000)
        renderer = page.evaluate(
            "(() => { const c = document.createElement('canvas').getContext('webgl');"
            " const e = c && c.getExtension('WEBGL_debug_renderer_info');"
            " return e ? c.getParameter(e.UNMASKED_RENDERER_WEBGL) : 'unknown'; })()")
        page.evaluate("""() => {
            window.__benchFrames = 0;
            const tick = () => { window.__benchFrames++; requestAnimationFrame(tick); };
            requestAnimationFrame(tick);
        }""")
        cdp = page.context.new_cdp_session(page)
        cdp.send("Performance.enable")
        if profile:
            cdp.send("Profiler.enable")
            cdp.send("Profiler.setSamplingInterval", {"interval": 200})
            cdp.send("Profiler.start")
        m0 = _metrics(cdp)
        f0 = page.evaluate("window.__benchFrames")
        r0 = page.evaluate("window.__ensyRenderCount ?? null")
        t0 = time.perf_counter()
        i = 0
        while time.perf_counter() - t0 < seconds:
            tok = FOCUS_TOKENS[i % len(FOCUS_TOKENS)]
            page.evaluate(f"window.__focusCamera({json.dumps(tok)}, 10, true, 1.0)")
            i += 1
            page.wait_for_timeout(700)
        elapsed = time.perf_counter() - t0
        m1 = _metrics(cdp)
        f1 = page.evaluate("window.__benchFrames")
        r1 = page.evaluate("window.__ensyRenderCount ?? null")
        hot = _hot_functions(cdp.send("Profiler.stop")["profile"]) if profile else None
        browser.close()

    def per_s(name: str) -> float:
        return (m1.get(name, 0.0) - m0.get(name, 0.0)) / elapsed

    return {
        "url": url,
        "seconds": round(elapsed, 2),
        "webgl_renderer": renderer,
        "fps": round((f1 - f0) / elapsed, 1),
        "main_thread_busy_ms_per_s": round(1000 * per_s("TaskDuration"), 1),
        "script_ms_per_s": round(1000 * per_s("ScriptDuration"), 1),
        "layout_ms_per_s": round(1000 * per_s("LayoutDuration"), 1),
        "style_recalc_ms_per_s": round(1000 * per_s("RecalcStyleDuration"), 1),
        "layouts_per_s": round(per_s("LayoutCount"), 1),
        "app_renders_per_s": None if r0 is None or r1 is None else round((r1 - r0) / elapsed, 1),
        **({"hot_functions_self_ms_per_s": {k: round(v / elapsed, 1) for k, v in hot}} if hot else {}),
    }


def _hot_functions(profile: dict, top: int = 15) -> list[tuple[str, float]]:
    """Self time per function (ms) from a CDP CPU profile, largest first."""
    nodes = {n["id"]: n for n in profile["nodes"]}
    dt = profile.get("timeDeltas", [])
    self_ms: dict[str, float] = {}
    for sid, d in zip(profile.get("samples", []), dt):
        cf = nodes[sid]["callFrame"]
        key = f"{cf['functionName'] or '(anonymous)'} {cf['url'].rsplit('/', 1)[-1]}:{cf['lineNumber'] + 1}"
        self_ms[key] = self_ms.get(key, 0.0) + d / 1000.0
    return sorted(self_ms.items(), key=lambda kv: -kv[1])[:top]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://127.0.0.1:3000/?model=qwen&algorithm=umap")
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--headed", action="store_true", help="show the browser window")
    ap.add_argument("--no-gpu", action="store_true", help="do not ask Chromium for GPU rasterisation")
    ap.add_argument("--json", default=None, help="write the runs to this file")
    ap.add_argument("--profile", action="store_true", help="also report the hottest JS functions (self time)")
    args = ap.parse_args(argv)
    runs = []
    for k in range(args.repeat):
        r = run(args.url, args.seconds, headless=not args.headed, gpu=not args.no_gpu, profile=args.profile)
        print(json.dumps(r), flush=True)
        runs.append(r)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(runs, f, indent=1)


if __name__ == "__main__":
    main()
