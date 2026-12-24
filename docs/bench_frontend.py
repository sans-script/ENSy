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

``--import-n N`` first imports a synthetic dataset of N points (three Gaussian
clusters in 64 dimensions, labels w0...w{N-1}) through the app's own
``/api/import/projector`` endpoint and measures that dataset, so the frame rate
can be read at the import limit (3,000 points) as well as at the paper's N.
On WSL, ``GALLIUM_DRIVER=d3d12`` lets Chromium (ANGLE over EGL) render on the
Windows GPU; the renderer string in the output says which device was used.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

FOCUS_TOKENS = ["time", "people", "said", "market", "would", "company", "which", "years"]


def _metrics(cdp) -> dict:
    return {m["name"]: m["value"] for m in cdp.send("Performance.getMetrics")["metrics"]}


def import_synthetic(base: str, n: int, seed: int = 0) -> tuple[str, list[str]]:
    """POST a synthetic dataset; returns (model key, token labels)."""
    import urllib.request

    import numpy as np

    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(3, 64)) * 2.0
    cat = np.arange(n) % 3
    X = centres[cat] + rng.normal(size=(n, 64))
    words = [f"w{i}" for i in range(n)]
    vectors = "\n".join("\t".join(f"{v:.6f}" for v in row) for row in X)
    metadata = "word\tcategory\n" + "\n".join(f"{w}\tc{c}" for w, c in zip(words, cat))
    body = json.dumps({"name": f"synthetic-{n}", "vectors": vectors, "metadata": metadata}).encode()
    req = urllib.request.Request(base.rstrip("/") + "/api/import/projector", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        key = json.loads(r.read())["key"]
    return key, words


def run(url: str, seconds: float, headless: bool, gpu: bool, profile: bool = False,
        tokens: list[str] | None = None, channel: str | None = None, labels: bool = True) -> dict:
    from playwright.sync_api import sync_playwright

    # ANGLE over EGL: the GPU driver when there is one; on headless Linux/WSL
    # without a GPU driver it falls back to Mesa llvmpipe (multi-threaded),
    # which is far closer to a real GPU than Chromium's SwiftShader default.
    # On Windows ANGLE's default backend (Direct3D 11) already reaches the GPU.
    import sys
    gpu_args = (["--ignore-gpu-blocklist", "--enable-gpu"] if sys.platform == "win32"
                else ["--use-gl=angle", "--use-angle=gl-egl", "--ignore-gpu-blocklist", "--enable-gpu"])
    args = gpu_args if gpu else []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless, args=args, **({"channel": channel} if channel else {}))
        browser_version = f"{channel or 'chromium'} {browser.version}"
        page = browser.new_page(viewport={"width": 1600, "height": 900})
        page.goto(url, wait_until="domcontentloaded")
        # the viewer exposes __focusCamera once a projection is loaded
        page.wait_for_function("typeof window.__focusCamera === 'function'", timeout=180_000)
        page.evaluate(f"window.__ensySetLabels && window.__ensySetLabels({json.dumps(labels)})")
        page.wait_for_timeout(3000)
        page_info = page.evaluate("""() => { const c = document.querySelector('canvas');
            return { canvas: c ? [c.width, c.height] : null, devicePixelRatio: window.devicePixelRatio,
                     visibility: document.visibilityState, hasFocus: document.hasFocus() }; }""")
        renderer = page.evaluate(
            "(() => { const c = document.createElement('canvas').getContext('webgl');"
            " const e = c && c.getExtension('WEBGL_debug_renderer_info');"
            " return e ? c.getParameter(e.UNMASKED_RENDERER_WEBGL) : 'unknown'; })()")
        page.evaluate("""() => {
            window.__benchFrames = 0;
            window.__benchTimes = [];
            window.__benchRecord = false;
            let last = null;
            const tick = (t) => {
                window.__benchFrames++;
                if (window.__benchRecord && last !== null) window.__benchTimes.push(t - last);
                last = t;
                requestAnimationFrame(tick);
            };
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
        page.evaluate("window.__benchTimes = []; window.__benchRecord = true")
        r0 = page.evaluate("window.__ensyRenderCount ?? null")
        t0 = time.perf_counter()
        i = 0
        perf = []
        while time.perf_counter() - t0 < seconds:
            toks = tokens or FOCUS_TOKENS
            tok = toks[i % len(toks)]
            page.evaluate(f"window.__focusCamera({json.dumps(tok)}, 10, true, 1.0)")
            i += 1
            page.wait_for_timeout(700)
            p = page.evaluate("window.__ensyPerf ?? null")
            if p:
                perf.append(p)
        elapsed = time.perf_counter() - t0
        m1 = _metrics(cdp)
        f1 = page.evaluate("window.__benchFrames")
        frame_ms = page.evaluate("window.__benchRecord = false, window.__benchTimes")
        r1 = page.evaluate("window.__ensyRenderCount ?? null")
        hot = _hot_functions(cdp.send("Profiler.stop")["profile"]) if profile else None
        browser.close()

    def per_s(name: str) -> float:
        return (m1.get(name, 0.0) - m0.get(name, 0.0)) / elapsed

    return {
        "url": url,
        "browser": browser_version,
        "seconds": round(elapsed, 2),
        "webgl_renderer": renderer,
        "fps": round((f1 - f0) / elapsed, 1),
        # frame times between consecutive requestAnimationFrame callbacks
        "frame_ms_p50": round(float(np.percentile(frame_ms, 50)), 2) if frame_ms else None,
        "frame_ms_p95": round(float(np.percentile(frame_ms, 95)), 2) if frame_ms else None,
        "frame_ms_p99": round(float(np.percentile(frame_ms, 99)), 2) if frame_ms else None,
        "frames_over_33ms": round(float(np.mean(np.array(frame_ms) > 33.4)), 4) if frame_ms else None,
        "main_thread_busy_ms_per_s": round(1000 * per_s("TaskDuration"), 1),
        "script_ms_per_s": round(1000 * per_s("ScriptDuration"), 1),
        "layout_ms_per_s": round(1000 * per_s("LayoutDuration"), 1),
        "style_recalc_ms_per_s": round(1000 * per_s("RecalcStyleDuration"), 1),
        "layouts_per_s": round(per_s("LayoutCount"), 1),
        "app_renders_per_s": None if r0 is None or r1 is None else round((r1 - r0) / elapsed, 1),
        # the viewer's own profiling (scope document, Sec. 8.4), sampled every 0.7 s
        "labels": labels,
        **page_info,
        "selection_loop_ms_mean": round(float(np.mean([q["selectionLoopMs"] for q in perf])), 3) if perf else None,
        "draw_calls_median": float(np.median([q["drawCalls"] for q in perf])) if perf else None,
        "gpu_mb_approx": round(float(np.median([q["gpuBytesApprox"] for q in perf])) / 2**20, 2)
        if perf and "gpuBytesApprox" in perf[0] else None,
        "visible_labels_median": float(np.median([q["visibleLabels"] for q in perf])) if perf else None,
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
    ap.add_argument("--channel", default=None, help="installed browser instead of Playwright's Chromium (msedge, chrome)")
    ap.add_argument("--labels", choices=("on", "off"), default="on", help="token labels drawn or not")
    ap.add_argument("--import-n", type=int, default=None, help="measure a synthetic imported dataset of N points")
    args = ap.parse_args(argv)
    url, tokens = args.url, None
    if args.import_n:
        from urllib.parse import urlsplit

        base = "{0.scheme}://{0.netloc}".format(urlsplit(args.url))
        key, words = import_synthetic(base, args.import_n)
        url = f"{base}/?model={key}&algorithm=umap"
        tokens = words[:: max(1, len(words) // 8)][:8]
    runs = []
    for k in range(args.repeat):
        r = run(url, args.seconds, headless=not args.headed, gpu=not args.no_gpu, profile=args.profile, tokens=tokens,
                channel=args.channel, labels=args.labels == "on")
        r["n_points"] = args.import_n
        print(json.dumps(r), flush=True)
        runs.append(r)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(runs, f, indent=1)


if __name__ == "__main__":
    main()
