#!/usr/bin/env python3
"""Scripted tour of ENSy that captures the figures used in DOCS.tex.

The tour drives the real UI like a user would: it opens the custom dropdowns,
presses the camera-preset buttons, engages pointer lock by clicking the
viewport and flies with W/A/S/D/R/F and the mouse. The only programmatic hook
is ``window.__selectToken`` (pins the inspected token so a figure always shows
the same word).

Requires the backend (``python app.py``, with HF_TOKEN for the Gemma models)
serving a fresh ``vite build`` on http://127.0.0.1:3000.

Run:  python docs/capture_screenshots.py [--base-url URL] [--out docs/screenshots]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from PIL import Image
from playwright.sync_api import Page, sync_playwright

# Every figure is 16:9. 3D views are clipped to the editor area of the
# workbench ([data-region="viewport"]), about 1600 x 900 with the default panel
# sizes. Whole-window figures use a 1600 x 900 window. Narrow interface panels
# are centred on a 16:9 canvas.
# Window large enough that the editor area (the 3D viewport) is about 1600 x 900
# with the workbench chrome (title bar, activity bar, side bars, tabs, panel).
VIEWPORT = {"width": 48 + 320 + 7 + 1600 + 7 + 340, "height": 38 + 32 + 900 + 7 + 200}
WINDOW_16_9 = {"width": 1600, "height": 900}
APPROACH_MS = 1000  # forward flight after the isometric preset (14 units/s along the aim)
DEVICE_SCALE = 2  # screenshots at 2x pixel density
BASE_SETTINGS = {
    "projectionType": "umap", "modelKey": "qwen", "colorLayer": "category",
    "probeEnabled": False, "currentFilter": "all", "metricK": 10,
    "showBottomHud": True, "cameraMode": "perspective", "fov": 30,
}
MODEL_NAMES = {"gpt2": "GPT-2", "qwen": "Qwen 2.5 0.5B", "gemma": "Gemma 2B", "olmo": "OLMo 1B", "smollm2": "SmolLM2 360M", "bloom": "BLOOM 560M"}
ALGO_NAMES = {"pca": "PCA (centered)", "tsne": "t-SNE (perplexity 5)",
              "tsne_p30": "t-SNE (perplexity 30)", "umap": "UMAP", "isomap": "Isomap"}


class Tour:
    def __init__(self, page: Page, base_url: str, out: Path):
        self.page, self.base_url, self.out = page, base_url, out

    # ── state -------------------------------------------------------------
    def open(self, **settings):
        """Fresh page with the given persisted settings (what a returning user would see).

        The settings are written from a same-origin page that does not run the app;
        otherwise the running app (which saves its state every second) could
        overwrite them before the reload.
        """
        self.page.goto(self.base_url.rstrip("/") + "/api/health")
        merged = json.dumps({**BASE_SETTINGS, **settings})
        self.page.evaluate(f"localStorage.setItem('visualizerSettings', JSON.stringify({merged}))")
        self.page.goto(self.base_url)
        # the "Click viewport to navigate" hint and the minimap are UI chrome, not part of a figure
        self.page.add_style_tag(content='[data-hud="lock-hint"],[data-hud="minimap"]{display:none !important}')
        self.wait_for_data()

    def wait_for_data(self):
        self.page.wait_for_selector("text=/co-ranking/i", timeout=300_000)
        self.page.wait_for_selector("text=Computing projection", state="detached", timeout=300_000)
        self.page.wait_for_timeout(2500)  # token positions animate into place

    # ── user actions --------------------------------------------------------
    def choose(self, dropdown: str, value: str):
        self.page.click(f"button[aria-label='{dropdown}']")
        self.page.wait_for_timeout(250)
        self.page.click(f"[role='listbox'] [data-value='{value}']")
        self.page.wait_for_timeout(250)

    def preset(self, name: str):
        self.page.get_by_role("button", name=name).click()
        self.page.wait_for_timeout(2600)  # LERP/SLERP transition
        self.page.locator("aside").first.evaluate("el => el.scrollTop = 0")  # the click scrolled it

    def assert_axis_aligned_preset(self, preset: str):
        """Fail the capture if Front/Top did not settle in orthographic mode."""
        settings = self.page.evaluate(
            "() => JSON.parse(localStorage.getItem('visualizerSettings') || '{}')"
        )
        expected_hidden_axis = {"front": "z", "top": "y"}.get(preset)
        if expected_hidden_axis is None:
            raise ValueError(f"Unsupported axis-aligned preset: {preset}")
        if settings.get("cameraMode") != "parallel":
            raise AssertionError(
                f"{preset} preset is not parallel: cameraMode={settings.get('cameraMode')!r}"
            )
        hidden_axis = "show" + expected_hidden_axis.upper() + "Axis"
        if settings.get(hidden_axis) is not False:
            raise AssertionError(
                f"{preset} preset must hide the depth axis ({hidden_axis})"
            )

    def pin(self, word: str):
        self.page.evaluate(f"window.__selectToken({json.dumps(word)})")
        self.page.wait_for_timeout(800)

    def centre(self) -> tuple[int, int]:
        """Centre of the 3D area for the current window size."""
        vp = self.page.viewport_size
        return 320 + (vp["width"] - 660) // 2, vp["height"] // 2

    def engage_flight(self):
        self.page.mouse.click(*self.centre())
        self.page.wait_for_timeout(300)

    def fly(self, key: str, ms: int):
        self.page.keyboard.down(key)
        self.page.wait_for_timeout(ms)
        self.page.keyboard.up(key)
        self.page.wait_for_timeout(200)

    def look(self, dx: int, dy: int, steps: int = 12):
        x, y = self.centre()
        self.page.mouse.move(x, y)
        self.page.mouse.move(x + dx, y + dy, steps=steps)
        self.page.wait_for_timeout(300)

    def approach(self, ms: int = 650):
        """Fly straight ahead from the current preset (same distance for every tile)."""
        self.engage_flight()
        self.fly("KeyW", ms)
        self.release()

    def release(self):
        # A synthetic Escape does not leave pointer lock in automation; exitPointerLock()
        # is what the browser itself calls when a user presses Esc.
        self.page.keyboard.press("Escape")
        self.page.evaluate("document.exitPointerLock()")
        self.page.wait_for_timeout(400)

    # ── capture -----------------------------------------------------------
    def view(self, name: str) -> Path:
        """The 3D viewport only (between the two sidebars)."""
        path = self.out / f"{name}.png"
        box = self.page.locator('[data-region="viewport"]').bounding_box()
        self.page.screenshot(path=str(path), clip=box)
        print("  ", path.name)
        return path

    def window(self, size: dict):
        self.page.set_viewport_size(size)
        self.page.wait_for_timeout(600)

    def panel(self, name: str, element: str, max_height: int | None = None, scale: int = DEVICE_SCALE) -> Path:
        """An interface panel centred on a white 16:9 canvas."""
        path = self.shot(name, element, max_height)
        img = Image.open(path).convert("RGB")
        h = max(img.height, int(img.width * 9 / 16)) + 40 * scale
        w = int(round(h * 16 / 9))
        canvas = Image.new("RGB", (w, h), "white")
        canvas.paste(img, ((w - img.width) // 2, (h - img.height) // 2))
        canvas.save(path)
        return path

    def shot(self, name: str, element: str | None = None, max_height: int | None = None) -> Path:
        path = self.out / f"{name}.png"
        if element:
            self.page.locator(element).first.screenshot(path=str(path))
        else:
            self.page.screenshot(path=str(path))
        if max_height:  # drop the empty lower part of tall sidebars (max_height in CSS px)
            img = Image.open(path)
            h = max_height * DEVICE_SCALE
            img.crop((0, 0, img.width, min(img.height, h))).save(path)
        print("  ", path.name)
        return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default="http://127.0.0.1:3000/")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "screenshots")
    ap.add_argument("--channel", default="msedge" if os.name == "nt" else "",
                    help="browser channel ('' for bundled Chromium; default: Edge on Windows)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        # bundled Chromium on a machine without a GPU needs ANGLE over EGL for WebGL
        gl = [] if args.channel else ["--use-gl=angle", "--use-angle=gl-egl", "--ignore-gpu-blocklist", "--enable-gpu"]
        browser = p.chromium.launch(channel=args.channel or None, args=gl)
        page = browser.new_page(viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE)
        t = Tour(page, args.base_url, args.out)

        print("[1] full workspace")
        t.window(WINDOW_16_9)
        t.open(modelKey="qwen", projectionType="umap", probeEnabled=False)
        t.preset("Isometric")
        t.pin("market")
        t.shot("fig01_workspace")
        t.window(VIEWPORT)

        # Figure views: viewport only (sidebars cropped), grid planes and their
        # backgrounds off, HUD hidden, and a closer camera than the preset.
        clean = dict(probeEnabled=False, showBottomHud=False, showGridPlanes=False, showPlaneBackground=False)

        print("[2] the five projections of one model (same camera)")
        t.open(modelKey="gemma", projectionType="pca", **clean)
        for algo in ALGO_NAMES:
            t.choose("Projection", algo)
            t.wait_for_data()
            t.preset("Isometric")
            t.approach(APPROACH_MS)
            t.view(f"fig02_{algo}")

        print("[3] the same algorithm across the four models")
        t.open(modelKey="qwen", projectionType="umap", **clean)
        for model in MODEL_NAMES:
            t.choose("Model", model)
            t.wait_for_data()
            t.preset("Isometric")
            t.approach(APPROACH_MS)
            t.view(f"fig03_{model}")

        print("[4] behaviour map, K = 10 and K = 20")
        t.open(modelKey="qwen", projectionType="tsne", **clean)
        t.choose("Colour layer", "heat")
        t.preset("Isometric")
        t.approach(APPROACH_MS)
        t.view("fig04_behaviour_k10")
        t.page.locator("input[aria-label='Neighbourhood K']").fill("20")  # the K slider
        t.page.wait_for_timeout(800)
        t.view("fig05_behaviour_k20")

        print("[5] neighbourhood probing after flying towards a token")
        t.open(modelKey="bloom", projectionType="umap", **{**clean, "probeEnabled": True})
        t.preset("Isometric")
        t.approach(APPROACH_MS)
        t.pin("wanted")  # a verb in the visible cluster; the pin holds while the reticle is empty
        t.view("fig06_probing")

        print("[6] metrics panel")
        # the panel is small on screen: capture it from a 4x-density page so it can
        # span the full text width of the manuscript
        hi = browser.new_page(viewport=VIEWPORT, device_scale_factor=4)
        th = Tour(hi, args.base_url, args.out)
        th.open(modelKey="gpt2", projectionType="isomap")
        # on a white page the card's hard drop shadow reads as a stray border, and the
        # translucent card would let the scene show through
        hi.add_style_tag(content=r"div.absolute.bottom-\[16px\].right-\[16px\]{box-shadow:none !important;background:#ffffff !important}")
        th.panel("fig08_metrics_panel", "[data-region=\"panel\"]", scale=4)
        hi.close()

        print("[7] camera modes")
        t.window(WINDOW_16_9)
        # Front/Top presets must switch themselves to parallel (orthographic)
        # projection and hide only the axis perpendicular to the displayed plane.
        # Start in perspective so this capture also exercises the automatic switch.
        t.open(
            modelKey="qwen", projectionType="pca",
            cameraMode="perspective", showPlaneBackground=False,
        )  # words behind a plane would fade
        for btn, name, preset in [
            ("Front (XY)", "fig11_front", "front"),
            ("Top (XZ)", "fig12_top", "top"),
        ]:
            t.preset(btn)
            t.assert_axis_aligned_preset(preset)
            t.shot(name)

        browser.close()



if __name__ == "__main__":
    main()
