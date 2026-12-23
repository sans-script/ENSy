"""Animated comparison of the projections of one model, for the README.

The animation cycles PCA -> t-SNE (p = 5) -> t-SNE (p = 30) -> UMAP -> Isomap and
back, moving every token smoothly from its place in one projection to its place
in the next while the camera orbits slowly. Each layout is first centred on its
median and given one isotropic scale (90th-percentile radius = 0.85; the viewer
uses the 99th percentile, which lets a few distant points shrink the rest of
the cloud), so shapes are compared at a common size without distortion, and
then rotated or reflected onto the PCA layout by orthogonal Procrustes
(rotation/reflection only, no shearing or per-axis scaling), so that the motion
shows how neighbourhoods are rearranged rather than an arbitrary rotation of the
whole cloud. The numbers on screen are computed on the very layout shown, with
the same code as the paper (ensy/coranking.py, ensy/quality.py); t-SNE and UMAP
values can differ slightly from the canonical CI run (platform dependence, see
the paper).

    python docs/make_projection_gif.py --model qwen --out docs/figures/projections_qwen.gif

Needs the extracted embedding rows (``.cache/embeddings`` after running the app
once, or ``--cache DIR``), cairocffi and ffmpeg.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ensy  # noqa: E402,F401  fixes the BLAS and Numba kernels; must precede numpy

import numpy as np  # noqa: E402

from ensy import coranking, models as M, projection as P, quality as QM  # noqa: E402
from ensy.experiment import CATEGORY_INDEX  # noqa: E402

SEQUENCE = ["pca", "tsne", "tsne_p30", "umap", "isomap"]
NAMES = {"pca": "PCA", "tsne": "t-SNE, perplexity 5", "tsne_p30": "t-SNE, perplexity 30",
         "umap": "UMAP", "isomap": "Isomap", "pca_nc": "PCA, not centred"}
MODEL_NAMES = {"gpt2": "GPT-2", "qwen": "Qwen 2.5 0.5B", "gemma": "Gemma 2B", "olmo": "OLMo 1B", "smollm2": "SmolLM2 360M", "bloom": "BLOOM 560M"}
COLORS = {"content_noun": (0x43, 0x38, 0xCA), "content_verb": (0xA1, 0x62, 0x07), "function_word": (0xBE, 0x18, 0x5D)}
CAT_LABEL = {"content_noun": "noun", "content_verb": "verb", "function_word": "function word"}
FONT = "TeX Gyre Termes"


def sgn(v: float) -> str:
    """Signed value with a typographic minus."""
    return f"{'−' if v < 0 else '+'}{abs(v):.3f}"


def viewer_frame(Y: np.ndarray) -> np.ndarray:
    """Similarity transform: median centre, 90th-percentile radius -> 0.85."""
    Y = Y - np.median(Y, axis=0)
    r = np.percentile(np.linalg.norm(Y, axis=1), 90)
    return 0.85 * Y / (r if r > 0 else 1.0)


def procrustes_rotation(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Orthogonal R minimising ||A R - B|| (rotation or reflection, no scaling)."""
    U, _, Vt = np.linalg.svd(A.T @ B)
    return U @ Vt


def layouts(X: np.ndarray, labels: np.ndarray) -> dict:
    out = {}
    for alg in SEQUENCE:
        Y, diag = P.project(X, alg)
        kept = np.asarray(diag.get("kept", np.arange(len(X))))
        full = np.full((len(X), 3), np.nan)
        full[kept] = Y
        ev = coranking.evaluate(X[kept], Y, (10,), high_metric="cosine")  # as in ensy.experiment
        m = ev["curves"][0]
        q = QM.evaluate(X[kept], Y, labels[kept], (10,))
        out[alg] = {"Y": full, "kept": kept, "M_T": m["trustworthiness"], "M_C": m["continuity"],
                    "B_NX": m["B_NX"], "SNS": q["stress_sn"], "rho": q["distance_spearman"],
                    "DB": q["davies_bouldin"]}
        print(f"  {alg:9s} M_T={m['trustworthiness']:.3f} B_NX={m['B_NX']:+.3f} SNS={q['stress_sn']:.3f}", flush=True)
    ref = viewer_frame(out["pca"]["Y"])
    for alg, d in out.items():
        Y = d["Y"]
        ok = ~np.isnan(Y[:, 0])
        Yf = np.full_like(Y, np.nan)
        Yf[ok] = viewer_frame(Y[ok])
        if alg != "pca":
            Yf[ok] = Yf[ok] @ procrustes_rotation(Yf[ok], ref[ok])
        # points Isomap removed stay where they were in the previous layout
        d["Yv"] = np.where(np.isnan(Yf), ref, Yf)
    return out


LAYOUT_FIELDS = ("M_T", "M_C", "B_NX", "SNS", "rho", "DB")


def cached_layouts(mk: str, ds: dict, labels: np.ndarray, args) -> dict:
    """layouts() for one model, read from / written to --layouts DIR when given.

    Saving lets the projections run on one machine and the drawing on another;
    the canonical numbers are reproduced bit for bit only on some processors
    (docs/AUDIT.md, section 4), and check_against_results() verifies them.
    """
    f = Path(args.layouts) / f"layouts_{mk}.npz" if getattr(args, "layouts", None) else None
    if f is not None and f.exists():
        z = np.load(f)
        return {alg: {"Y": z[f"{alg}_Y"], "kept": z[f"{alg}_kept"], "Yv": z[f"{alg}_Yv"],
                      **{k: float(z[f"{alg}_{k}"]) for k in LAYOUT_FIELDS}} for alg in SEQUENCE}
    L = layouts(M.EmbeddingCache(disk_dir=args.cache).get(mk, ds), labels)
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **{f"{alg}_{k}": np.asarray(L[alg][k]) for alg in SEQUENCE
                       for k in ("Y", "kept", "Yv", *LAYOUT_FIELDS)})
    return L


def check_against_results(mk: str, L: dict, tol: float = 1e-6) -> None:
    """Fail unless the values drawn in the figure equal the paper's tables
    (results/main_*.json, K = 10)."""
    res = sorted((ROOT / "results").glob("main_*.json"))
    if not res:
        return
    cfgs = {(c["model"], c["algorithm"]): c for c in json.loads(res[-1].read_text(encoding="utf-8"))["configs"]}
    bad = []
    for alg in SEQUENCE:
        c = cfgs.get((mk, alg))
        if c is None:
            continue
        k10 = next(x for x in c["curves"] if x["K"] == 10)
        ref = {"M_T": k10["trustworthiness"], "M_C": k10["continuity"], "B_NX": k10["B_NX"]}
        if c.get("quality"):
            ref.update(SNS=c["quality"]["stress_sn"], rho=c["quality"]["distance_spearman"],
                       DB=c["quality"]["davies_bouldin"])
        bad += [f"{mk}/{alg} {k}: figure {L[alg][k]:.6f} vs results {v:.6f}"
                for k, v in ref.items() if abs(L[alg][k] - v) > tol]
    if bad:
        raise SystemExit("figure values differ from the paper's results (different processor? see "
                         "docs/AUDIT.md section 4):\n  " + "\n  ".join(bad))


def ease(t: float) -> float:
    return t * t * (3 - 2 * t)  # smoothstep


def _show_runs(ctx, runs, x, y, size):
    """Draw (text, style) runs: "n" upright, "i" italic, "sub" italic subscript."""
    import cairocffi as cairo

    for text, style in runs:
        slant = cairo.FONT_SLANT_NORMAL if style == "n" else cairo.FONT_SLANT_ITALIC
        ctx.select_font_face(FONT, slant, cairo.FONT_WEIGHT_NORMAL)
        fs, dy = (size * 0.68, size * 0.28) if style == "sub" else (size, 0.0)
        ctx.set_font_size(fs)
        ctx.move_to(x, y + dy)
        ctx.show_text(text)
        x += ctx.text_extents(text)[4] + (size * 0.06 if style == "i" else 0.0)
    ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)


def render_frame(ctx, W, H, P3, alpha_info, words, cats, label_ids, yaw, info, model_name, decorations=True,
                 scale=1.0, zoom=1.0, ortho=False):
    import cairocffi as cairo

    ctx.set_source_rgb(0.988, 0.988, 0.988)
    ctx.paint()
    # orbit camera: yaw around the vertical axis, fixed pitch
    pitch = math.radians(18)
    cy_, sy_ = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    x, y, z = P3[:, 0], P3[:, 1], P3[:, 2]
    xr = cy_ * x + sy_ * z
    zr = -sy_ * x + cy_ * z
    yr = cp * y - sp * zr
    zr2 = sp * y + cp * zr
    dist = 3.6
    if ortho:
        # Static figures: orthographic view (no perspective, so sizes and
        # distances on the page do not depend on depth), constant point size,
        # and a scale that keeps every point inside the panel.
        ok = np.isfinite(xr) & np.isfinite(yr)
        half_w, top, bottom = W * 0.5 - 18, H * 0.55 - (40 + 45 * scale), H * 0.45 - 18
        ext = max(np.abs(xr[ok]).max() / half_w, yr[ok].max() / top, -yr[ok].min() / bottom)
        f = 1.0 / ext
        depth = np.full_like(zr2, 3.0)
        sx = W * 0.5 + f * xr
        syy = H * 0.55 - f * yr
    else:
        f = H * 1.45 * zoom
        depth = dist - zr2
        sx = W * 0.5 + f * xr / depth
        syy = H * 0.55 - f * yr / depth

    # No ground plane: projected coordinates have no floor, and a single plane
    # would suggest a reference that does not exist. Orientation is given by an
    # axis triad instead (see below).
    order = np.argsort(-depth)  # far first
    for i in order:
        r, g, b = COLORS[cats[i]]
        rad = max(2.2, 4.6 * 3.0 / depth[i]) * (1 + 0.45 * (scale - 1))
        ctx.arc(sx[i], syy[i], rad, 0, 2 * math.pi)
        ctx.set_source_rgba(r / 255, g / 255, b / 255, 0.88)
        ctx.fill()

    ctx.select_font_face(FONT, cairo.FONT_SLANT_ITALIC, cairo.FONT_WEIGHT_NORMAL)
    # nearest first, skipping any word whose box overlaps one already placed (as in ENSy)
    placed, boxes = [], []
    for i in sorted(label_ids, key=lambda k: depth[k]):
        size = max(14, 18 * 3.0 / depth[i]) * scale
        ctx.set_font_size(size)
        w = ctx.text_extents(words[i])[4]
        box = (sx[i] + 4, syy[i] - size * 0.55, sx[i] + 8 + w, syy[i] + size * 0.45)
        if any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in boxes):
            continue
        boxes.append(box)
        placed.append((i, size))
    for i, size in sorted(placed, key=lambda t: -depth[t[0]]):
        ctx.set_font_size(size)
        tx, ty = sx[i] + 6, syy[i] + size * 0.32
        ctx.move_to(tx, ty)
        ctx.text_path(words[i])
        ctx.set_source_rgb(1, 1, 1)
        ctx.set_line_width(4 * scale)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        ctx.stroke_preserve()
        r, g, b = COLORS[cats[i]]
        ctx.set_source_rgb(r / 400, g / 400, b / 400)
        ctx.fill()

    # header: the title changes with the configuration, so during a transition it
    # fades out and the next one fades in, with the same alpha as the metrics card
    ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_source_rgba(0.07, 0.07, 0.07, info.get("title_alpha", 1.0))
    ctx.set_font_size(30 * scale)
    ctx.move_to(36, 22 + 30 * scale)
    ctx.show_text(info["title"])
    ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    if model_name:
        ctx.set_font_size(18 * scale)
        ctx.set_source_rgb(0.33, 0.33, 0.33)
        ctx.move_to(36, 50 + 30 * scale)
        ctx.show_text(f"{model_name} · input embeddings · N = {len(words)} word types")

    # metrics card (alpha fades it during transitions)
    if info.get("metrics") and alpha_info > 0:
        rows = info["metrics"]
        x0, y0, w, h = W - 370, 26, 340, 30 + 27 * len(rows)
        ctx.set_source_rgba(1, 1, 1, 0.94 * alpha_info)
        ctx.rectangle(x0, y0, w, h)
        ctx.fill_preserve()
        ctx.set_source_rgba(0.07, 0.07, 0.07, alpha_info)
        ctx.set_line_width(1.2)
        ctx.stroke()
        ctx.set_font_size(17)
        for k, (name, val) in enumerate(rows):
            yy = y0 + 32 + 27 * k
            _show_runs(ctx, name, x0 + 14, yy, 17)
            ctx.set_font_size(17)
            ext = ctx.text_extents(val)
            ctx.move_to(x0 + w - 14 - ext[4], yy)
            ctx.show_text(val)

    # Axis triad (bottom left), rotated with the camera: every layout is aligned
    # onto the PCA layout, so the axes are the first three principal components
    # of that model (for the other algorithms, only the reference of the alignment).
    ox, oy, L = 70 * scale, H - (70 if decorations else 40) * scale, 38 * scale
    for vec, name in (((1, 0, 0), "PC1"), ((0, 1, 0), "PC2"), ((0, 0, 1), "PC3")):
        vx, vy, vz = vec
        txr = cy_ * vx + sy_ * vz
        tzr = -sy_ * vx + cy_ * vz
        tyr = cp * vy - sp * tzr
        ex, ey = ox + L * txr, oy - L * tyr
        ctx.set_source_rgb(0.35, 0.35, 0.35)
        ctx.set_line_width(1.6 * scale)
        ctx.move_to(ox, oy)
        ctx.line_to(ex, ey)
        ctx.stroke()
        ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(14 * scale)
        ctx.move_to(ex + (4 if txr >= 0 else -26) * scale, ey + (4 if tyr <= 0 else -2) * scale)
        ctx.show_text(name)
    if not decorations:
        return
    # legend
    ctx.set_font_size(18)
    lx = 150
    for cat, (r, g, b) in COLORS.items():
        ctx.arc(lx + 7, H - 34, 7, 0, 2 * math.pi)
        ctx.set_source_rgb(r / 255, g / 255, b / 255)
        ctx.fill()
        ctx.set_source_rgb(0.15, 0.15, 0.15)
        ctx.move_to(lx + 20, H - 28)
        ctx.show_text(CAT_LABEL[cat])
        lx += 30 + ctx.text_extents(CAT_LABEL[cat])[4] + 22
    ctx.set_font_size(14)
    ctx.set_source_rgb(0.45, 0.45, 0.45)
    for k, note in enumerate(("One view of a 3D layout, aligned to PCA by orthogonal Procrustes;",
                              "values computed in 3D on the layout shown. ↑ higher is better, ↓ lower is better.")):
        ext = ctx.text_extents(note)
        ctx.move_to(W - 30 - ext[4], H - 46 + 19 * k)
        ctx.show_text(note)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="qwen", choices=list(MODEL_NAMES))
    ap.add_argument("--cache", default=str(ROOT / ".cache" / "embeddings"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--hold", type=float, default=2.2, help="seconds on each projection")
    ap.add_argument("--morph", type=float, default=1.6, help="seconds of each transition")
    ap.add_argument("--labels", type=int, default=7, help="labelled words per category")
    ap.add_argument("--layouts", default=None,
                    help="directory to read/write the computed layouts (layouts_<model>.npz)")
    ap.add_argument("--compute-only", action="store_true",
                    help="with --figures: compute and save the layouts, draw nothing (needs --layouts)")
    ap.add_argument("--figures", action="store_true",
                    help="write static small-multiple PNGs (paper figures) instead of the GIF")
    args = ap.parse_args(argv)
    if args.figures:
        return figures(args)
    W, H = args.width, args.width * 9 // 16
    out = Path(args.out or ROOT / "docs" / "figures" / f"projections_{args.model}.gif")

    ds = json.loads((ROOT / "data" / "dataset.json").read_text(encoding="utf-8"))
    labels = np.array([CATEGORY_INDEX[it["category"]] for it in ds["items"]])
    words = [it["word"] for it in ds["items"]]
    cats = [it["category"] for it in ds["items"]]
    # the most frequent words of each category get a label
    label_ids = []
    for c in COLORS:
        idx = sorted((i for i in range(len(words)) if cats[i] == c), key=lambda i: -ds["items"][i]["frequency"])
        label_ids += idx[: args.labels]

    print(f"projecting {args.model} ...", flush=True)
    L = cached_layouts(args.model, ds, labels, args)
    check_against_results(args.model, L)
    import cairocffi as cairo
    seq = SEQUENCE + [SEQUENCE[0]]
    n_hold, n_morph = int(args.hold * args.fps), int(args.morph * args.fps)
    total = (len(seq) - 1) * (n_hold + n_morph)

    def metrics(alg):
        return _metric_rows(L[alg])

    tmp = Path(tempfile.mkdtemp())
    surface = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    ctx = cairo.Context(surface)
    frame = 0
    for s in range(len(seq) - 1):
        a, b = seq[s], seq[s + 1]
        for k in range(n_hold + n_morph):
            yaw = 2 * math.pi * frame / total * 0.5 - 0.6  # half a turn over the loop
            if k < n_hold:
                P3, title, alpha = L[a]["Yv"], NAMES[a], 1.0
                info = {"title": title, "metrics": metrics(a)}
            else:
                t = ease((k - n_hold + 1) / n_morph)
                P3 = (1 - t) * L[a]["Yv"] + t * L[b]["Yv"]
                alpha = abs(1 - 2 * t)
                nxt = a if t < 0.5 else b
                info = {"title": NAMES[nxt], "metrics": metrics(nxt), "title_alpha": alpha}
            render_frame(ctx, W, H, P3, alpha, words, cats, label_ids, yaw, info, MODEL_NAMES[args.model])
            surface.write_to_png(str(tmp / f"f{frame:05d}.png"))
            frame += 1
    print(f"{frame} frames -> {out}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    pal = tmp / "palette.png"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", str(tmp / "f%05d.png"),
                    "-vf", "palettegen=max_colors=128:stats_mode=full", str(pal)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", str(tmp / "f%05d.png"),
                    "-i", str(pal), "-lavfi", "paletteuse=dither=none:diff_mode=rectangle", "-loop", "0", str(out)],
                   check=True)
    shutil.rmtree(tmp)
    print(f"{out} {out.stat().st_size / 1e6:.1f} MB")


def _metric_rows(d):
    # Labels are runs of (text, style): "n" upright, "i" math italic, "sub" italic
    # subscript, drawn as typeset symbols (no raw TeX such as "M_T" in a figure).
    return [([("Trustworthiness  ", "n"), ("M", "i"), ("T", "sub"), ("(10)  ↑", "n")], f"{d['M_T']:.3f}"),
            ([("Continuity  ", "n"), ("M", "i"), ("C", "sub"), ("(10)  ↑", "n")], f"{d['M_C']:.3f}"),
            ([("Behaviour  ", "n"), ("B", "i"), ("NX", "sub"), ("(10)  +intr./−extr.", "n")], sgn(d["B_NX"])),
            ([("Stress, scale-normalised  ↓", "n")], f"{d['SNS']:.3f}"),
            ([("Distance corr.  ", "n"), ("ρ", "i"), ("D", "sub"), ("  ↑", "n")], sgn(d["rho"])),
            ([("Davies–Bouldin  ↓", "n")], f"{d['DB']:.3f}")]


def _panel_png(L_alg, words, cats, label_ids, title, subtitle, W=1200, yaw=-0.6, scale=1.0, card=True, zoom=1.0,
               ortho=False):
    import cairocffi as cairo
    from PIL import Image

    H = W * 9 // 16
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    ctx = cairo.Context(surf)
    render_frame(ctx, W, H, L_alg["Yv"], 1.0, words, cats, label_ids, yaw,
                 {"title": title, "metrics": _metric_rows(L_alg) if card else None}, subtitle,
                 decorations=False, scale=scale, zoom=zoom, ortho=ortho)
    buf = surf.get_data()
    return Image.frombuffer("RGBA", (W, H), bytes(buf), "raw", "BGRA", 0, 1).convert("RGB")


def _legend_png(W, H, lines):
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (W, H), (252, 252, 252))
    d = ImageDraw.Draw(img)
    base = "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-regular.otf"
    try:
        font, small = ImageFont.truetype(base, 40), ImageFont.truetype(base, 30)
    except OSError:
        font = small = ImageFont.load_default()
    y = H // 2 - 150
    for cat, rgb in COLORS.items():
        d.ellipse((120, y + 8, 152, y + 40), fill=rgb)
        d.text((175, y), CAT_LABEL[cat], fill=(30, 30, 30), font=font)
        y += 64
    y += 30
    for line in lines:
        d.text((120, y), line, fill=(90, 90, 90), font=small)
        y += 42
    return img


def _grid(images, cols, out, gap=6):
    from PIL import Image

    w, h = images[0].size
    rows = math.ceil(len(images) / cols)
    canvas = Image.new("RGB", (cols * w + (cols + 1) * gap, rows * h + (rows + 1) * gap), (205, 205, 205))
    for k, im in enumerate(images):
        canvas.paste(im, (gap + (k % cols) * (w + gap), gap + (k // cols) * (h + gap)))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, optimize=False)
    print(f"{out} {canvas.size[0]}x{canvas.size[1]}")


def figures(args):
    """Paper figures: the five projections of one model (2 x 3 grid with a legend
    cell) and UMAP across the six models (decoders in the first row, encoders in
    the second), same alignment as the GIF."""
    ds = json.loads((ROOT / "data" / "dataset.json").read_text(encoding="utf-8"))
    labels = np.array([CATEGORY_INDEX[it["category"]] for it in ds["items"]])
    words = [it["word"] for it in ds["items"]]
    cats = [it["category"] for it in ds["items"]]
    label_ids = []
    for c in COLORS:
        idx = sorted((i for i in range(len(words)) if cats[i] == c), key=lambda i: -ds["items"][i]["frequency"])
        label_ids += idx[: args.labels]
    note = ["Orthographic view; median-centred, one isotropic scale,",
            "rotated or reflected onto the PCA layout (Procrustes).",
            "Values computed on the layout shown (K = 10)."]
    per_model = {}
    for mk in MODEL_NAMES:
        print(f"projecting {mk} ...", flush=True)
        per_model[mk] = cached_layouts(mk, ds, labels, args)
        check_against_results(mk, per_model[mk])
    if args.compute_only:
        return
    import cairocffi  # noqa: F401  only the drawing needs it
    out_dir = Path(args.out) if args.out else ROOT / "docs" / "figures"
    for mk, L in per_model.items():
        # screen version (README): 3 columns, metrics card in each panel
        panels = [_panel_png(L[a], words, cats, label_ids, NAMES[a], MODEL_NAMES[mk], ortho=True) for a in SEQUENCE]
        panels.append(_legend_png(*panels[0].size, note))
        _grid(panels, 3, out_dir / f"projections_{mk}.png")
        # print version (paper): 2 columns, type and dots twice as large, values in the tables
        panels = [_panel_png(L[a], words, cats, label_ids, NAMES[a], None, scale=2.0, card=False, ortho=True) for a in SEQUENCE]
        panels.append(_legend_png(*panels[0].size, note[:2]))  # no values drawn: they are in the tables
        _grid(panels, 2, out_dir / f"projections_{mk}_print.png")
    panels = [_panel_png(per_model[mk]["umap"], words, cats, label_ids, MODEL_NAMES[mk], "UMAP", ortho=True)
              for mk in MODEL_NAMES]
    _grid(panels, 3, out_dir / "umap_models.png")
    panels = [_panel_png(per_model[mk]["umap"], words, cats, label_ids, MODEL_NAMES[mk], None, scale=2.0, card=False, ortho=True)
              for mk in MODEL_NAMES]
    _grid(panels, 3, out_dir / "umap_models_print.png")


if __name__ == "__main__":
    main()
