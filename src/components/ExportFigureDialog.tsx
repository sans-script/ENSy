import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { GIFEncoder, applyPalette, quantize } from 'gifenc';
import { IconClose } from './icons';
import type { FigureExporter } from './SpaceVisualizer';
import { HEAT_STEPS } from './SpaceVisualizer';
import { ColorLayer, SemanticSpace } from '../types';

/**
 * Export the projection on screen as a figure. Everything is adjustable: the figure's
 * size in pixels, the margins around the plot, the background and the font; the
 * title, caption and legend (text, size, weight, alignment, colour, which legend
 * entries) and where they sit, by dragging them in the preview. The plot is the view
 * as it is (scene, words, axis labels; never the HUD), rendered again at the plot's
 * own size. Formats: PNG, JPEG, WebP, PDF, and an animated GIF of one full turn about
 * the vertical axis through the origin.
 */

type Format = 'png' | 'jpeg' | 'webp' | 'pdf' | 'gif';
type Align = 'left' | 'center' | 'right';

interface TextEl { show: boolean; text: string; size: number; bold: boolean; italic: boolean; color: string; align: Align; x: number; y: number }
interface LegendEntry { color: string; label: string; show: boolean }
interface LegendEl { show: boolean; title: string; size: number; border: boolean; x: number; y: number; entries: LegendEntry[] }
interface Layout {
  width: number; height: number;
  margin: { top: number; right: number; bottom: number; left: number };
  background: string; // CSS colour or 'transparent'
  font: string;
  detail: number; // device px per CSS px when the scene is rendered: larger = smaller words and dots
  title: TextEl; caption: TextEl; legend: LegendEl;
}
type Box = { x0: number; y0: number; x1: number; y1: number };
type Hit = 'title' | 'caption' | 'legend';

const FONTS: Record<string, string> = {
  'Times New Roman': '"Times New Roman", Times, serif',
  Georgia: 'Georgia, serif',
  Arial: 'Arial, Helvetica, sans-serif',
  'Courier New': '"Courier New", monospace',
};
const CATEGORY_LABELS: Record<string, string> = {
  content_noun: 'content noun',
  content_verb: 'content verb',
  function_word: 'function word',
};
const SIZES: [string, number, number][] = [
  ['1600 × 1200 (4:3)', 1600, 1200],
  ['1920 × 1080 (16:9)', 1920, 1080],
  ['2048 × 2048 (square)', 2048, 2048],
  ['3000 × 2000 (3:2)', 3000, 2000],
  ['1200 × 1600 (portrait)', 1200, 1600],
];

const fontOf = (t: { size: number; bold?: boolean; italic?: boolean }, family: string, k: number) =>
  `${t.italic ? 'italic ' : ''}${t.bold ? 'bold ' : ''}${t.size * k}px ${FONTS[family] ?? family}`;

function wrap(ctx: CanvasRenderingContext2D, text: string, width: number): string[] {
  const lines: string[] = [];
  for (const para of text.split('\n')) {
    let line = '';
    for (const word of para.split(/\s+/)) {
      const t = line ? `${line} ${word}` : word;
      if (line && ctx.measureText(t).width > width) { lines.push(line); line = word; } else line = t;
    }
    lines.push(line);
  }
  return lines;
}

/** Draws the figure at `k` times the layout's pixel size; returns the element boxes in
 *  layout px (for dragging in the preview). */
function compose(scene: HTMLCanvasElement | null, L: Layout, k: number): { canvas: HTMLCanvasElement; boxes: Record<Hit, Box | null> } {
  const c = document.createElement('canvas');
  c.width = Math.round(L.width * k);
  c.height = Math.round(L.height * k);
  const ctx = c.getContext('2d')!;
  if (L.background !== 'transparent') {
    ctx.fillStyle = L.background;
    ctx.fillRect(0, 0, c.width, c.height);
  }
  const m = L.margin;
  const pw = L.width - m.left - m.right, ph = L.height - m.top - m.bottom;
  if (scene && pw > 0 && ph > 0) ctx.drawImage(scene, m.left * k, m.top * k, pw * k, ph * k);

  const boxes: Record<Hit, Box | null> = { title: null, caption: null, legend: null };
  ctx.textBaseline = 'middle';

  const drawText = (t: TextEl, key: Hit) => {
    if (!t.show || !t.text.trim()) return;
    ctx.font = fontOf(t, L.font, k);
    ctx.fillStyle = t.color;
    ctx.textAlign = t.align;
    const maxW = Math.max(40, L.width - 2 * Math.max(8, Math.min(m.left, m.right)));
    const lines = wrap(ctx, t.text.trim(), maxW * k);
    const lh = t.size * 1.3;
    const w = Math.max(...lines.map((l) => ctx.measureText(l).width)) / k;
    lines.forEach((l, i) => ctx.fillText(l, t.x * k, (t.y + i * lh) * k));
    const x0 = t.align === 'left' ? t.x : t.align === 'right' ? t.x - w : t.x - w / 2;
    boxes[key] = { x0, y0: t.y - lh / 2, x1: x0 + w, y1: t.y + (lines.length - 0.5) * lh };
  };
  drawText(L.title, 'title');
  drawText(L.caption, 'caption');

  const lg = L.legend;
  const entries = lg.entries.filter((e) => e.show);
  if (lg.show && entries.length) {
    const s = lg.size;
    const pad = s * 0.8, row = s * 1.45, dot = s * 0.38;
    ctx.font = fontOf({ size: s }, L.font, k);
    const itemW = Math.max(...entries.map((e) => ctx.measureText(e.label).width)) / k + dot * 2 + s * 0.6;
    ctx.font = fontOf({ size: s, bold: true }, L.font, k);
    const titleW = lg.title.trim() ? ctx.measureText(lg.title.trim()).width / k : 0;
    const w = Math.max(itemW, titleW) + 2 * pad;
    const h = (lg.title.trim() ? row : 0) + entries.length * row + 2 * pad - (row - s);
    const x = lg.x, y = lg.y;
    if (lg.border) {
      ctx.fillStyle = 'rgba(255,255,255,0.92)';
      ctx.fillRect(x * k, y * k, w * k, h * k);
      ctx.strokeStyle = '#111111';
      ctx.lineWidth = Math.max(1, s / 13) * k;
      ctx.strokeRect(x * k, y * k, w * k, h * k);
    }
    ctx.textAlign = 'left';
    let yy = y + pad + s / 2;
    if (lg.title.trim()) {
      ctx.fillStyle = '#111111';
      ctx.font = fontOf({ size: s, bold: true }, L.font, k);
      ctx.fillText(lg.title.trim(), (x + pad) * k, yy * k);
      yy += row;
    }
    ctx.font = fontOf({ size: s }, L.font, k);
    for (const e of entries) {
      ctx.fillStyle = e.color;
      ctx.beginPath();
      ctx.arc((x + pad + dot) * k, yy * k, dot * k, 0, 2 * Math.PI);
      ctx.fill();
      ctx.fillStyle = '#111111';
      ctx.fillText(e.label, (x + pad + dot * 2 + s * 0.6) * k, yy * k);
      yy += row;
    }
    boxes.legend = { x0: x, y0: y, x1: x + w, y1: y + h };
  }
  return { canvas: c, boxes };
}

/** A one-page PDF holding the figure as a JPEG; the page measures the figure at 96 px per inch. */
function pdfFromCanvas(c: HTMLCanvasElement): Blob {
  const b64 = c.toDataURL('image/jpeg', 0.95).split(',')[1];
  const jpg = Uint8Array.from(atob(b64), (ch) => ch.charCodeAt(0));
  const wPt = c.width * 0.75, hPt = c.height * 0.75;
  const enc = new TextEncoder();
  const parts: Uint8Array[] = [];
  const offsets: number[] = [];
  let len = 0;
  const push = (x: string | Uint8Array) => { const u = typeof x === 'string' ? enc.encode(x) : x; parts.push(u); len += u.length; };
  const obj = (n: number, body: string) => { offsets[n] = len; push(`${n} 0 obj\n${body}\nendobj\n`); };
  push('%PDF-1.4\n');
  obj(1, '<< /Type /Catalog /Pages 2 0 R >>');
  obj(2, '<< /Type /Pages /Kids [3 0 R] /Count 1 >>');
  obj(3, `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${wPt.toFixed(2)} ${hPt.toFixed(2)}] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>`);
  offsets[4] = len;
  push(`4 0 obj\n<< /Type /XObject /Subtype /Image /Width ${c.width} /Height ${c.height} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${jpg.length} >>\nstream\n`);
  push(jpg);
  push('\nendstream\nendobj\n');
  const content = `q ${wPt.toFixed(2)} 0 0 ${hPt.toFixed(2)} 0 0 cm /Im0 Do Q`;
  obj(5, `<< /Length ${content.length} >>\nstream\n${content}\nendstream`);
  const xref = len;
  push(`xref\n0 6\n0000000000 65535 f \n${[1, 2, 3, 4, 5].map((n) => `${String(offsets[n]).padStart(10, '0')} 00000 n \n`).join('')}`);
  push(`trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`);
  return new Blob(parts, { type: 'application/pdf' });
}

const toBlob = (c: HTMLCanvasElement, type: string, q?: number) =>
  new Promise<Blob>((res, rej) => c.toBlob((b) => (b ? res(b) : rej(new Error('encoding failed'))), type, q));

function download(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

/** Default positions for a figure of this size and these margins. */
function place(L: Layout): Layout {
  const m = L.margin;
  return {
    ...L,
    title: { ...L.title, align: 'center', x: L.width / 2, y: Math.max(L.title.size, m.top / 2) },
    caption: { ...L.caption, align: 'left', x: m.left + 8, y: L.height - Math.max(L.caption.size, m.bottom / 2) },
    legend: { ...L.legend, x: L.width - m.right - 20 - L.legend.size * 12, y: m.top + 20 },
  };
}

// One grid for every control: a fixed label column and a control column, the same
// height for every field and button, equal-width segments in every button group.
const H = 'h-[28px]';
const FIELD = `${H} w-full min-w-0 border border-[#111111] rounded-[3px] bg-white text-[12px] px-2`;
const NUMF = `${FIELD} font-times-numbers text-center`;
const SEG_BTN = `${H} min-w-0 flex items-center justify-center optical-center border border-[#111111] rounded-[3px] text-[12px] px-1`;
const segCls = (active: boolean) => `${SEG_BTN} ${active ? 'bg-black text-white' : 'bg-white hover:bg-[#f2f2f2]'}`;
const SWATCH = `${H} w-full p-0 border border-[#111111] rounded-[3px] bg-white cursor-pointer`;

function Num({ value, onChange, min = 0, max = 10000, step = 1, label }: { value: number; onChange: (v: number) => void; min?: number; max?: number; step?: number; label: string }) {
  return (
    <input type="number" className={NUMF} value={value} min={min} max={max} step={step} aria-label={label} title={label}
      onChange={(e) => { const v = parseFloat(e.target.value); if (Number.isFinite(v)) onChange(Math.min(max, Math.max(min, v))); }} />
  );
}

/** A row of the controls grid: label on the left, control on the right. */
function Row({ label, title, children }: { label: React.ReactNode; title?: string; children: React.ReactNode }) {
  return (
    <>
      <span className="text-[11px] text-[#333] self-center min-w-0" title={title}>{label}</span>
      <div className="min-w-0">{children}</div>
    </>
  );
}

/** Equal-width button group. */
function Seg<T extends string | number>({ options, value, onChange, render }: {
  options: readonly T[]; value: T | null; onChange: (v: T) => void; render?: (v: T) => React.ReactNode;
}) {
  return (
    <div className="grid gap-1" style={{ gridTemplateColumns: `repeat(${options.length}, minmax(0, 1fr))` }}>
      {options.map((o) => (
        <button key={String(o)} type="button" className={segCls(value === o)} aria-pressed={value === o} onClick={() => onChange(o)}>
          <span className="cap-box">{render ? render(o) : String(o)}</span>
        </button>
      ))}
    </div>
  );
}

/** Two equal fields with a small caption each (x and y, width and height, ...). */
function Pair({ children }: { children: React.ReactNode }) {
  return <div className="grid grid-cols-2 gap-1">{children}</div>;
}

/** Section of the controls: a ruled heading (with an optional switch) and its grid. */
function Section({ title, on, onToggle, children }: { title: string; on?: boolean; onToggle?: (v: boolean) => void; children?: React.ReactNode }) {
  return (
    <section className="flex flex-col gap-2">
      <label className="flex items-center gap-2 border-b border-[#111111] pb-1">
        {onToggle && <input type="checkbox" checked={!!on} onChange={(e) => onToggle(e.target.checked)} />}
        <span className="font-bold uppercase tracking-[0.5px] text-[11px]">{title}</span>
      </label>
      {(on ?? true) && children && <div className="grid grid-cols-[84px_minmax(0,1fr)] gap-x-2 gap-y-1.5">{children}</div>}
    </section>
  );
}

function TextControls({ t, onChange, name }: { t: TextEl; onChange: (p: Partial<TextEl>) => void; name: string }) {
  return (
    <Section title={name} on={t.show} onToggle={(v) => onChange({ show: v })}>
      <Row label="Text">
        <textarea className={`${FIELD} h-[48px] py-1 resize-y block`} value={t.text} onChange={(e) => onChange({ text: e.target.value })} aria-label={`${name} text`} />
      </Row>
      <Row label="Size, style">
        <div className="grid grid-cols-4 gap-1">
          <Num value={t.size} min={6} max={200} onChange={(v) => onChange({ size: v })} label={`${name} font size (px)`} />
          <button type="button" className={segCls(t.bold)} onClick={() => onChange({ bold: !t.bold })} aria-pressed={t.bold} title="Bold"><span className="cap-box font-bold">B</span></button>
          <button type="button" className={segCls(t.italic)} onClick={() => onChange({ italic: !t.italic })} aria-pressed={t.italic} title="Italic"><span className="cap-box italic">I</span></button>
          <input type="color" value={t.color} onChange={(e) => onChange({ color: e.target.value })} aria-label={`${name} colour`} title="Colour" className={SWATCH} />
        </div>
      </Row>
      <Row label="Alignment">
        <Seg<Align> options={['left', 'center', 'right']} value={t.align} onChange={(a) => onChange({ align: a })}
          render={(a) => a[0].toUpperCase() + a.slice(1)} />
      </Row>
      <Row label="Position x, y" title="Anchor of the text in figure pixels; or drag it in the preview">
        <Pair>
          <Num value={Math.round(t.x)} onChange={(v) => onChange({ x: v })} label={`${name} x (px)`} min={-5000} />
          <Num value={Math.round(t.y)} onChange={(v) => onChange({ y: v })} label={`${name} y (px)`} min={-5000} />
        </Pair>
      </Row>
    </Section>
  );
}

interface Props {
  exporter: FigureExporter | null;
  space: SemanticSpace | null;
  colorLayer: ColorLayer;
  metricK: number;
  defaultTitle: string;
  fileStem: string;
  onClose: () => void;
}

export const ExportFigureDialog: React.FC<Props> = ({ exporter, space, colorLayer, metricK, defaultTitle, fileStem, onClose }) => {
  const entries = useMemo<LegendEntry[]>(() => (
    colorLayer === 'heat'
      ? HEAT_STEPS.map((h) => ({ color: h.color, label: h.label, show: true }))
      : Object.entries(space?.meta?.category_colors ?? {}).map(([cat, color]) => ({ color, label: CATEGORY_LABELS[cat] ?? cat, show: true }))
  ), [colorLayer, space]);
  const n = space?.meta?.total_tokens ?? space?.nodes.length ?? 0;

  const [L, setL] = useState<Layout>(() => place({
    width: 1600, height: 1200,
    margin: { top: 80, right: 24, bottom: 70, left: 24 },
    background: '#ffffff',
    font: 'Times New Roman',
    detail: 2,
    title: { show: true, text: defaultTitle, size: 36, bold: true, italic: false, color: '#111111', align: 'center', x: 0, y: 0 },
    caption: {
      show: true, size: 22, bold: false, italic: false, color: '#111111', align: 'left', x: 0, y: 0,
      text: `${n} words; colour: ${colorLayer === 'heat' ? `behaviour B_NX,i(K = ${metricK}), extrusive (blue) to intrusive (red)` : 'reference partition'}.`,
    },
    legend: { show: true, title: colorLayer === 'heat' ? `B_NX,i (K = ${metricK})` : 'Reference partition', size: 22, border: true, x: 0, y: 0, entries },
  }));
  const [format, setFormat] = useState<Format>('png');
  const [gifFrames, setGifFrames] = useState(48);
  const [gifSeconds, setGifSeconds] = useState(6);
  const [gifWidth, setGifWidth] = useState(800);
  const [name, setName] = useState(fileStem);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // the plot: rendered again whenever its size or detail changes
  const pw = Math.max(16, L.width - L.margin.left - L.margin.right);
  const ph = Math.max(16, L.height - L.margin.top - L.margin.bottom);
  const [scene, setScene] = useState<HTMLCanvasElement | null>(null);
  useEffect(() => {
    if (!exporter) return;
    const id = window.setTimeout(() => setScene(exporter.capture(L.detail, pw / L.detail, ph / L.detail)), 120);
    return () => window.clearTimeout(id);
  }, [exporter, pw, ph, L.detail]);

  // preview
  const previewRef = useRef<HTMLCanvasElement>(null);
  const boxesRef = useRef<Record<Hit, Box | null>>({ title: null, caption: null, legend: null });
  useEffect(() => {
    const pv = previewRef.current;
    if (!pv) return;
    const k = Math.min(1, 1100 / L.width);
    const { canvas, boxes } = compose(scene, L, k);
    boxesRef.current = boxes;
    pv.width = canvas.width;
    pv.height = canvas.height;
    const ctx = pv.getContext('2d')!;
    ctx.clearRect(0, 0, pv.width, pv.height);
    ctx.drawImage(canvas, 0, 0);
    // margins of the plot, as a guide (not exported)
    ctx.strokeStyle = 'rgba(0,114,178,0.5)';
    ctx.setLineDash([4, 4]);
    ctx.strokeRect(L.margin.left * k + 0.5, L.margin.top * k + 0.5, pw * k - 1, ph * k - 1);
  }, [scene, L, pw, ph]);

  // dragging the title, caption and legend in the preview
  const drag = useRef<{ hit: Hit; dx: number; dy: number } | null>(null);
  const toLayout = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    return { x: ((e.clientX - r.left) / r.width) * L.width, y: ((e.clientY - r.top) / r.height) * L.height };
  };
  const hitAt = (x: number, y: number): Hit | null => {
    for (const h of ['legend', 'title', 'caption'] as Hit[]) {
      const b = boxesRef.current[h];
      if (b && x >= b.x0 - 6 && x <= b.x1 + 6 && y >= b.y0 - 6 && y <= b.y1 + 6) return h;
    }
    return null;
  };
  const onDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const p = toLayout(e);
    const hit = hitAt(p.x, p.y);
    if (!hit) return;
    const el = hit === 'legend' ? L.legend : L[hit];
    drag.current = { hit, dx: p.x - el.x, dy: p.y - el.y };
    e.currentTarget.setPointerCapture(e.pointerId);
  };
  const onMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const p = toLayout(e);
    if (!drag.current) {
      e.currentTarget.style.cursor = hitAt(p.x, p.y) ? 'move' : 'default';
      return;
    }
    const { hit, dx, dy } = drag.current;
    let x = Math.round(p.x - dx), y = Math.round(p.y - dy);
    // snap a centred text to the figure's vertical centre line
    if (hit !== 'legend' && L[hit].align === 'center' && Math.abs(x - L.width / 2) < L.width * 0.01) x = Math.round(L.width / 2);
    setL((prev) => (hit === 'legend' ? { ...prev, legend: { ...prev.legend, x, y } } : { ...prev, [hit]: { ...prev[hit], x, y } }));
  };
  const onUp = () => { drag.current = null; };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape' && !busy) onClose(); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose, busy]);

  // a new size keeps every element at the same relative place
  const resize = useCallback((w: number, h: number) => setL((p) => {
    const fx = w / p.width, fy = h / p.height;
    return {
      ...p, width: w, height: h,
      title: { ...p.title, x: p.title.x * fx, y: p.title.y * fy },
      caption: { ...p.caption, x: p.caption.x * fx, y: p.caption.y * fy },
      legend: { ...p.legend, x: p.legend.x * fx, y: p.legend.y * fy },
    };
  }), []);
  const setText = (key: 'title' | 'caption') => (patch: Partial<TextEl>) => setL((p) => ({ ...p, [key]: { ...p[key], ...patch } }));
  const setLegend = (patch: Partial<LegendEl>) => setL((p) => ({ ...p, legend: { ...p.legend, ...patch } }));
  const setEntry = (i: number, patch: Partial<LegendEntry>) =>
    setL((p) => ({ ...p, legend: { ...p.legend, entries: p.legend.entries.map((e, j) => (j === i ? { ...e, ...patch } : e)) } }));
  const setMargin = (k: keyof Layout['margin'], v: number) => setL((p) => ({ ...p, margin: { ...p.margin, [k]: v } }));
  const transparentOk = format === 'png' || format === 'webp';

  const run = async () => {
    if (!exporter) return;
    setError(null);
    const file = (name.trim() || fileStem).replace(/[^\w.-]+/g, '_');
    const Lx = { ...L, background: L.background === 'transparent' && !transparentOk ? '#ffffff' : L.background };
    try {
      if (format === 'gif') {
        const k = Math.min(1, gifWidth / Lx.width);
        const gif = GIFEncoder();
        const delay = Math.round((gifSeconds * 1000) / gifFrames);
        const bg = { ...Lx, background: Lx.background === 'transparent' ? '#ffffff' : Lx.background };
        await exporter.captureTurn(gifFrames, Lx.detail * k, async (frame, i) => {
          setBusy(`Rendering frame ${i + 1} of ${gifFrames}...`);
          const fig = compose(frame, bg, k).canvas;
          const data = fig.getContext('2d')!.getImageData(0, 0, fig.width, fig.height).data;
          const palette = quantize(data, 256);
          gif.writeFrame(applyPalette(data, palette), fig.width, fig.height, { palette, delay });
          await new Promise((r) => setTimeout(r, 0)); // let the progress text paint
        }, pw / Lx.detail, ph / Lx.detail);
        gif.finish();
        download(new Blob([gif.bytes()], { type: 'image/gif' }), `${file}.gif`);
      } else {
        setBusy('Rendering...');
        await new Promise((r) => setTimeout(r, 0));
        const fig = compose(exporter.capture(Lx.detail, pw / Lx.detail, ph / Lx.detail), Lx, 1).canvas;
        const blob = format === 'pdf' ? pdfFromCanvas(fig) : await toBlob(fig, `image/${format}`, format === 'png' ? undefined : 0.95);
        download(blob, `${file}.${format === 'jpeg' ? 'jpg' : format}`);
      }
      onClose();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  const preset = SIZES.find(([, w, h]) => w === L.width && h === L.height)?.[0] ?? 'custom';

  return (
    <div className="fixed inset-0 z-[100] bg-black/20 flex items-center justify-center" onClick={() => !busy && onClose()}>
      <div
        role="dialog"
        aria-label="Export figure"
        className="w-[1180px] max-w-[97vw] h-[92vh] flex flex-col bg-white border border-[#111111] rounded-[4px] shadow-[3px_3px_0px_rgba(0,0,0,1)] p-4 font-sans text-[#111111]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex justify-between items-center border-b border-[#111111] pb-1.5 mb-3 shrink-0">
          <span className="font-bold uppercase tracking-wide text-[12px] optical-center"><span className="cap-box">Export figure</span></span>
          <button type="button" onClick={onClose} disabled={!!busy} aria-label="Close" title="Close (Esc)"
            className="w-[22px] h-[22px] shrink-0 flex items-center justify-center rounded-full text-[#444] hover:bg-[#eeeeee] hover:text-black">
            <IconClose size={12} />
          </button>
        </div>

        <div className="flex gap-4 flex-1 min-h-0">
          <div className="flex-1 min-w-0 flex flex-col gap-1.5">
            <div className="flex-1 min-h-0 flex items-center justify-center rounded-[3px] p-2"
              style={{ background: 'repeating-conic-gradient(#eeeeee 0% 25%, #f8f8f8 0% 50%) 50% / 16px 16px' }}>
              <canvas ref={previewRef} onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={onUp}
                aria-label="Preview of the figure" className="max-w-full max-h-full shadow-[0_0_0_1px_#cccccc]" style={{ objectFit: 'contain' }} />
            </div>
            <div className="text-[11px] text-[#555] shrink-0">
              Drag the title, caption and legend in the preview to move them. The dashed line marks the plot (not exported). {L.width} × {L.height} px.
            </div>
          </div>

          <div className="w-[344px] shrink-0 flex flex-col min-h-0 text-[12px]">
            <div className="flex-1 min-h-0 overflow-y-auto pr-2 flex flex-col gap-4">
              <Section title="Figure">
                <Row label="Size">
                  <select className={FIELD} value={preset} aria-label="Size preset"
                    onChange={(e) => { const sz = SIZES.find(([l]) => l === e.target.value); if (sz) resize(sz[1], sz[2]); }}>
                    {SIZES.map(([l]) => <option key={l} value={l}>{l}</option>)}
                    <option value="custom">Custom</option>
                  </select>
                </Row>
                <Row label="Width, height" title="Pixels">
                  <Pair>
                    <Num value={L.width} min={200} max={8000} onChange={(v) => resize(v, L.height)} label="Width (px)" />
                    <Num value={L.height} min={200} max={8000} onChange={(v) => resize(L.width, v)} label="Height (px)" />
                  </Pair>
                </Row>
                <Row label="Margins" title="Top, right, bottom, left (px)">
                  <div className="grid grid-cols-4 gap-1">
                    {(['top', 'right', 'bottom', 'left'] as const).map((k) => (
                      <Num key={k} value={L.margin[k]} min={0} max={2000} onChange={(v) => setMargin(k, v)} label={`Margin ${k} (px)`} />
                    ))}
                  </div>
                </Row>
                <Row label="Scene detail" title="How finely the scene is drawn: higher gives smaller words and dots relative to the figure">
                  <Seg<number> options={[1, 1.5, 2, 3, 4]} value={L.detail} onChange={(v) => setL((p) => ({ ...p, detail: v }))} render={(v) => `${v}×`} />
                </Row>
                <Row label="Background">
                  <div className="grid grid-cols-3 gap-1">
                    <button type="button" className={segCls(L.background === '#ffffff')} onClick={() => setL((p) => ({ ...p, background: '#ffffff' }))}><span className="cap-box">White</span></button>
                    <button type="button" className={segCls(L.background === 'transparent')} disabled={!transparentOk}
                      title={transparentOk ? 'Transparent (PNG, WebP)' : 'Only PNG and WebP can be transparent'}
                      onClick={() => setL((p) => ({ ...p, background: 'transparent' }))}><span className="cap-box">None</span></button>
                    <input type="color" aria-label="Background colour" title="Background colour" className={SWATCH}
                      value={L.background === 'transparent' ? '#ffffff' : L.background} onChange={(e) => setL((p) => ({ ...p, background: e.target.value }))} />
                  </div>
                </Row>
                <Row label="Font">
                  <select className={FIELD} value={L.font} onChange={(e) => setL((p) => ({ ...p, font: e.target.value }))} aria-label="Font">
                    {Object.keys(FONTS).map((f) => <option key={f} value={f}>{f}</option>)}
                  </select>
                </Row>
                <Row label="Positions">
                  <button type="button" className={`${segCls(false)} w-full`} onClick={() => setL((p) => place(p))}><span className="cap-box">Reset</span></button>
                </Row>
              </Section>

              <TextControls name="Title" t={L.title} onChange={setText('title')} />
              <TextControls name="Caption" t={L.caption} onChange={setText('caption')} />

              <Section title="Legend" on={L.legend.show} onToggle={(v) => setLegend({ show: v })}>
                <Row label="Title">
                  <input className={FIELD} value={L.legend.title} onChange={(e) => setLegend({ title: e.target.value })} placeholder="(none)" aria-label="Legend title" />
                </Row>
                {L.legend.entries.map((e, i) => (
                  <Row key={i} title="Show this entry" label={
                    <span className="flex items-center gap-2">
                      <input type="checkbox" checked={e.show} onChange={(ev) => setEntry(i, { show: ev.target.checked })} aria-label={`Show ${e.label}`} />
                      <span className="w-3 h-3 rounded-full shrink-0" style={{ background: e.color }} />
                    </span>
                  }>
                    <input className={FIELD} value={e.label} onChange={(ev) => setEntry(i, { label: ev.target.value })} aria-label="Legend entry" />
                  </Row>
                ))}
                <Row label="Size, box">
                  <Pair>
                    <Num value={L.legend.size} min={6} max={200} onChange={(v) => setLegend({ size: v })} label="Legend font size (px)" />
                    <button type="button" className={segCls(L.legend.border)} aria-pressed={L.legend.border} onClick={() => setLegend({ border: !L.legend.border })}>
                      <span className="cap-box">Box</span>
                    </button>
                  </Pair>
                </Row>
                <Row label="Position x, y" title="Top-left corner in figure pixels; or drag it in the preview">
                  <Pair>
                    <Num value={Math.round(L.legend.x)} min={-5000} onChange={(v) => setLegend({ x: v })} label="Legend x (px)" />
                    <Num value={Math.round(L.legend.y)} min={-5000} onChange={(v) => setLegend({ y: v })} label="Legend y (px)" />
                  </Pair>
                </Row>
              </Section>

              <Section title="File">
                <Row label="Format">
                  <Seg<Format> options={['png', 'jpeg', 'webp', 'pdf', 'gif']} value={format} onChange={setFormat} render={(f) => f.toUpperCase()} />
                </Row>
                {format === 'gif' && (
                  <>
                    <Row label="Frames" title="One full turn about the vertical axis through the origin">
                      <Seg<number> options={[24, 48, 72]} value={gifFrames} onChange={setGifFrames} />
                    </Row>
                    <Row label="Seconds">
                      <Seg<number> options={[4, 6, 10]} value={gifSeconds} onChange={setGifSeconds} />
                    </Row>
                    <Row label="Width" title="The figure is scaled down to this width (px)">
                      <Num value={gifWidth} min={200} max={2000} onChange={setGifWidth} label="GIF width (px)" />
                    </Row>
                  </>
                )}
                <Row label="Name">
                  <input className={FIELD} value={name} onChange={(e) => setName(e.target.value)} aria-label="File name" />
                </Row>
              </Section>
            </div>

            <div className="shrink-0 pt-3 mt-1 border-t border-[#111111] flex flex-col gap-1.5 pr-2">
              {error && <div className="text-red-700 text-[11px]">{error}</div>}
              <button type="button" onClick={run} disabled={!exporter || !!busy}
                className="h-[34px] w-full flex items-center justify-center optical-center border border-[#111111] rounded-[3px] bg-black text-white font-bold uppercase tracking-wider text-[11px] disabled:opacity-50">
                <span className="cap-box">{busy ?? `Export ${format.toUpperCase()}`}</span>
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
