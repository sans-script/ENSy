import React, { useEffect, useMemo, useRef, useState } from 'react';
import { GIFEncoder, applyPalette, quantize } from 'gifenc';
import { IconClose } from './icons';
import type { FigureExporter } from './SpaceVisualizer';
import { HEAT_STEPS } from './SpaceVisualizer';
import { ColorLayer, SemanticSpace } from '../types';

/**
 * Export the projection on screen as a figure: the view as it is (scene, words and
 * axis labels, without the HUD), with an editable title, caption and legend, as PNG,
 * JPEG, WebP, PDF or an animated GIF of one full turn about the vertical axis.
 */

type Format = 'png' | 'jpeg' | 'webp' | 'pdf' | 'gif';
type LegendPos = 'top-right' | 'bottom-right' | 'top-left' | 'bottom-left' | 'right';

interface LegendEntry { color: string; label: string; show: boolean }

interface Options {
  title: string;
  caption: string;
  showLegend: boolean;
  legendTitle: string;
  legendPos: LegendPos;
  entries: LegendEntry[];
}

const FONT = '"Times New Roman", Times, serif';
const CATEGORY_LABELS: Record<string, string> = {
  content_noun: 'content noun',
  content_verb: 'content verb',
  function_word: 'function word',
};

/** Figure = optional title, the view (legend inside a corner or in a column on the
 *  right) and an optional caption, on white. All sizes scale with `scale`. */
function compose(view: HTMLCanvasElement, o: Options, scale: number): HTMLCanvasElement {
  const s = scale;
  const pad = 16 * s;
  const titleH = o.title.trim() ? 30 * s : 0;
  const capLines = o.caption.trim() ? wrap(o.caption.trim(), view.width - 2 * pad, `${13 * s}px ${FONT}`) : [];
  const capH = capLines.length ? capLines.length * 17 * s + 10 * s : 0;
  const entries = o.showLegend ? o.entries.filter((e) => e.show) : [];
  const meas = document.createElement('canvas').getContext('2d')!;
  meas.font = `${13 * s}px ${FONT}`;
  const legendTitleW = o.legendTitle.trim() ? (meas.font = `bold ${13 * s}px ${FONT}`, meas.measureText(o.legendTitle).width) : 0;
  meas.font = `${13 * s}px ${FONT}`;
  const itemW = Math.max(0, ...entries.map((e) => meas.measureText(e.label).width)) + 22 * s;
  const legendW = entries.length ? Math.max(itemW, legendTitleW) + 20 * s : 0;
  const legendH = entries.length ? (o.legendTitle.trim() ? 22 * s : 0) + entries.length * 19 * s + 14 * s : 0;
  const outside = o.legendPos === 'right' && entries.length > 0;

  const c = document.createElement('canvas');
  c.width = view.width + (outside ? legendW + pad : 0);
  c.height = titleH + view.height + capH;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.fillStyle = '#111111';
  ctx.textBaseline = 'middle';
  if (titleH) {
    ctx.font = `bold ${17 * s}px ${FONT}`;
    ctx.textAlign = 'center';
    ctx.fillText(o.title.trim(), view.width / 2, titleH / 2 + 2 * s);
  }
  ctx.drawImage(view, 0, titleH);

  if (entries.length) {
    const x = outside ? view.width + pad / 2 : o.legendPos.endsWith('left') ? pad : view.width - legendW - pad;
    const y = titleH + (outside ? pad : o.legendPos.startsWith('top') ? pad : view.height - legendH - pad);
    ctx.fillStyle = 'rgba(255,255,255,0.92)';
    ctx.strokeStyle = '#111111';
    ctx.lineWidth = Math.max(1, s);
    ctx.fillRect(x, y, legendW, legendH);
    ctx.strokeRect(x + 0.5 * s, y + 0.5 * s, legendW - s, legendH - s);
    ctx.textAlign = 'left';
    let yy = y + 10 * s;
    if (o.legendTitle.trim()) {
      ctx.fillStyle = '#111111';
      ctx.font = `bold ${13 * s}px ${FONT}`;
      ctx.fillText(o.legendTitle.trim(), x + 10 * s, yy + 7 * s);
      yy += 22 * s;
    }
    ctx.font = `${13 * s}px ${FONT}`;
    for (const e of entries) {
      ctx.fillStyle = e.color;
      ctx.beginPath();
      ctx.arc(x + 15 * s, yy + 8 * s, 5 * s, 0, 2 * Math.PI);
      ctx.fill();
      ctx.fillStyle = '#111111';
      ctx.fillText(e.label, x + 27 * s, yy + 8 * s);
      yy += 19 * s;
    }
  }

  if (capLines.length) {
    ctx.fillStyle = '#111111';
    ctx.font = `${13 * s}px ${FONT}`;
    ctx.textAlign = 'left';
    capLines.forEach((line, i) => ctx.fillText(line, pad, titleH + view.height + 8 * s + (i + 0.5) * 17 * s));
  }
  return c;
}

function wrap(text: string, width: number, font: string): string[] {
  const ctx = document.createElement('canvas').getContext('2d')!;
  ctx.font = font;
  const lines: string[] = [];
  for (const para of text.split('\n')) {
    let line = '';
    for (const word of para.split(/\s+/)) {
      const t = line ? `${line} ${word}` : word;
      if (line && ctx.measureText(t).width > width) {
        lines.push(line);
        line = word;
      } else line = t;
    }
    lines.push(line);
  }
  return lines;
}

/** A one-page PDF holding the figure as a JPEG, at 96 CSS px per inch of the figure. */
function pdfFromCanvas(c: HTMLCanvasElement, scale: number): Blob {
  const b64 = c.toDataURL('image/jpeg', 0.95).split(',')[1];
  const jpg = Uint8Array.from(atob(b64), (ch) => ch.charCodeAt(0));
  const wPt = (c.width / scale) * 0.75, hPt = (c.height / scale) * 0.75;
  const enc = new TextEncoder();
  const parts: Uint8Array[] = [];
  const offsets: number[] = [];
  let len = 0;
  const push = (x: string | Uint8Array) => {
    const u = typeof x === 'string' ? enc.encode(x) : x;
    parts.push(u);
    len += u.length;
  };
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

const FIELD = 'w-full border border-[#111111] rounded-[3px] bg-white text-[12px] px-2 h-[28px]';
const LABEL = 'text-[11px] font-bold';
const CHIP = 'h-[26px] px-2.5 flex items-center justify-center optical-center border border-[#111111] rounded-[3px] text-[12px]';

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
  const defaultEntries = useMemo<LegendEntry[]>(() => (
    colorLayer === 'heat'
      ? HEAT_STEPS.map((h) => ({ color: h.color, label: h.label, show: true }))
      : Object.entries(space?.meta?.category_colors ?? {}).map(([cat, color]) => ({ color, label: CATEGORY_LABELS[cat] ?? cat, show: true }))
  ), [colorLayer, space]);
  const n = space?.meta?.total_tokens ?? space?.nodes.length ?? 0;
  const [o, setO] = useState<Options>({
    title: defaultTitle,
    caption: `${n} words; colour: ${colorLayer === 'heat' ? `behaviour B_NX,i(K = ${metricK}), extrusive (blue) to intrusive (red)` : 'reference partition'}.`,
    showLegend: true,
    legendTitle: colorLayer === 'heat' ? `B_NX,i (K = ${metricK})` : 'Reference partition',
    legendPos: 'top-right',
    entries: defaultEntries,
  });
  const [format, setFormat] = useState<Format>('png');
  const [scale, setScale] = useState(2);
  const [gifFrames, setGifFrames] = useState(48);
  const [gifSeconds, setGifSeconds] = useState(6);
  const [name, setName] = useState(fileStem);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const view = useRef<HTMLCanvasElement | null>(null);
  const [preview, setPreview] = useState<string | null>(null);

  // one capture of the current view, reused for the live preview
  useEffect(() => {
    if (!exporter) return;
    view.current = exporter.capture(1);
  }, [exporter]);
  useEffect(() => {
    if (!view.current) return;
    setPreview(compose(view.current, o, 1).toDataURL('image/png'));
  }, [o, exporter]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape' && !busy) onClose(); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose, busy]);

  const set = <K extends keyof Options>(k: K, v: Options[K]) => setO((p) => ({ ...p, [k]: v }));
  const setEntry = (i: number, patch: Partial<LegendEntry>) =>
    setO((p) => ({ ...p, entries: p.entries.map((e, j) => (j === i ? { ...e, ...patch } : e)) }));

  const run = async () => {
    if (!exporter) return;
    setError(null);
    const file = (name.trim() || fileStem).replace(/[^\w.-]+/g, '_');
    try {
      if (format === 'gif') {
        // GIF: one turn about the vertical axis; width capped so the file stays small
        const vw = view.current?.width ?? 800;
        const sc = Math.min(1, 900 / vw);
        const gif = GIFEncoder();
        const delay = Math.round((gifSeconds * 1000) / gifFrames);
        await exporter.captureTurn(gifFrames, sc, async (frame, i) => {
          setBusy(`Rendering frame ${i + 1} of ${gifFrames}...`);
          const fig = compose(frame, o, sc);
          const data = fig.getContext('2d')!.getImageData(0, 0, fig.width, fig.height).data;
          const palette = quantize(data, 256);
          gif.writeFrame(applyPalette(data, palette), fig.width, fig.height, { palette, delay });
          await new Promise((r) => setTimeout(r, 0)); // let the progress text paint
        });
        gif.finish();
        download(new Blob([gif.bytes()], { type: 'image/gif' }), `${file}.gif`);
      } else {
        setBusy('Rendering...');
        await new Promise((r) => setTimeout(r, 0));
        const fig = compose(exporter.capture(scale), o, scale);
        const blob = format === 'pdf'
          ? pdfFromCanvas(fig, scale)
          : await toBlob(fig, `image/${format}`, format === 'png' ? undefined : 0.95);
        download(blob, `${file}.${format === 'jpeg' ? 'jpg' : format}`);
      }
      onClose();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  const chip = (active: boolean) => `${CHIP} ${active ? 'bg-black text-white' : 'bg-white hover:bg-[#f2f2f2]'}`;

  return (
    <div className="fixed inset-0 z-[100] bg-black/20 flex items-center justify-center" onClick={() => !busy && onClose()}>
      <div
        role="dialog"
        aria-label="Export figure"
        className="w-[880px] max-w-[96vw] max-h-[94vh] flex flex-col bg-white border border-[#111111] rounded-[4px] shadow-[3px_3px_0px_rgba(0,0,0,1)] p-4 font-sans text-[#111111]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex justify-between items-center border-b border-[#111111] pb-1.5 mb-3 shrink-0">
          <span className="font-bold uppercase tracking-wide text-[12px] optical-center"><span className="cap-box">Export figure</span></span>
          <button type="button" onClick={onClose} disabled={!!busy} aria-label="Close" title="Close (Esc)"
            className="w-[22px] h-[22px] shrink-0 flex items-center justify-center rounded-full text-[#444] hover:bg-[#eeeeee] hover:text-black">
            <IconClose size={12} />
          </button>
        </div>

        <div className="flex gap-4 min-h-0 overflow-hidden">
          <div className="flex-1 min-w-0 flex items-center justify-center bg-[#f4f4f4] border border-[#dddddd] rounded-[3px] p-2">
            {preview
              ? <img src={preview} alt="Preview of the figure" className="max-w-full max-h-[70vh] object-contain shadow-[0_0_0_1px_#dddddd]" />
              : <span className="text-[12px] text-[#666]">No view to export yet.</span>}
          </div>

          <div className="w-[300px] shrink-0 flex flex-col gap-2.5 overflow-y-auto pr-1 text-[12px]">
            <label className="flex flex-col gap-1">
              <span className={LABEL}>Title</span>
              <input className={FIELD} value={o.title} onChange={(e) => set('title', e.target.value)} placeholder="(none)" />
            </label>
            <label className="flex flex-col gap-1">
              <span className={LABEL}>Caption</span>
              <textarea className={`${FIELD} h-[56px] py-1 resize-none`} value={o.caption} onChange={(e) => set('caption', e.target.value)} placeholder="(none)" />
            </label>

            <div className="flex flex-col gap-1.5 border-t border-dashed border-[#cccccc] pt-2">
              <label className="flex items-center gap-2">
                <input type="checkbox" checked={o.showLegend} onChange={(e) => set('showLegend', e.target.checked)} />
                <span className={LABEL}>Legend</span>
              </label>
              {o.showLegend && (
                <>
                  <input className={FIELD} value={o.legendTitle} onChange={(e) => set('legendTitle', e.target.value)} placeholder="Legend title (none)" aria-label="Legend title" />
                  {o.entries.map((e, i) => (
                    <div key={i} className="flex items-center gap-1.5">
                      <input type="checkbox" checked={e.show} onChange={(ev) => setEntry(i, { show: ev.target.checked })} aria-label={`Show ${e.label}`} />
                      <span className="w-3 h-3 rounded-full shrink-0" style={{ background: e.color }} />
                      <input className={FIELD} value={e.label} onChange={(ev) => setEntry(i, { label: ev.target.value })} aria-label="Legend entry" />
                    </div>
                  ))}
                  <div className="flex flex-wrap gap-1">
                    {(['top-left', 'top-right', 'bottom-left', 'bottom-right', 'right'] as LegendPos[]).map((p) => (
                      <button key={p} type="button" className={chip(o.legendPos === p)} onClick={() => set('legendPos', p)}>
                        <span className="cap-box">{p === 'right' ? 'Outside right' : p.replace('-', ' ')}</span>
                      </button>
                    ))}
                  </div>
                </>
              )}
            </div>

            <div className="flex flex-col gap-1.5 border-t border-dashed border-[#cccccc] pt-2">
              <span className={LABEL}>Format</span>
              <div className="flex flex-wrap gap-1">
                {(['png', 'jpeg', 'webp', 'pdf', 'gif'] as Format[]).map((f) => (
                  <button key={f} type="button" className={chip(format === f)} onClick={() => setFormat(f)}>
                    <span className="cap-box">{f.toUpperCase()}</span>
                  </button>
                ))}
              </div>
              {format === 'gif' ? (
                <>
                  <span className="text-[11px] text-[#555]">One full turn about the vertical axis through the origin.</span>
                  <div className="flex items-center gap-1">
                    <span className="w-[70px]">Frames</span>
                    {[24, 48, 72].map((v) => (
                      <button key={v} type="button" className={chip(gifFrames === v)} onClick={() => setGifFrames(v)}><span className="cap-box">{v}</span></button>
                    ))}
                  </div>
                  <div className="flex items-center gap-1">
                    <span className="w-[70px]">Seconds</span>
                    {[4, 6, 10].map((v) => (
                      <button key={v} type="button" className={chip(gifSeconds === v)} onClick={() => setGifSeconds(v)}><span className="cap-box">{v}</span></button>
                    ))}
                  </div>
                </>
              ) : (
                <div className="flex items-center gap-1">
                  <span className="w-[70px]">Resolution</span>
                  {[1, 2, 3].map((v) => (
                    <button key={v} type="button" className={chip(scale === v)} onClick={() => setScale(v)}><span className="cap-box">{v}×</span></button>
                  ))}
                </div>
              )}
            </div>

            <label className="flex flex-col gap-1 border-t border-dashed border-[#cccccc] pt-2">
              <span className={LABEL}>File name</span>
              <input className={FIELD} value={name} onChange={(e) => setName(e.target.value)} />
            </label>

            {error && <div className="text-red-700 text-[11px]">{error}</div>}
            <button type="button" onClick={run} disabled={!exporter || !!busy}
              className="h-[32px] flex items-center justify-center optical-center border border-[#111111] rounded-[3px] bg-black text-white font-bold uppercase tracking-wider text-[11px] disabled:opacity-50">
              <span className="cap-box">{busy ?? `Export ${format.toUpperCase()}`}</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
