import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { IconClose } from './icons';
import { PresentationStep, SemanticNode, SemanticSpace } from '../types';
import { BUTTON, PadStatus, activePad, describePad } from '../gamepad';

const STORAGE_KEY = 'ensyPresentationSteps';
const AUTO_STOPS = 8;
const INTERVALS = [4, 6, 10, 15];

function loadSteps(): PresentationStep[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as PresentationStep[]) : [];
  } catch {
    return [];
  }
}

function saveSteps(steps: PresentationStep[]) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(steps));
  } catch {
    // best-effort only; a failed save just means the list resets on reload
  }
}

/** Automatic tour: `n` words spread over the whole projection, by farthest-point
 *  sampling in the 3-D layout, starting from the word nearest the median centre.
 *  Deterministic for a given projection, so a rehearsal and the talk match. */
function autoTour(nodes: SemanticNode[], n: number, k: number): PresentationStep[] {
  if (nodes.length === 0) return [];
  const pts = nodes.map((v) => [v.coords.x3d, v.coords.y3d, v.coords.z3d]);
  const med = [0, 1, 2].map((d) => {
    const s = pts.map((p) => p[d]).sort((a, b) => a - b);
    return s[s.length >> 1];
  });
  const d2 = (a: number[], b: number[]) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2;
  let first = 0;
  pts.forEach((p, i) => { if (d2(p, med) < d2(pts[first], med)) first = i; });
  const chosen = [first];
  const near = pts.map((p) => d2(p, pts[first]));
  while (chosen.length < Math.min(n, nodes.length)) {
    let best = 0;
    near.forEach((v, i) => { if (v > near[best]) best = i; });
    chosen.push(best);
    pts.forEach((p, i) => { near[i] = Math.min(near[i], d2(p, pts[best])); });
  }
  return chosen.map((i) => ({ id: `auto-${nodes[i].id}`, tokenId: nodes[i].id, label: nodes[i].label, k }));
}

interface PresentationRemoteProps {
  /** The token currently centred/pinned in the viewport (right sidebar's "Token"),
   *  used as the source for "Save current view". */
  activeNode: SemanticNode | null;
  /** Default K for a newly saved step, when the step doesn't carry its own. */
  metricK: number;
  semanticSpace: SemanticSpace | null;
  presentationMode: boolean;
  onPresentationModeChange: (on: boolean) => void;
  /** Whether the panel is shown (key P, or a controller being connected). */
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

/**
 * Presentation mode: an automatic, hands-free tour of the projection for a talk or a
 * demo. While it runs, the camera flies from one word to the next and frames each
 * word's K-neighbourhood (the same framing as the ?focus= URL parameter), pausing a
 * few seconds at each stop; it loops until stopped.
 *
 * The stops are the views saved with "+ Save current view" (aim at a word, save,
 * repeat), in the order of the list; with fewer than two saved views, ENSy picks eight words
 * spread over the whole cloud (farthest-point sampling of the 3-D layout).
 *
 * Every control works from the keyboard and the mouse; a gamepad is an optional
 * remote for presenting from a distance:
 *   start or stop   button here, or Triangle/Y on the pad
 *   previous, next  arrow keys Left/Right, buttons here, or L1/R1
 *   pause, resume   Space, the button here
 *   leave           Esc
 * While it runs, the sticks and the keyboard do not move the camera, so the tour
 * and manual flight never fight. Pad indices follow the W3C standard mapping
 * (src/gamepad.ts); a pad without it is reported and ignored.
 *
 * Saved views persist in localStorage (ensyPresentationSteps). A saved view whose
 * word is not in the projection on screen is skipped.
 */
export const PresentationRemote: React.FC<PresentationRemoteProps> = ({
  activeNode,
  metricK,
  semanticSpace,
  presentationMode,
  onPresentationModeChange,
  open,
  onOpenChange,
}) => {
  const [steps, setSteps] = useState<PresentationStep[]>(() => loadSteps());
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [interval, setIntervalS] = useState(6);
  const [expanded, setExpanded] = useState(false);
  const [padStatus, setPadStatus] = useState<PadStatus>('none');
  const [padName, setPadName] = useState<string | null>(null);

  // the stops of the tour: the saved views present in this projection, else automatic
  const tour = useMemo(() => {
    const nodes = semanticSpace?.nodes ?? [];
    const present = steps.filter((s) => {
      const t = s.tokenId ?? s.label;
      return nodes.some((n) => n.id === t || n.token_id === t || n.label === t);
    });
    // a tour needs at least two stops; with fewer saved views it is automatic
    return present.length >= 2 ? present : autoTour(nodes, AUTO_STOPS, metricK);
  }, [steps, semanticSpace, metricK]);
  const automatic = tour.length > 0 && tour[0].id.startsWith('auto-');

  const tourRef = useRef(tour);
  const indexRef = useRef(index);
  const presentationModeRef = useRef(presentationMode);
  const metricKRef = useRef(metricK);
  useEffect(() => { tourRef.current = tour; }, [tour]);
  useEffect(() => { indexRef.current = index; }, [index]);
  useEffect(() => { presentationModeRef.current = presentationMode; }, [presentationMode]);
  useEffect(() => { metricKRef.current = metricK; }, [metricK]);

  const jumpTo = useCallback((i: number) => {
    const list = tourRef.current;
    if (list.length === 0) return;
    const j = ((i % list.length) + list.length) % list.length; // the tour loops
    const step = list[j];
    const focusCamera = (window as any).__focusCamera;
    if (typeof focusCamera !== 'function') return;
    focusCamera(step.tokenId ?? step.label, step.k ?? metricKRef.current, true, step.zoom);
    setIndex(j);
  }, []);

  // manual steps restart the dwell timer (the effect below depends on index)
  const next = useCallback(() => jumpTo(indexRef.current + 1), [jumpTo]);
  const prev = useCallback(() => jumpTo(indexRef.current - 1), [jumpTo]);

  // entering presentation mode starts at the first stop
  useEffect(() => {
    if (presentationMode) {
      setPlaying(true);
      jumpTo(0);
    }
  }, [presentationMode, jumpTo]);

  // automatic advance
  useEffect(() => {
    if (!presentationMode || !playing || tour.length < 2) return;
    const id = window.setTimeout(next, interval * 1000);
    return () => window.clearTimeout(id);
  }, [presentationMode, playing, interval, index, tour, next]);

  // keyboard while presenting
  useEffect(() => {
    if (!presentationMode) return;
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
      if (e.key === 'ArrowRight') next();
      else if (e.key === 'ArrowLeft') prev();
      else if (e.key === ' ') setPlaying((p) => !p);
      else if (e.key === 'Escape') onPresentationModeChange(false);
      else return;
      e.preventDefault();
      e.stopPropagation();
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [presentationMode, next, prev, onPresentationModeChange]);

  const addCurrentView = useCallback(() => {
    if (!activeNode) return;
    const step: PresentationStep = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      tokenId: activeNode.id,
      label: activeNode.label,
      k: metricKRef.current,
    };
    setSteps((p) => {
      const n = [...p, step];
      saveSteps(n);
      return n;
    });
  }, [activeNode]);

  const removeStep = useCallback((id: string) => {
    setSteps((p) => {
      const n = p.filter((s) => s.id !== id);
      saveSteps(n);
      return n;
    });
  }, []);

  const moveStep = useCallback((i: number, dir: -1 | 1) => {
    setSteps((p) => {
      const j = i + dir;
      if (j < 0 || j >= p.length) return p;
      const n = p.slice();
      [n[i], n[j]] = [n[j], n[i]];
      saveSteps(n);
      return n;
    });
  }, []);

  // Gamepad: connection status and edge-detected buttons (L1/R1 previous/next,
  // Triangle/Y start or stop). Stick flight is polled in SpaceVisualizer's loop.
  useEffect(() => {
    let raf = 0;
    const prevPressed = { l1: false, r1: false, y: false };
    let lastStatus: PadStatus | null = null;
    let lastName: string | null = null;

    const poll = () => {
      raf = requestAnimationFrame(poll);
      const { pad, status } = activePad();
      const name = pad ? describePad(pad) : null;
      if (status !== lastStatus || name !== lastName) {
        lastStatus = status;
        lastName = name;
        setPadStatus(status);
        setPadName(name);
      }
      if (!pad) {
        // disconnected: a button held at that moment must not fire on reconnect
        prevPressed.l1 = prevPressed.r1 = prevPressed.y = false;
        return;
      }
      const l1 = pad.buttons[BUTTON.L1]?.pressed ?? false;
      const r1 = pad.buttons[BUTTON.R1]?.pressed ?? false;
      const y = pad.buttons[BUTTON.TRIANGLE]?.pressed ?? false;
      // rising edges only: holding a button never repeats the command
      if (y && !prevPressed.y) onPresentationModeChange(!presentationModeRef.current);
      if (presentationModeRef.current) {
        if (r1 && !prevPressed.r1) next();
        if (l1 && !prevPressed.l1) prev();
      }
      prevPressed.l1 = l1;
      prevPressed.r1 = r1;
      prevPressed.y = y;
    };
    raf = requestAnimationFrame(poll);
    return () => cancelAnimationFrame(raf);
  }, [next, prev, onPresentationModeChange]);

  // a controller being connected opens the panel once; closing it is then respected
  const prevStatus = useRef<PadStatus>('none');
  useEffect(() => {
    if (prevStatus.current === 'none' && padStatus !== 'none') onOpenChange(true);
    prevStatus.current = padStatus;
  }, [padStatus, onOpenChange]);

  if (!open && !presentationMode) return null;

  const BTN = 'h-[28px] flex items-center justify-center optical-center border border-[#111111] px-2 rounded-[3px] bg-white hover:bg-[#f2f2f2] disabled:opacity-40';
  const current = tour[index];

  return (
    <div className="absolute bottom-4 right-4 z-40 font-sans text-xs select-none" data-hud="presentation-remote">
      <div className="bg-white/95 border border-[#111111] px-3 py-2 shadow-[3px_3px_0px_rgba(0,0,0,1)] rounded-[4px] w-72">
        <div className="flex items-center gap-2 mb-1.5 leading-none">
          <span className="font-bold uppercase text-[10px] tracking-[0.5px] text-[#111111]">Presentation</span>
          <span
            className={'ml-auto text-[11px] ' + (padStatus === 'standard' ? 'text-green-700' : padStatus === 'nonstandard' ? 'text-red-700' : 'text-gray-400')}
            title={padStatus === 'nonstandard'
              ? 'The browser did not apply the standard mapping to this controller. Use Chrome or Edge.'
              : padName ?? 'Optional: a gamepad works as a remote (Triangle/Y, L1, R1)'}
          >
            {padStatus === 'standard' ? 'controller connected' : padStatus === 'nonstandard' ? 'controller without standard mapping' : 'no controller'}
          </span>
          <button type="button" onClick={() => { onPresentationModeChange(false); onOpenChange(false); }}
            aria-label="Hide the presentation panel (P)" title="Hide (P)"
            className="w-[18px] h-[18px] shrink-0 flex items-center justify-center rounded-full text-[#444] hover:bg-[#eeeeee] hover:text-black">
            <IconClose size={10} />
          </button>
        </div>
        {padStatus === 'standard' && padName && (
          <div className="text-[10px] text-gray-500 -mt-0.5 mb-1.5 truncate">{padName}</div>
        )}

        <div className="text-[11px] text-[#444] mb-1.5">
          {tour.length === 0
            ? 'Load a projection to present.'
            : automatic
              ? `Automatic tour: ${tour.length} words spread over the cloud`
              : `Tour of ${tour.length} saved view${tour.length > 1 ? 's' : ''}`}
        </div>

        <button
          type="button"
          onClick={() => onPresentationModeChange(!presentationMode)}
          disabled={tour.length === 0}
          className={`${BTN} w-full mb-1.5 ${presentationMode ? '!bg-black text-white' : ''}`}
        >
          <span className="cap-box">{presentationMode ? 'Stop (Esc, Y)' : 'Start (Y)'}</span>
        </button>

        {presentationMode && (
          <>
            <div className="mb-1.5 text-center truncate">
              {index + 1} / {tour.length} {'·'} <span className="font-bold">{current?.label}</span>
            </div>
            <div className="flex gap-1.5 mb-1.5">
              <button type="button" onClick={prev} className={`${BTN} flex-1`} title="Previous (Left arrow, L1)">
                <span className="cap-box">◀ Prev</span>
              </button>
              <button type="button" onClick={() => setPlaying((p) => !p)} className={`${BTN} flex-1`} title="Pause or resume (Space)">
                <span className="cap-box">{playing ? 'Pause' : 'Play'}</span>
              </button>
              <button type="button" onClick={next} className={`${BTN} flex-1`} title="Next (Right arrow, R1)">
                <span className="cap-box">Next ▶</span>
              </button>
            </div>
          </>
        )}

        <div className="flex items-center gap-1.5 mb-1.5">
          <span className="text-[11px] text-[#444]">Seconds per stop</span>
          <div className="ml-auto flex gap-1">
            {INTERVALS.map((s) => (
              <button key={s} type="button" onClick={() => setIntervalS(s)} aria-pressed={interval === s}
                className={`${BTN} w-[30px] !px-0 ${interval === s ? '!bg-[#eaeaea] font-bold' : ''}`}>
                <span className="cap-box">{s}</span>
              </button>
            ))}
          </div>
        </div>

        <button type="button" onClick={() => setExpanded((e) => !e)} aria-expanded={expanded}
          className="w-full text-left text-[11px] underline-offset-2 hover:underline">
          {expanded ? '▲' : '▼'} Saved views ({steps.length})
        </button>

        {expanded && (
          <div className="border-t border-black/20 pt-1.5 mt-1.5">
            <button
              type="button"
              onClick={addCurrentView}
              disabled={!activeNode}
              className={`${BTN} w-full mb-1.5`}
              title="Aim at a word (or click it), then save; the tour visits saved views in this order"
            >
              <span className="cap-box">{activeNode ? `+ Save current view: ${activeNode.label}` : '+ Save current view'}</span>
            </button>
            <div className="max-h-48 overflow-y-auto">
              {steps.length < 2 && (
                <div className="text-gray-400 italic py-1">Fewer than two saved views: the tour is automatic.</div>
              )}
              {steps.map((s, i) => (
                <div key={s.id} className="flex items-center gap-1 py-0.5">
                  <span className="w-4 text-right text-gray-400">{i + 1}</span>
                  <span className="flex-1 truncate">
                    {s.label}
                    {s.k ? ` (K=${s.k})` : ''}
                  </span>
                  <button type="button" onClick={() => moveStep(i, -1)} disabled={i === 0} className="px-1 disabled:opacity-30" aria-label="Move up">{'↑'}</button>
                  <button type="button" onClick={() => moveStep(i, 1)} disabled={i === steps.length - 1} className="px-1 disabled:opacity-30" aria-label="Move down">{'↓'}</button>
                  <button type="button" onClick={() => removeStep(s.id)} className="px-1 text-red-700" aria-label="Remove view">{'✕'}</button>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
