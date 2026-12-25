import { ReactNode, useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { IconClose, IconControls, IconFigure, IconFullScreen, IconImport, IconMetrics, IconNeighbours, IconPlus, IconProjection, IconRestore, IconSearch } from './icons';

/** Layout in the manner of a code editor, after docs/design/panel-layout-sketch.png:
 *  separate framed boxes (activity bar with side bar, editor with tabs, bottom
 *  panel, inspector) with the resize handles in the gaps between them. Sizes and visibility are remembered per browser (best effort). */

type Sizes = { left: number; right: number; bottom: number };
type Visible = { left: boolean; right: boolean; bottom: boolean };

const STORE = 'ensy.workbench.v1';
const DEFAULT_SIZES: Sizes = { left: 320, right: 340, bottom: 200 };
const DEFAULT_VISIBLE: Visible = { left: true, right: true, bottom: true };
const LIMITS = { left: [220, 560], right: [240, 600], bottom: [96, 480] } as const;

const clamp = (v: number, [lo, hi]: readonly [number, number]) => Math.min(hi, Math.max(lo, v));

/** Stored values are checked one by one: a missing, mistyped or out-of-range
 *  value falls back to its default (or is clamped), never reaches the layout. */
function load(): { sizes: Sizes; visible: Visible } {
  const sizes = { ...DEFAULT_SIZES };
  const visible = { ...DEFAULT_VISIBLE };
  try {
    const raw = window.localStorage.getItem(STORE);
    const v = raw ? JSON.parse(raw) : null;
    for (const k of Object.keys(sizes) as (keyof Sizes)[]) {
      const x = v?.sizes?.[k];
      if (typeof x === 'number' && Number.isFinite(x)) sizes[k] = clamp(x, LIMITS[k]);
    }
    for (const k of Object.keys(visible) as (keyof Visible)[]) {
      const x = v?.visible?.[k];
      if (typeof x === 'boolean') visible[k] = x;
    }
  } catch {
    /* storage unavailable or unreadable: defaults */
  }
  return { sizes, visible };
}

function save(sizes: Sizes, visible: Visible) {
  try {
    window.localStorage.setItem(STORE, JSON.stringify({ sizes, visible }));
  } catch {
    /* ignore */
  }
}

const KEY_STEP = 16; // px per arrow key on a handle

/** Drag handle between two areas; `axis` is the direction the boundary moves.
 *  Also a focusable separator: the arrow keys move the boundary. */
function Sash({ axis, onDrag, label, value, min, max }: {
  axis: 'x' | 'y'; onDrag: (delta: number) => void; label: string; value: number; min: number; max: number;
}) {
  const last = useRef<number | null>(null);
  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    last.current = axis === 'x' ? e.clientX : e.clientY;
    e.currentTarget.setPointerCapture(e.pointerId);
    document.body.style.userSelect = 'none'; // no text selection while dragging
  };
  const onKeyDown = (e: React.KeyboardEvent) => {
    const dir = axis === 'x'
      ? ({ ArrowLeft: -1, ArrowRight: 1 } as Record<string, number>)[e.key]
      : ({ ArrowUp: -1, ArrowDown: 1 } as Record<string, number>)[e.key];
    if (dir) {
      e.preventDefault();
      onDrag(dir * KEY_STEP);
    }
  };
  const onPointerMove = (e: React.PointerEvent) => {
    if (last.current === null) return;
    const now = axis === 'x' ? e.clientX : e.clientY;
    onDrag(now - last.current);
    last.current = now;
  };
  const end = () => {
    last.current = null;
    document.body.style.userSelect = '';
  };
  return (
    <div
      role="separator"
      tabIndex={0}
      aria-label={label}
      aria-orientation={axis === 'x' ? 'vertical' : 'horizontal'}
      aria-valuenow={Math.round(value)}
      aria-valuemin={min}
      aria-valuemax={max}
      onKeyDown={onKeyDown}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={end}
      onPointerCancel={end}
      className={
        'group relative shrink-0 flex items-center justify-center outline-none focus-visible:bg-[#e8e8e8] rounded-[2px] ' +
        (axis === 'x' ? 'w-[10px] cursor-col-resize flex-col' : 'h-[10px] cursor-row-resize flex-row')
      }
    >
      <span className={'flex gap-[2px] text-[#777] group-hover:text-black group-focus-visible:text-black ' + (axis === 'x' ? 'flex-col' : 'flex-row')}>
        <i className="block w-[3px] h-[3px] rounded-full bg-current" />
        <i className="block w-[3px] h-[3px] rounded-full bg-current" />
        <i className="block w-[3px] h-[3px] rounded-full bg-current" />
      </span>
    </div>
  );
}

function IconButton({ title, active, onClick, children }: { title: string; active?: boolean; onClick: () => void; children: ReactNode }) {
  return (
    <button
      type="button"
      title={title}
      aria-label={title}
      aria-pressed={active}
      onClick={onClick}
      className={
        'w-9 h-9 flex items-center justify-center rounded-[2px] ' +
        (active ? 'text-black bg-[#ececec]' : 'text-[#666] hover:text-black hover:bg-[#f0f0f0]')
      }
    >
      {children}
    </button>
  );
}

const TAB_BG = '#ffffff'; // same as the editor below, so the active tab merges with it
const R = 6; // same radius as the panels: tab top corners and the curves at its base

/** Outline of the active tab as ONE continuous path (rounded top, straight sides,
 *  and the base curving out into the baseline, as in Chrome). Drawing it in one
 *  piece keeps the curves and the sides on the same half-pixel grid; the fill
 *  hides the baseline under the tab. */
function ActiveTabShape() {
  const ref = useRef<SVGSVGElement>(null);
  const [box, setBox] = useState<{ w: number; h: number } | null>(null);
  useLayoutEffect(() => {
    const el = ref.current?.parentElement;
    if (!el) return;
    const measure = () => setBox({ w: el.offsetWidth, h: el.offsetHeight });
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const w = box?.w ?? 0, h = box?.h ?? 0;
  const x0 = R + 0.5, x1 = R + w - 0.5, B = h - 0.5, t = 0.5;
  const outline =
    `M 0.5 ${B} A ${R} ${R} 0 0 0 ${x0} ${B - R} ` +
    `L ${x0} ${t + R} A ${R} ${R} 0 0 1 ${x0 + R} ${t} ` +
    `L ${x1 - R} ${t} A ${R} ${R} 0 0 1 ${x1} ${t + R} ` +
    `L ${x1} ${B - R} A ${R} ${R} 0 0 0 ${x1 + R} ${B}`;
  return (
    <svg ref={ref} aria-hidden="true" width={w + 2 * R} height={h + 3}
      style={{ position: 'absolute', left: -R, top: 0, zIndex: -1, overflow: 'visible', pointerEvents: 'none' }}>
      {box && (
        <>
          {/* the fill reaches 3 px below the tab, so the strip's rule never shows through
              under it at fractional device-pixel ratios (125 %, 150 % display scaling) */}
          <path d={`${outline} L ${w + 2 * R} ${h + 3} L 0 ${h + 3} Z`} fill={TAB_BG} />
          <path d={outline} fill="none" stroke="#111111" strokeWidth={1} />
        </>
      )}
    </svg>
  );
}
const STRIP_BG = '#ffffff';

/** Tab strip in the manner of Google Chrome: the active tab takes the colour of the
 *  content below and curves out into it at its base; inactive tabs have no
 *  background and are separated by thin dividers; tabs share the width and shrink;
 *  a "+" button follows the last tab. */
// The side bars' heading rule sits 44 px below the top of their frame (18 px padding,
// a 21 px line of 14 px type, 4 px padding, 1 px rule); the editor's tab baseline is
// placed at the same height so the three rules line up across the window; the
// bottom panel's strip uses the same height, so both tab rows have the same top gap.
const HEADING_RULE = 44;

function ChromeTabs({ tabs, activeTab, onSelectTab, onCloseTab, onNewTab, onTabDoubleClick, icon = true, maxWidth = 240, height = HEADING_RULE }: {
  tabs: EditorTab[]; activeTab: string; onSelectTab: (id: string) => void;
  onCloseTab?: (id: string) => void; onNewTab?: () => void; onTabDoubleClick?: () => void; icon?: boolean; maxWidth?: number; height?: number;
}) {
  const activeIndex = tabs.findIndex((t) => t.id === activeTab);
  const refs = useRef<(HTMLDivElement | null)[]>([]);
  const focusTab = (i: number) => {
    const j = (i + tabs.length) % tabs.length;
    onSelectTab(tabs[j].id);
    refs.current[j]?.focus();
  };
  const onKeyDown = (e: React.KeyboardEvent, i: number) => {
    if (e.key === 'ArrowRight') focusTab(i + 1);
    else if (e.key === 'ArrowLeft') focusTab(i - 1);
    else if (e.key === 'Home') focusTab(0);
    else if (e.key === 'End') focusTab(tabs.length - 1);
    else if (e.key === 'Enter' || e.key === ' ') onSelectTab(tabs[i].id);
    else if (e.key === 'Delete' && onCloseTab && tabs.length > 1) onCloseTab(tabs[i].id);
    else return;
    e.preventDefault();
  };
  return (
    <div className="shrink-0 flex items-end pl-[12px] pr-2 font-sans border-b border-[#111111]" style={{ background: STRIP_BG, height }}>
      <div role="tablist" className="flex items-end min-w-0 self-stretch" style={{ flex: `0 1 ${tabs.length * maxWidth}px` }}>
      {tabs.map((t, i) => {
        const active = i === activeIndex;
        // Chrome hides the divider next to the active tab
        const divider = !active && i !== activeIndex - 1 && i !== tabs.length - 1;
        return (
          <div
            key={t.id}
            ref={(el) => { refs.current[i] = el; }}
            role="tab"
            aria-selected={active}
            tabIndex={active ? 0 : -1}
            title={t.label}
            onClick={() => onSelectTab(t.id)}
            onKeyDown={(e) => onKeyDown(e, i)}
            style={{ maxWidth }}
            onMouseDown={(e) => {
              if (e.button === 1) {
                e.preventDefault();
                if (onCloseTab && tabs.length > 1) onCloseTab(t.id);
              }
            }}
            // Both states put the label's centre 16 px above the strip's rule, so
            // switching tabs moves nothing: the active tab is 33 px tall, overlaps
            // the rule by 1 px and pads 1 px at the bottom; an inactive tab is 26 px
            // tall and sits 3 px above the rule.
            className={
              'group relative isolate min-w-[56px] flex-1 flex items-center gap-2 pl-3 pr-1.5 text-[12px] leading-none cursor-default outline-none ' +
              'focus-visible:outline focus-visible:outline-1 focus-visible:outline-[#111111] focus-visible:-outline-offset-4 focus-visible:rounded-[6px] ' +
              (active ? 'text-black z-10 -mb-px h-[33px] pb-px' : 'text-[#3c3c3c] mb-[3px] h-[26px]')
            }
            onDoubleClick={onTabDoubleClick}
          >
            {active ? (
              <ActiveTabShape />
            ) : (
              // hover background inset from both sides, so it never touches the neighbours
              <span aria-hidden="true" className="absolute inset-y-0 left-[3px] right-[3px] -z-10 rounded-[6px] group-hover:bg-[#efefef]" />
            )}
            {icon && <IconProjection size={14} className="shrink-0 text-[#111]" />}
            <span
              className="flex-1 min-w-0 overflow-x-clip whitespace-nowrap optical-center py-[5px] -my-[5px]"
              style={{ maskImage: 'linear-gradient(to right, black 80%, transparent)', WebkitMaskImage: 'linear-gradient(to right, black 80%, transparent)' }}
            >
              {/* trimmed to cap height, so the label is centred like the icon beside it; the
                  5 px padding keeps ascenders and descenders inside the fade mask's box */}
              <span className="cap-box" style={{ textOverflow: 'clip' }}>{t.label}</span>
            </span>
            {onCloseTab && tabs.length > 1 && (
              <button
                type="button"
                tabIndex={-1}
                aria-label={`Close ${t.label} (Delete)`}
                onClick={(e) => {
                  e.stopPropagation();
                  onCloseTab?.(t.id);
                }}
                className="shrink-0 w-[18px] h-[18px] flex items-center justify-center rounded-full text-[#444] hover:bg-[#e6e6e6] hover:text-black"
              >
                <IconClose size={11} />
              </button>
            )}
            {divider && <span className="absolute -right-px top-[5px] h-[16px] w-px bg-[#9a9a9a] group-hover:opacity-0" />}
          </div>
        );
      })}
      </div>
      {onNewTab && (
      <button
          type="button"
          title="New tab: next projection of this model"
          aria-label="New tab"
          onClick={onNewTab}
          className="ml-1 mb-[4px] w-[28px] h-[28px] shrink-0 flex items-center justify-center rounded-full text-[#444] hover:bg-[#eeeeee] hover:text-black"
        >
          <IconPlus size={15} />
        </button>
      )}
    </div>
  );
}

export interface EditorTab {
  id: string;
  label: string;
}

export interface WorkbenchProps {
  /** Shown in the title-bar box, separated by thin rules (no symbol that reads as an operator). */
  commandParts: string[];
  left: ReactNode;
  right: ReactNode;
  editor: ReactNode;
  bottomTabs: { id: string; label: string; content: ReactNode }[];
  tabs: EditorTab[];
  activeTab: string;
  onSelectTab: (id: string) => void;
  onCloseTab: (id: string) => void;
  onImportClick: () => void;
  onExportClick: () => void;
  onNewTab: () => void;
}

export function Workbench(p: WorkbenchProps) {
  const initial = useRef(load());
  const [sizes, setSizes] = useState<Sizes>(initial.current.sizes);
  const [visible, setVisible] = useState<Visible>(initial.current.visible);
  const [bottomTab, setBottomTab] = useState(p.bottomTabs[0]?.id ?? '');

  // saved shortly after the last change, not on every pointer move of a drag
  useEffect(() => {
    const id = window.setTimeout(() => save(sizes, visible), 300);
    return () => window.clearTimeout(id);
  }, [sizes, visible]);

  const resize = useCallback((key: keyof Sizes, delta: number) => {
    setSizes((s) => ({ ...s, [key]: clamp(s[key] + delta, LIMITS[key]) }));
  }, []);
  const toggle = useCallback((key: keyof Visible) => setVisible((v) => ({ ...v, [key]: !v[key] })), []);

  // Panels: 6 px radius. Elements nested in a panel follow concentric corners,
  // r_inner = r_outer - inset (6 - 6 for the activity-bar buttons), floored at 2 px.
  const panel = 'bg-white border border-[#111111] rounded-[6px] overflow-hidden';
  // Maximise: the projection takes the whole window; the panels come back as they
  // were. Not the browser's full screen, which embedded browsers often refuse.
  const [maximized, setMaximized] = useState(false);
  const toggleMaximized = useCallback(() => setMaximized((m) => !m), []);
  useEffect(() => {
    if (!maximized) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape' && !document.pointerLockElement) setMaximized(false); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [maximized]);
  // an activity-bar button that shows a panel leaves the maximised view first
  const show = useCallback((key: keyof Visible) => {
    if (maximized) {
      setMaximized(false);
      setVisible((v) => ({ ...v, [key]: true }));
    } else toggle(key);
  }, [maximized, toggle]);
  const vis: Visible = maximized ? { left: false, right: false, bottom: false } : visible;

  return (
    <div className="flex flex-col w-screen h-screen overflow-hidden bg-white font-serif antialiased text-[#111111] px-[8px] pb-[8px]">
      {/* title bar: central command box, layout controls on the right */}
      <header className="h-[40px] shrink-0 flex items-center font-sans">
        <span className="font-serif font-bold tracking-[0.5px] text-[14px] w-[180px]">ENSy</span>
        <div className="flex-1 flex justify-center">
          <div
            className="w-[min(520px,60%)] h-[26px] flex items-center gap-2 px-2.5 border border-[#111111] rounded-[4px] bg-white text-[12.5px] text-[#333] truncate"
            data-region="command"
            title={p.commandParts.join(', ')}
          >
            <IconSearch size={14} className="shrink-0 text-[#555]" />
            {p.commandParts.map((part, i) => (
              <span key={i} className={'min-w-0 optical-center ' + (i > 0 ? 'pl-2.5 border-l border-[#bbbbbb]' : '')}><span className="cap-box">{part}</span></span>
            ))}
          </div>
        </div>
        <div className="w-[180px] flex justify-end">
          <IconButton title={maximized ? 'Restore the panels (double-click a tab)' : 'Maximise the projection (double-click a tab)'}
            active={maximized} onClick={toggleMaximized}>
            {maximized ? <IconRestore /> : <IconFullScreen />}
          </IconButton>
        </div>
      </header>

      <div className="flex flex-1 min-h-0">
        {/* left box: activity bar and side bar share one frame */}
        <div className={`${panel} h-full shrink-0 flex`} style={vis.left ? { width: sizes.left + 48 } : undefined} hidden={maximized}>
          <nav className="w-[48px] shrink-0 flex flex-col items-center gap-1 pt-2 font-sans" aria-label="Activity bar">
            <IconButton title="Controls" active={vis.left} onClick={() => show('left')}><IconControls size={18} /></IconButton>
            <IconButton title="Neighbours inspector" active={vis.right} onClick={() => show('right')}><IconNeighbours size={18} /></IconButton>
            <IconButton title="Metrics panel" active={vis.bottom} onClick={() => show('bottom')}><IconMetrics size={18} /></IconButton>
            <IconButton title="Import from the Embedding Projector" onClick={p.onImportClick}><IconImport size={18} /></IconButton>
            <IconButton title="Export figure (PNG, JPEG, WebP, PDF, GIF)" onClick={p.onExportClick}><IconFigure size={18} /></IconButton>
          </nav>
          {vis.left && (
            <div className="h-full flex-1 min-w-0 flex border-l border-[#111111]" data-region="sidebar-left">
              {p.left}
            </div>
          )}
        </div>
        {maximized ? null : vis.left ? <Sash axis="x" label="Resize side bar" value={sizes.left} min={LIMITS.left[0]} max={LIMITS.left[1]} onDrag={(d) => resize('left', d)} /> : <div className="w-[10px] shrink-0" />}

        {/* editor column: editor box, then the panel box below it */}
        <div className="flex-1 min-w-0 flex flex-col">
          <main className={`${panel} flex-1 min-h-0 flex flex-col`}>
            <ChromeTabs tabs={p.tabs} activeTab={p.activeTab} onSelectTab={p.onSelectTab} onCloseTab={p.onCloseTab} onNewTab={p.onNewTab}
              onTabDoubleClick={toggleMaximized} height={HEADING_RULE} />
            <div className="flex-1 min-h-0 relative overflow-hidden" role="tabpanel" aria-label="Projection" data-region="viewport">
              {p.editor}
            </div>
          </main>
          {vis.bottom && (
            <>
              <Sash axis="y" label="Resize panel" value={sizes.bottom} min={LIMITS.bottom[0]} max={LIMITS.bottom[1]} onDrag={(d) => resize('bottom', -d)} />
              <section className={`${panel} shrink-0 flex flex-col font-sans`} style={{ height: sizes.bottom }} data-region="panel">
                <ChromeTabs tabs={p.bottomTabs.map((t) => ({ id: t.id, label: t.label }))} activeTab={bottomTab}
                  onSelectTab={setBottomTab} icon={false} maxWidth={200} />
                <div className="flex-1 min-h-0 overflow-auto p-2" role="tabpanel">
                  {p.bottomTabs.find((t) => t.id === bottomTab)?.content}
                </div>
              </section>
            </>
          )}
        </div>

        {vis.right && (
          <>
            <Sash axis="x" label="Resize inspector" value={sizes.right} min={LIMITS.right[0]} max={LIMITS.right[1]} onDrag={(d) => resize('right', -d)} />
            <div className={`${panel} h-full shrink-0 flex`} style={{ width: sizes.right }} data-region="sidebar-right">
              {p.right}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
