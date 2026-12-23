import { ReactNode, useCallback, useEffect, useRef, useState } from 'react';
import { Maximize2, Orbit, Plus, PanelBottom, PanelLeft, PanelRight, Search, SlidersHorizontal, Upload, Users, X } from 'lucide-react';

/** Layout in the manner of a code editor, after docs/design/panel-layout-sketch.png:
 *  separate framed boxes (activity bar with side bar, editor with tabs, bottom
 *  panel, inspector) with the resize handles in the gaps between them. Sizes and visibility are remembered per browser (best effort). */

type Sizes = { left: number; right: number; bottom: number };
type Visible = { left: boolean; right: boolean; bottom: boolean };

const STORE = 'ensy.workbench.v1';
const DEFAULT_SIZES: Sizes = { left: 320, right: 340, bottom: 200 };
const DEFAULT_VISIBLE: Visible = { left: true, right: true, bottom: true };
const LIMITS = { left: [220, 560], right: [240, 600], bottom: [96, 480] } as const;

function load(): { sizes: Sizes; visible: Visible } {
  try {
    const raw = window.localStorage.getItem(STORE);
    if (raw) {
      const v = JSON.parse(raw);
      return { sizes: { ...DEFAULT_SIZES, ...v.sizes }, visible: { ...DEFAULT_VISIBLE, ...v.visible } };
    }
  } catch {
    /* storage unavailable: defaults */
  }
  return { sizes: DEFAULT_SIZES, visible: DEFAULT_VISIBLE };
}

function save(sizes: Sizes, visible: Visible) {
  try {
    window.localStorage.setItem(STORE, JSON.stringify({ sizes, visible }));
  } catch {
    /* ignore */
  }
}

const clamp = (v: number, [lo, hi]: readonly [number, number]) => Math.min(hi, Math.max(lo, v));

/** Drag handle between two areas; `axis` is the direction the boundary moves. */
function Sash({ axis, onDrag, label }: { axis: 'x' | 'y'; onDrag: (delta: number) => void; label: string }) {
  const last = useRef<number | null>(null);
  const onPointerDown = (e: React.PointerEvent) => {
    last.current = axis === 'x' ? e.clientX : e.clientY;
    (e.target as HTMLElement).setPointerCapture(e.pointerId);
  };
  const onPointerMove = (e: React.PointerEvent) => {
    if (last.current === null) return;
    const now = axis === 'x' ? e.clientX : e.clientY;
    onDrag(now - last.current);
    last.current = now;
  };
  const end = () => {
    last.current = null;
  };
  return (
    <div
      role="separator"
      aria-label={label}
      aria-orientation={axis === 'x' ? 'vertical' : 'horizontal'}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={end}
      onPointerCancel={end}
      className={
        'group relative shrink-0 flex items-center justify-center ' +
        (axis === 'x' ? 'w-[10px] cursor-col-resize flex-col' : 'h-[10px] cursor-row-resize flex-row')
      }
    >
      <span className={'flex gap-[2px] text-[#777] group-hover:text-black ' + (axis === 'x' ? 'flex-col' : 'flex-row')}>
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
        'w-9 h-9 flex items-center justify-center rounded-[3px] ' +
        (active ? 'text-black bg-[#ececec]' : 'text-[#666] hover:text-black hover:bg-[#f0f0f0]')
      }
    >
      {children}
    </button>
  );
}

const TAB_BG = '#fcfcfc'; // same as the editor below, so the active tab merges with it
const STRIP_BG = '#e3e3e3';

/** Tab strip in the manner of Google Chrome: the active tab takes the colour of the
 *  content below and curves out into it at its base; inactive tabs have no
 *  background and are separated by thin dividers; tabs share the width and shrink;
 *  a "+" button follows the last tab. */
function ChromeTabs({ tabs, activeTab, onSelectTab, onCloseTab, onNewTab }: {
  tabs: EditorTab[]; activeTab: string; onSelectTab: (id: string) => void; onCloseTab: (id: string) => void; onNewTab: () => void;
}) {
  const activeIndex = tabs.findIndex((t) => t.id === activeTab);
  const foot = (side: 'left' | 'right') => ({
    position: 'absolute' as const,
    bottom: 0,
    [side]: -8,
    width: 8,
    height: 8,
    background: `radial-gradient(circle at ${side === 'left' ? '0 0' : '100% 0'}, transparent 7.5px, ${TAB_BG} 8px)`,
  });
  return (
    <div className="h-[38px] shrink-0 flex items-end pl-[10px] pr-2 pt-[6px] font-sans" style={{ background: STRIP_BG }} role="tablist">
      {tabs.map((t, i) => {
        const active = i === activeIndex;
        // Chrome hides the divider next to the active tab
        const divider = !active && i !== activeIndex - 1 && i !== tabs.length - 1;
        return (
          <div
            key={t.id}
            role="tab"
            aria-selected={active}
            title={t.label}
            onClick={() => onSelectTab(t.id)}
            onMouseDown={(e) => {
              if (e.button === 1) {
                e.preventDefault();
                if (tabs.length > 1) onCloseTab(t.id);
              }
            }}
            className={
              'group relative h-[32px] min-w-[56px] max-w-[240px] flex-1 flex items-center gap-2 pl-3 pr-1.5 text-[12px] rounded-t-[8px] cursor-default ' +
              (active ? 'text-black z-10' : 'text-[#3c3c3c] hover:bg-[#d4d4d4]/70')
            }
            style={active ? { background: TAB_BG } : undefined}
          >
            {active && (
              <>
                <span style={foot('left')} />
                <span style={foot('right')} />
              </>
            )}
            <Orbit size={14} className="shrink-0 text-[#555]" />
            <span
              className="flex-1 min-w-0 overflow-hidden whitespace-nowrap"
              style={{ maskImage: 'linear-gradient(to right, black 80%, transparent)', WebkitMaskImage: 'linear-gradient(to right, black 80%, transparent)' }}
            >
              {t.label}
            </span>
            {tabs.length > 1 && (
              <button
                type="button"
                aria-label={`Close ${t.label}`}
                onClick={(e) => {
                  e.stopPropagation();
                  onCloseTab(t.id);
                }}
                className="shrink-0 w-[18px] h-[18px] flex items-center justify-center rounded-full text-[#444] hover:bg-[#c8c8c8] hover:text-black"
              >
                <X size={12} strokeWidth={2.2} />
              </button>
            )}
            {divider && <span className="absolute right-0 top-[8px] h-[16px] w-px bg-[#9a9a9a] group-hover:opacity-0" />}
          </div>
        );
      })}
      <button
        type="button"
        title="New tab: next projection of this model"
        aria-label="New tab"
        onClick={onNewTab}
        className="ml-1 mb-[4px] w-[28px] h-[28px] shrink-0 flex items-center justify-center rounded-full text-[#444] hover:bg-[#d0d0d0] hover:text-black"
      >
        <Plus size={16} />
      </button>
    </div>
  );
}

export interface EditorTab {
  id: string;
  label: string;
}

export interface WorkbenchProps {
  commandText: string;
  left: ReactNode;
  right: ReactNode;
  editor: ReactNode;
  bottomTabs: { id: string; label: string; content: ReactNode }[];
  tabs: EditorTab[];
  activeTab: string;
  onSelectTab: (id: string) => void;
  onCloseTab: (id: string) => void;
  onImportClick: () => void;
  onNewTab: () => void;
}

export function Workbench(p: WorkbenchProps) {
  const initial = useRef(load());
  const [sizes, setSizes] = useState<Sizes>(initial.current.sizes);
  const [visible, setVisible] = useState<Visible>(initial.current.visible);
  const [bottomTab, setBottomTab] = useState(p.bottomTabs[0]?.id ?? '');

  useEffect(() => save(sizes, visible), [sizes, visible]);

  const resize = useCallback((key: keyof Sizes, delta: number) => {
    setSizes((s) => ({ ...s, [key]: clamp(s[key] + delta, LIMITS[key]) }));
  }, []);
  const toggle = useCallback((key: keyof Visible) => setVisible((v) => ({ ...v, [key]: !v[key] })), []);

  const panel = 'bg-[#fcfcfc] border border-[#111111] rounded-[6px] overflow-hidden';
  const fullscreen = () => {
    try {
      if (document.fullscreenElement) void document.exitFullscreen();
      else void document.documentElement.requestFullscreen();
    } catch {
      /* not allowed here */
    }
  };

  return (
    <div className="flex flex-col w-screen h-screen overflow-hidden bg-[#ececec] font-serif antialiased select-none text-[#111111] px-[8px] pb-[8px]">
      {/* title bar: central command box, layout controls on the right */}
      <header className="h-[40px] shrink-0 flex items-center px-2 font-sans">
        <span className="font-serif font-bold tracking-[0.5px] text-[14px] w-[180px]">ENSy</span>
        <div className="flex-1 flex justify-center">
          <div
            className="w-[min(520px,60%)] h-[26px] flex items-center gap-2 px-2.5 border border-[#111111] rounded-[4px] bg-white text-[12.5px] text-[#333] truncate"
            data-region="command"
            title={p.commandText}
          >
            <Search size={14} className="shrink-0 text-[#777]" />
            <span className="truncate">{p.commandText}</span>
          </div>
        </div>
        <div className="w-[180px] flex justify-end gap-0.5">
          <IconButton title="Toggle side bar" active={visible.left} onClick={() => toggle('left')}><PanelLeft size={16} /></IconButton>
          <IconButton title="Toggle panel" active={visible.bottom} onClick={() => toggle('bottom')}><PanelBottom size={16} /></IconButton>
          <IconButton title="Toggle inspector" active={visible.right} onClick={() => toggle('right')}><PanelRight size={16} /></IconButton>
          <IconButton title="Full screen" onClick={fullscreen}><Maximize2 size={15} /></IconButton>
        </div>
      </header>

      <div className="flex flex-1 min-h-0">
        {/* left box: activity bar and side bar share one frame */}
        <div className={`${panel} h-full shrink-0 flex`} style={visible.left ? { width: sizes.left + 48 } : undefined}>
          <nav className="w-[48px] shrink-0 flex flex-col items-center gap-1 pt-2 font-sans" aria-label="Activity bar">
            <IconButton title="Controls" active={visible.left} onClick={() => toggle('left')}><SlidersHorizontal size={18} /></IconButton>
            <IconButton title="Neighbours inspector" active={visible.right} onClick={() => toggle('right')}><Users size={18} /></IconButton>
            <IconButton title="Metrics panel" active={visible.bottom} onClick={() => toggle('bottom')}><PanelBottom size={18} /></IconButton>
            <IconButton title="Import from the Embedding Projector" onClick={p.onImportClick}><Upload size={18} /></IconButton>
          </nav>
          {visible.left && (
            <div className="h-full flex-1 min-w-0 flex border-l border-[#111111]" data-region="sidebar-left">
              {p.left}
            </div>
          )}
        </div>
        {visible.left ? <Sash axis="x" label="Resize side bar" onDrag={(d) => resize('left', d)} /> : <div className="w-[10px] shrink-0" />}

        {/* editor column: editor box, then the panel box below it */}
        <div className="flex-1 min-w-0 flex flex-col">
          <main className={`${panel} flex-1 min-h-0 flex flex-col`}>
            <ChromeTabs tabs={p.tabs} activeTab={p.activeTab} onSelectTab={p.onSelectTab} onCloseTab={p.onCloseTab} onNewTab={p.onNewTab} />
            <div className="flex-1 min-h-0 relative overflow-hidden" data-region="viewport">
              {p.editor}
            </div>
          </main>
          {visible.bottom && (
            <>
              <Sash axis="y" label="Resize panel" onDrag={(d) => resize('bottom', -d)} />
              <section className={`${panel} shrink-0 flex flex-col font-sans`} style={{ height: sizes.bottom }} data-region="panel">
                <div className="h-[28px] shrink-0 flex items-center gap-3 px-3 border-b border-[#111111] text-[11px] uppercase tracking-wide">
                  {p.bottomTabs.map((t) => (
                    <button
                      key={t.id}
                      type="button"
                      onClick={() => setBottomTab(t.id)}
                      className={'h-full border-b-2 ' + (t.id === bottomTab ? 'border-black text-black font-bold' : 'border-transparent text-[#666] hover:text-black')}
                    >
                      {t.label}
                    </button>
                  ))}
                </div>
                <div className="flex-1 min-h-0 overflow-auto p-2">
                  {p.bottomTabs.find((t) => t.id === bottomTab)?.content}
                </div>
              </section>
            </>
          )}
        </div>

        {visible.right && (
          <>
            <Sash axis="x" label="Resize inspector" onDrag={(d) => resize('right', -d)} />
            <div className={`${panel} h-full shrink-0 flex`} style={{ width: sizes.right }} data-region="sidebar-right">
              {p.right}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
