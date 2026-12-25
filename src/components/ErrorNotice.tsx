import React from 'react';

/** A failure to load data, classified so the interface can say what to do about it. */
export interface LoadError {
  /** offline: the server did not answer; server: it answered with an error. */
  kind: 'offline' | 'server';
  title: string;
  detail: string;
  /** HTTP status, for kind 'server'. */
  status?: number;
}

/** Turns a failed fetch into a LoadError. */
export function classifyLoadError(err: unknown, status?: number): LoadError {
  const msg = err instanceof Error ? err.message : String(err);
  if (status === undefined && (err instanceof TypeError || /failed to fetch|networkerror|load failed/i.test(msg))) {
    return {
      kind: 'offline',
      title: 'The ENSy server is not responding',
      detail: 'Nothing answers at localhost:3000. Start it with `python start.py` in the project folder; this page reconnects by itself.',
    };
  }
  return {
    kind: 'server',
    status,
    title: status ? `The server could not compute this projection (HTTP ${status})` : 'The server could not compute this projection',
    detail: msg || 'No detail was given.',
  };
}

const RED = '#b91c1c';

/** Red notice: an icon, a bold title, the detail and optional actions. `compact` for
 *  side panels, the default for the viewport. */
export function ErrorNotice({ error, compact = false, children }: { error: LoadError; compact?: boolean; children?: React.ReactNode }) {
  return (
    <div
      role="alert"
      className={`flex gap-2.5 bg-[#fef2f2] border border-[#b91c1c] rounded-[4px] font-sans text-left ${compact ? 'px-3 py-2 min-w-[220px]' : 'px-4 py-3 shadow-[3px_3px_0px_rgba(185,28,28,1)] w-[min(460px,100%)] min-w-[240px]'}`}
      style={{ color: '#7f1d1d' }}
    >
      <svg width={compact ? 14 : 18} height={compact ? 14 : 18} viewBox="0 0 16 16" aria-hidden="true" className="shrink-0 mt-[1px]"
        fill="none" stroke={RED} strokeWidth="1.4">
        <circle cx="8" cy="8" r="6.6" />
        <path d="M8 4.4v4.6" strokeLinecap="square" />
        <circle cx="8" cy="11.4" r="0.8" fill={RED} stroke="none" />
      </svg>
      <div className="min-w-0 flex flex-col gap-1">
        <span className={`font-bold ${compact ? 'text-[12px]' : 'text-[13px]'}`} style={{ color: RED }}>{error.title}</span>
        <span className={`${compact ? 'text-[11px]' : 'text-[12px]'} leading-snug break-words`}>
          {error.detail.split('`').map((part, i) => (i % 2 ? <code key={i} className="px-1 rounded-[2px] bg-white border border-[#fecaca] text-[#7f1d1d]">{part}</code> : part))}
        </span>
        {children}
      </div>
    </div>
  );
}
