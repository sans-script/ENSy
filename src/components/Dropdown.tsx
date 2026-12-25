import React, { useEffect, useId, useRef, useState } from 'react';
import { IconChevronDown } from './icons';

export interface DropdownOption<T extends string | number> {
  value: T;
  /** Rendered content (may contain <Tex/>). */
  label: React.ReactNode;
  /** Plain-text version, used for the tooltip of truncated labels. */
  text: string;
}

interface DropdownProps<T extends string | number> {
  value: T;
  options: DropdownOption<T>[];
  onChange: (value: T) => void;
  ariaLabel: string;
  /** Which trigger edge the open menu lines up with (use 'right' in the right-hand column). */
  align?: 'left' | 'right';
  /** Smaller trigger (28 px, 12 px type) for dense forms such as the export dialog. */
  compact?: boolean;
}


/** Select replacement styled like the rest of the dashboard (serif, black rules, hard shadow). */
export function Dropdown<T extends string | number>({ value, options, onChange, ariaLabel, align = 'left', compact = false }: DropdownProps<T>) {
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const rootRef = useRef<HTMLDivElement>(null);
  const listId = useId();
  const selected = options.find((o) => o.value === value) ?? options[0];

  useEffect(() => {
    if (!open) return;
    setActive(Math.max(0, options.findIndex((o) => o.value === value)));
    const onDown = (e: MouseEvent) => {
      if (!rootRef.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener('mousedown', onDown);
    return () => document.removeEventListener('mousedown', onDown);
  }, [open]);

  const choose = (v: T) => {
    onChange(v);
    setOpen(false);
  };

  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Escape') {
      setOpen(false);
    } else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      if (!open) return setOpen(true);
      const step = e.key === 'ArrowDown' ? 1 : -1;
      setActive((i) => (i + step + options.length) % options.length);
    } else if ((e.key === 'Enter' || e.key === ' ') && open) {
      e.preventDefault();
      choose(options[active].value);
    }
  };

  return (
    <div ref={rootRef} className="relative w-full" onKeyDown={onKeyDown}>
      <button
        type="button"
        aria-label={ariaLabel}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={listId}
        title={selected?.text}
        onClick={() => setOpen((o) => !o)}
        className={`relative w-full ${compact ? 'h-[28px] text-[12px] font-normal rounded-[3px]' : 'h-[34px] text-[14px] font-semibold rounded-sm'} flex items-center bg-white border border-[#111111] font-serif text-black pl-2 pr-7 optical-center outline-none cursor-pointer transition-colors text-left ${open ? 'bg-[#eaeaea]' : 'hover:bg-slate-50'}`}
      >
        {/* cap-box (index.css) trims the label to cap height and baseline, so it is centred exactly */}
        <span className="flex items-center min-w-0 leading-none [&_mjx-container]:!my-0 [&_mjx-container]:align-middle [&_mjx-container]:pointer-events-none [&_mjx-container]:outline-none">
          <span className="cap-box min-w-0">{selected?.label}</span>
        </span>
        <span className="pointer-events-none absolute inset-y-0 right-2 flex items-center text-[#111111]">
          <IconChevronDown size={compact ? 13 : 15} />
        </span>
      </button>

      {open && (
        <ul
          id={listId}
          role="listbox"
          aria-label={ariaLabel}
          className={`absolute ${align === 'right' ? 'right-0' : 'left-0'} top-full mt-1 min-w-full w-max max-w-[284px] z-50 bg-white border border-[#111111] rounded-[4px] shadow-[3px_3px_0px_rgba(0,0,0,1)] py-1`}
        >
          {options.map((o, i) => {
            const isSelected = o.value === value;
            return (
              <li
                key={String(o.value)}
                role="option"
                aria-selected={isSelected}
                data-value={String(o.value)}
                title={o.text}
                onMouseEnter={() => setActive(i)}
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => choose(o.value)}
                className={`flex items-center gap-1.5 px-2 ${compact ? 'py-1 text-[12px]' : 'py-1.5 text-[13.5px]'} cursor-pointer font-serif text-black
                  ${i === active ? 'bg-[#eaeaea]' : ''} ${isSelected ? 'font-bold' : 'font-normal'}`}
              >
                <span className={`w-1.5 h-1.5 shrink-0 rounded-full ${isSelected ? 'bg-[#111111]' : 'bg-transparent'}`} />
                <span className="block min-w-0 truncate [&_mjx-container]:pointer-events-none [&_mjx-container]:outline-none">{o.label}</span>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
