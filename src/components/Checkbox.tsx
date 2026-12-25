/** Checkbox in ENSy's style: a 14 px square with a black rule and 2 px corners,
 *  filled black with a white tick when checked (no native control, whose look
 *  depends on the browser). */
export function Checkbox({ checked, onChange, label, className = '' }: {
  checked: boolean; onChange: (v: boolean) => void; label: string; className?: string;
}) {
  return (
    <button
      type="button"
      role="checkbox"
      aria-checked={checked}
      aria-label={label}
      title={label}
      onClick={(e) => { e.preventDefault(); onChange(!checked); }}
      className={`w-[14px] h-[14px] shrink-0 flex items-center justify-center border border-[#111111] rounded-[2px] outline-none focus-visible:ring-2 focus-visible:ring-[#111111]/30 ${checked ? 'bg-[#111111] text-white' : 'bg-white hover:bg-[#f0f0f0]'} ${className}`}
    >
      {checked && (
        <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="square">
          <path d="M2 5.2l2 2 4-4.4" />
        </svg>
      )}
    </button>
  );
}
