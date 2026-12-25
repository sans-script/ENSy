/**
 * Exact vertical centring of the short labels in boxes (buttons, tabs, selectors).
 *
 * `.cap-box` (index.css) trims a label to its cap height and baseline with CSS
 * `text-box`, and its flex parent centres that box. The trim uses the cap height the
 * font declares in its metrics table, which is not the height of the drawn capitals:
 * with Times New Roman on Windows the declared value is smaller, so every label sat
 * 0.3 to 0.6 px high, and with pixel snapping that showed as uneven gaps.
 *
 * This measures the drawn capitals instead (canvas `measureText('H')` for the
 * label's own font) and moves each label so that the middle of its capitals is at
 * the middle of its box (the nearest button, link, tab or option, inside its
 * borders and padding). It runs again when labels are added or changed, when the
 * window is resized and once the fonts have loaded.
 */

const capCache = new Map<string, number>();
let measure: CanvasRenderingContext2D | null = null;

function capHeight(font: string): number {
  let h = capCache.get(font);
  if (h === undefined) {
    measure ??= document.createElement('canvas').getContext('2d');
    if (!measure) return 0;
    measure.font = font;
    h = measure.measureText('H').actualBoundingBoxAscent;
    capCache.set(font, h);
  }
  return h;
}

const BOX = 'button, a, [role="tab"], [role="option"], .optical-box';

function alignOne(el: HTMLElement) {
  const host = (el.parentElement?.closest(BOX) as HTMLElement | null) ?? el.parentElement;
  if (!host) return;
  const cs = getComputedStyle(el);
  const font = `${cs.fontStyle} ${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
  const cap = capHeight(font);
  if (!cap) return;
  const prev = parseFloat(el.dataset.opticalShift ?? '0') || 0;
  const r = el.getBoundingClientRect();
  if (r.height === 0) return;
  // the trimmed box ends at the baseline; undo the shift already applied
  const baseline = r.bottom - prev;
  const hs = getComputedStyle(host);
  const hr = host.getBoundingClientRect();
  const top = hr.top + parseFloat(hs.borderTopWidth) + parseFloat(hs.paddingTop);
  const bottom = hr.bottom - parseFloat(hs.borderBottomWidth) - parseFloat(hs.paddingBottom);
  let shift = (top + bottom) / 2 - (baseline - cap / 2);
  // only correct the small metric error; a label laid out elsewhere is left alone
  if (!Number.isFinite(shift) || Math.abs(shift) > 3) shift = 0;
  shift = Math.round(shift * 100) / 100;
  if (Math.abs(shift - prev) < 0.05) return;
  el.dataset.opticalShift = String(shift);
  el.style.transform = shift ? `translateY(${shift}px)` : '';
}

let scheduled = 0;
function alignAll() {
  scheduled = 0;
  document.querySelectorAll<HTMLElement>('.cap-box').forEach(alignOne);
}
function schedule() {
  if (!scheduled) scheduled = window.setTimeout(alignAll, 60);
}

export function installOpticalAlign() {
  const touchesLabel = (n: Node) => {
    const el = n.nodeType === Node.ELEMENT_NODE ? (n as Element) : n.parentElement;
    return !!el && (!!el.closest('.cap-box') || (el as Element).querySelector?.('.cap-box') != null);
  };
  new MutationObserver((records) => {
    for (const r of records) {
      if (touchesLabel(r.target) || [...r.addedNodes].some(touchesLabel)) {
        schedule();
        return;
      }
    }
  }).observe(document.body, { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ['class'] });
  window.addEventListener('resize', schedule);
  document.fonts?.ready.then(schedule);
  schedule();
}
