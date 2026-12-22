/**
 * Gamepad input shared by the free-flight loop (SpaceVisualizer) and the
 * presentation remote (PresentationRemote).
 *
 * Reference device: Sony DualShock 4 (CUH-ZCT1 / CUH-ZCT2), over USB or
 * Bluetooth. Both components read the W3C Gamepad API "standard" layout
 * (https://www.w3.org/TR/gamepad/#remapping), which Chromium-based browsers
 * (Chrome, Edge) apply to the DualShock 4 on both connections. A controller the
 * browser does not remap reports `mapping === ""`; its button and axis indices
 * are device-specific, so ENSy ignores it instead of guessing, and the
 * presentation panel says so.
 *
 * The Gamepad API does not say whether a controller is connected by USB or by
 * Bluetooth; that distinction is verified only by the manual test procedure
 * (docs/TEST_PLAN.md, section "Gamepad").
 */

/** Standard-layout button indices, named after the DualShock 4 face labels. */
export const BUTTON = {
  CROSS: 0,
  CIRCLE: 1,
  SQUARE: 2,
  TRIANGLE: 3, // Y on Xbox-style pads: toggles presentation mode
  L1: 4, // previous saved view (presentation mode)
  R1: 5, // next saved view (presentation mode)
  L2: 6, // analog: descend (free flight)
  R2: 7, // analog: ascend (free flight)
  SHARE: 8,
  OPTIONS: 9,
  L3: 10,
  R3: 11,
  DPAD_UP: 12,
  DPAD_DOWN: 13,
  DPAD_LEFT: 14,
  DPAD_RIGHT: 15,
  PS: 16,
  TOUCHPAD: 17,
} as const;

/** Standard-layout axes: -1 is left/up, +1 is right/down. */
export const AXIS = { LEFT_X: 0, LEFT_Y: 1, RIGHT_X: 2, RIGHT_Y: 3 } as const;

/** Radial dead zone for both sticks. A worn DualShock 4 rests at up to about
 *  0.1 off-centre; 0.18 keeps an idle stick from drifting the camera. */
export const STICK_DEADZONE = 0.18;
/** Trigger values below this are treated as released. */
export const TRIGGER_THRESHOLD = 0.1;

export type PadStatus = 'none' | 'standard' | 'nonstandard';

/**
 * The controller ENSy listens to: the first connected pad with the standard
 * mapping. Returns the pad (or null) and the status shown to the user. When
 * several pads are connected -- e.g. the same DualShock 4 seen twice because a
 * driver such as DS4Windows adds a virtual Xbox pad -- only one is read, so a
 * single press never counts twice.
 */
export function activePad(): { pad: Gamepad | null; status: PadStatus } {
  const pads = typeof navigator !== 'undefined' && navigator.getGamepads ? navigator.getGamepads() : [];
  let nonstandard = false;
  for (const p of Array.from(pads ?? [])) {
    if (!p || !p.connected) continue;
    if (p.mapping === 'standard') return { pad: p, status: 'standard' };
    nonstandard = true;
  }
  return { pad: null, status: nonstandard ? 'nonstandard' : 'none' };
}

/**
 * Radial dead zone with rescaling: inside the zone the stick reads (0, 0); outside
 * it, the magnitude is remapped from [deadzone, 1] to [0, 1] so movement starts
 * smoothly at the edge of the zone instead of jumping to the dead-zone value.
 */
export function radialDeadzone(x: number, y: number, deadzone = STICK_DEADZONE): [number, number] {
  const m = Math.hypot(x, y);
  if (m < deadzone) return [0, 0];
  const scaled = (Math.min(m, 1) - deadzone) / (1 - deadzone);
  return [(x / m) * scaled, (y / m) * scaled];
}

/** Analog value of a button (triggers report 0..1; digital buttons 0 or 1). */
export function buttonValue(pad: Gamepad, index: number): number {
  const b = pad.buttons[index];
  if (!b) return 0;
  return typeof b.value === 'number' ? b.value : b.pressed ? 1 : 0;
}

/** Short device name for the UI, with the USB vendor:product id when the browser
 *  exposes it (054c is Sony; 05c4 / 09cc are the two DualShock 4 revisions and
 *  0ba0 the Sony wireless adapter). */
export function describePad(pad: Gamepad): string {
  const id = pad.id || 'gamepad';
  const chromium = /Vendor:\s*([0-9a-f]{4})\s*Product:\s*([0-9a-f]{4})/i.exec(id);
  const firefox = /^([0-9a-f]{4})-([0-9a-f]{4})-/i.exec(id);
  const m = chromium ?? firefox;
  const vid = m?.[1]?.toLowerCase();
  const pid = m?.[2]?.toLowerCase();
  if (vid === '054c' && (pid === '05c4' || pid === '09cc' || pid === '0ba0')) {
    return `DualShock 4 (${vid}:${pid})`;
  }
  const name = id.replace(/\s*\(.*\)\s*$/, '').trim() || 'gamepad';
  return m ? `${name} (${vid}:${pid})` : name;
}
