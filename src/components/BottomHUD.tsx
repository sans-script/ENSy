import React, { useEffect, useState } from 'react';
import { PadStatus, activePad, describePad } from '../gamepad';

interface BottomHUDProps {
  /** Orbit mode: dragging rotates the projection about its centre (as in the TF Projector). */
  orbitMode: boolean;
  onOrbitModeChange: (on: boolean) => void;
}

const GROUP = 'font-bold uppercase text-[10px] tracking-[0.5px] text-[#111111]';

export const BottomHUD: React.FC<BottomHUDProps> = ({ orbitMode, onOrbitModeChange }) => {
  const [pressedKeys, setPressedKeys] = useState<Set<string>>(new Set());
  // gamepad status, shown only while a controller is present (src/gamepad.ts)
  const [pad, setPad] = useState<{ status: PadStatus; name: string | null }>({ status: 'none', name: null });
  useEffect(() => {
    const id = window.setInterval(() => {
      const { pad: p, status } = activePad();
      const name = p ? describePad(p) : null;
      setPad((prev) => (prev.status === status && prev.name === name ? prev : { status, name }));
    }, 300);
    return () => window.clearInterval(id);
  }, []);

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      // Direct mapping to standard WASDRF controls and Escape
      if (['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyR', 'KeyF', 'KeyO', 'Escape'].includes(e.code)) {
        setPressedKeys((prev) => {
          const next = new Set(prev);
          next.add(e.code);
          return next;
        });
      }
    };

    const handleKeyUp = (e: KeyboardEvent) => {
      if (['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyR', 'KeyF', 'KeyO', 'Escape'].includes(e.code)) {
        setPressedKeys((prev) => {
          const next = new Set(prev);
          next.delete(e.code);
          return next;
        });
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    window.addEventListener('keyup', handleKeyUp);

    return () => {
      window.removeEventListener('keydown', handleKeyDown);
      window.removeEventListener('keyup', handleKeyUp);
    };
  }, []);

  return (
    <div className="absolute bottom-[16px] left-[16px] z-20 flex pointer-events-none w-max max-w-[90%]">
      <div className="bg-white/95 border border-[#111111] px-4 py-2.5 shadow-[3px_3px_0px_rgba(0,0,0,1)] rounded-[4px] flex items-stretch gap-[20px] pointer-events-auto text-[#111111] font-sans">
        
        {/* Navigation Indicator Group */}
        <div className="flex flex-col items-start gap-1.5">
          <span className={GROUP}>
            Navigation
          </span>
          <div className="inline-flex gap-2 items-center">
            <span className={`key ${pressedKeys.has('KeyW') ? 'active' : ''}`}>W</span>
            <span className={`key ${pressedKeys.has('KeyA') ? 'active' : ''}`}>A</span>
            <span className={`key ${pressedKeys.has('KeyS') ? 'active' : ''}`}>S</span>
            <span className={`key ${pressedKeys.has('KeyD') ? 'active' : ''}`}>D</span>
          </div>
        </div>

        {/* Divider 1 */}
        <div className="border-l border-dashed border-[#cccccc] self-stretch my-0.5" />

        {/* Elevation Group */}
        <div className="flex flex-col items-start gap-1.5">
          <span className={GROUP}>
            Elevation
          </span>
          <div className="inline-flex gap-2 items-center">
            <span className={`key ${pressedKeys.has('KeyR') ? 'active' : ''}`}>R</span>
            <span className={`key ${pressedKeys.has('KeyF') ? 'active' : ''}`}>F</span>
          </div>
        </div>

        {/* Divider 2 */}
        <div className="border-l border-dashed border-[#cccccc] self-stretch my-0.5" />

        {/* Mouse: release the cursor (flight) */}
        <div className="flex flex-col items-start gap-1.5">
          <span className={GROUP}>
            Mouse
          </span>
          <div className="inline-flex gap-2 items-center">
            <span className={`key ${pressedKeys.has('Escape') ? 'active' : ''} align-middle`}>
              ESC
            </span>
          </div>
        </div>

        <div className="border-l border-dashed border-[#cccccc] self-stretch my-0.5" />

        {/* Orbit: drag to turn about the origin, wheel to zoom */}
        <div className="flex flex-col items-start gap-1.5">
          <span className={GROUP} title="Drag to turn the projection about the origin, wheel to zoom">
            Orbit
          </span>
          <button type="button" onClick={() => onOrbitModeChange(!orbitMode)} aria-pressed={orbitMode}
            title="Turn the projection about the origin with the mouse, like a 3-D model (O)"
            className={`key ${pressedKeys.has('KeyO') || orbitMode ? 'active' : ''}`}>
            O
          </button>
        </div>

        {pad.status !== 'none' && (
          <>
            <div className="border-l border-dashed border-[#cccccc] self-stretch my-0.5" />
            {/* gamepad: sticks fly, triggers rise and descend (README, section 10) */}
            <div className="flex flex-col items-start gap-1.5" data-hud="gamepad"
              title={pad.status === 'nonstandard'
                ? 'The browser did not apply the standard mapping to this controller. Use Chrome or Edge.'
                : pad.name ?? undefined}>
              <span className={GROUP}>Gamepad</span>
              <span className={'h-[21px] flex items-center text-[11px] ' + (pad.status === 'standard' ? 'text-green-700' : 'text-red-700')}>
                {pad.status === 'standard' ? (pad.name ?? 'controller connected') : 'controller without standard mapping'}
              </span>
            </div>
          </>
        )}
      </div>
    </div>
  );
};
