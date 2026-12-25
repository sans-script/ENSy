/** ENSy's own line icons, drawn on a 16-unit grid with thin strokes (1.3) and
 *  square ends, to match the ruled, print-like style of the interface (black
 *  rules, serif type). No icon library is used.
 *
 *  Corner rule for the framed icons: SVG rx is the radius of the stroke's centre
 *  line, so the outer edge the eye reads has radius rx + strokeWidth / 2. To be
 *  concentric with the 2 px corner of the 36 px button behind it (about 1.15 units
 *  on this grid), rx = 1.15 - 1.3 / 2 = 0.5. */
import { SVGProps } from 'react';

type IconProps = SVGProps<SVGSVGElement> & { size?: number };

function Icon({ size = 16, children, ...rest }: IconProps & { children: React.ReactNode }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.3}
      strokeLinecap="square"
      strokeLinejoin="round"
      aria-hidden="true"
      {...rest}
    >
      {children}
    </svg>
  );
}

/** Three ruled sliders with their knobs (controls). */
export const IconControls = (p: IconProps) => (
  <Icon {...p}>
    <path d="M2 4h12M2 8h12M2 12h12" />
    <rect x="4" y="2.5" width="2.2" height="3" rx="0.6" fill="white" />
    <rect x="9.5" y="6.5" width="2.2" height="3" rx="0.6" fill="white" />
    <rect x="6" y="10.5" width="2.2" height="3" rx="0.6" fill="white" />
  </Icon>
);

/** A point and its nearest neighbours (the neighbours inspector). */
export const IconNeighbours = (p: IconProps) => (
  <Icon {...p}>
    <circle cx="8" cy="8" r="1.6" fill="currentColor" stroke="none" />
    <path d="M8 8 3.5 4M8 8l5-1.5M8 8l-1 5.5M8 8l4 4" strokeWidth={0.9} />
    <circle cx="3.5" cy="4" r="1.1" fill="white" />
    <circle cx="13" cy="6.5" r="1.1" fill="white" />
    <circle cx="7" cy="13.5" r="1.1" fill="white" />
    <circle cx="12" cy="12" r="1.1" fill="white" />
  </Icon>
);

/** A small table (the co-ranking metrics panel). */
export const IconMetrics = (p: IconProps) => (
  <Icon {...p}>
    <rect x="1.8" y="2.5" width="12.4" height="11" rx="0.5" />
    <path d="M1.8 6h12.4M6 6v7.5M1.8 9.75h12.4" strokeWidth={0.9} />
  </Icon>
);

/** A tray with an arrow coming in (import). */
export const IconImport = (p: IconProps) => (
  <Icon {...p}>
    <path d="M2 10v4h12v-4" />
    <path d="M8 1.8v8.4M5 7.3l3 3 3-3" />
  </Icon>
);

/** Window frame with one region filled: the side bar, the panel or the inspector. */
const Frame = ({ region, ...p }: IconProps & { region: 'left' | 'bottom' | 'right' }) => {
  const clip = `frame-${region}`;
  return (
    <Icon {...p}>
      <defs>
        <clipPath id={clip}><rect x="1.8" y="2.5" width="12.4" height="11" rx="0.5" /></clipPath>
      </defs>
      <g clipPath={`url(#${clip})`}>
        {region === 'left' && <rect x="1.8" y="2.5" width="4" height="11" fill="currentColor" stroke="none" />}
        {region === 'right' && <rect x="10.2" y="2.5" width="4" height="11" fill="currentColor" stroke="none" />}
        {region === 'bottom' && <rect x="1.8" y="9.5" width="12.4" height="4" fill="currentColor" stroke="none" />}
      </g>
      <rect x="1.8" y="2.5" width="12.4" height="11" rx="0.5" />
    </Icon>
  );
};
export const IconSideBar = (p: IconProps) => <Frame region="left" {...p} />;
export const IconPanel = (p: IconProps) => <Frame region="bottom" {...p} />;
export const IconInspector = (p: IconProps) => <Frame region="right" {...p} />;

/** Four corners (full screen). */
export const IconFullScreen = (p: IconProps) => (
  <Icon {...p}>
    <path d="M2 6V2h4M10 2h4v4M14 10v4h-4M6 14H2v-4" />
  </Icon>
);

/** Four corners pointing inward (leave the maximised view). */
export const IconRestore = (p: IconProps) => (
  <Icon {...p}>
    <path d="M6 2v4H2M10 2v4h4M14 10h-4v4M2 10h4v4" />
  </Icon>
);

/** Orbit: an ellipse around a centre point (rotate the view with the mouse). */
export const IconOrbit = (p: IconProps) => (
  <Icon {...p}>
    <ellipse cx="8" cy="8" rx="6" ry="3" />
    <path d="M12.5 3.5l1.5 1.4-2 .6" />
    <circle cx="8" cy="8" r="1" fill="currentColor" stroke="none" />
  </Icon>
);

/** A framed picture: mountains and a sun (export a figure). */
export const IconFigure = (p: IconProps) => (
  <Icon {...p}>
    <rect x="2" y="3" width="12" height="10" rx="0.5" />
    <path d="M2.5 12l3.5-4 3 3 2-2 2.5 3" />
    <circle cx="10.5" cy="6" r="1" />
  </Icon>
);

/** Magnifier (command box). */
export const IconSearch = (p: IconProps) => (
  <Icon {...p}>
    <circle cx="6.8" cy="6.8" r="4.3" />
    <path d="m10 10 4 4" />
  </Icon>
);

/** Close and new-tab marks. */
export const IconClose = (p: IconProps) => (
  <Icon {...p}>
    <path d="m4 4 8 8M12 4l-8 8" />
  </Icon>
);
export const IconPlus = (p: IconProps) => (
  <Icon {...p}>
    <path d="M8 3v10M3 8h10" />
  </Icon>
);

/** A small scatter of points in three colours, as in the viewer (tab glyph). */
export const IconProjection = (p: IconProps) => (
  <Icon {...p}>
    <rect x="1.8" y="1.8" width="12.4" height="12.4" rx="0.5" strokeWidth={1} />
    <circle cx="5" cy="5.5" r="1.3" fill="#4338ca" stroke="none" />
    <circle cx="10.5" cy="5" r="1.3" fill="#a16207" stroke="none" />
    <circle cx="7.5" cy="10.5" r="1.3" fill="#be185d" stroke="none" />
    <circle cx="11.5" cy="11" r="1.3" fill="#4338ca" stroke="none" />
  </Icon>
);

/** Open-menu mark of the selectors. */
export const IconChevronDown = (p: IconProps) => (
  <Icon {...p}>
    <path d="M4 6.2 8 10.2l4-4" strokeWidth={1.5} strokeLinecap="butt" />
  </Icon>
);
