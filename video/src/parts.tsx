import React from "react";
import { AbsoluteFill, Easing, interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";
import { CREAM, DISPLAY, HOT, MONO } from "./theme";
import { BEAT, FPS, SCENES } from "./timeline";

export const ease = Easing.bezier(0.16, 1, 0.3, 1);

export const ramp = (frame: number, from: number, frames: number, easing = ease) =>
  interpolate(frame, [from, from + frames], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing,
  });

export const pop = (frame: number, from: number, damping = 14) =>
  spring({
    frame: frame - from,
    fps: FPS,
    config: { damping, stiffness: 190, mass: 0.7 },
  });

export const pulse = (frame: number, everyBeats = 1) => {
  const since = frame % (BEAT * everyBeats);
  return Math.exp(-since / 9) * Math.min(1, since / 2 + 0.4);
};

export const heartbeat = (frame: number) => {
  const since = frame % (BEAT * 2);
  const dub = since - 0.26 * FPS;
  return Math.exp(-since / 8) + (dub > 0 ? 0.65 * Math.exp(-dub / 9) : 0);
};

export const Words: React.FC<{
  readonly text: string;
  readonly from: number;
  readonly frames?: number;
  readonly size: number;
  readonly color: string;
  readonly accent?: Record<string, string>;
  readonly align?: "left" | "center";
  readonly weight?: number;
  readonly leading?: number;
}> = ({
  text,
  from,
  frames = 30,
  size,
  color,
  accent = {},
  align = "left",
  weight = 800,
  leading = 1.02,
}) => {
  const frame = useCurrentFrame();
  const words = text.split(" ");
  let before = 0;
  return (
    <div
      style={{
        fontFamily: DISPLAY,
        fontWeight: weight,
        fontSize: size,
        lineHeight: leading,
        letterSpacing: "-0.035em",
        color,
        textAlign: align,
      }}
    >
      {words.map((word, i) => {
        const at = from + (before / text.length) * frames;
        before += word.length + 1;
        const rise = pop(frame, at, 18);
        return (
          <React.Fragment key={i}>
            <span
              style={{
                display: "inline-block",
                overflow: "hidden",
                padding: "0.12em 0.05em 0.16em",
                margin: "-0.12em -0.05em -0.16em",
                verticalAlign: "top",
              }}
            >
              <span
                style={{
                  display: "inline-block",
                  translate: `0px ${(1 - rise) * 118}%`,
                  rotate: `${(1 - rise) * 5}deg`,
                  transformOrigin: "0 100%",
                  color: accent[word] ?? color,
                  opacity: frame < at ? 0 : 1,
                }}
              >
                {word}
              </span>
            </span>
            {i < words.length - 1 ? " " : ""}
          </React.Fragment>
        );
      })}
    </div>
  );
};

export const Label: React.FC<{
  readonly children: React.ReactNode;
  readonly color: string;
  readonly size?: number;
  readonly style?: React.CSSProperties;
}> = ({ children, color, size = 28, style }) => (
  <div
    style={{
      fontFamily: MONO,
      fontWeight: 600,
      fontSize: size,
      color,
      letterSpacing: "0.01em",
      whiteSpace: "pre",
      fontVariantNumeric: "tabular-nums",
      ...style,
    }}
  >
    {children}
  </div>
);

export const Header: React.FC<{
  readonly left: string;
  readonly right: string;
  readonly color: string;
}> = ({ left, right, color }) => {
  const shown = ramp(useCurrentFrame(), 8, 30);
  return (
    <div
      style={{
        position: "absolute",
        top: 56,
        left: 96,
        right: 96,
        display: "flex",
        alignItems: "center",
        gap: 32,
        opacity: shown,
      }}
    >
      <Label color={color}>{left}</Label>
      <div
        style={{
          flex: 1,
          height: 3,
          background: color,
          opacity: 0.35,
          scale: `${shown} 1`,
          transformOrigin: "0 50%",
        }}
      />
      <Label color={color}>{right}</Label>
    </div>
  );
};

export const RmbgDrop: React.FC<{
  readonly height: number;
  readonly fill: string;
  readonly line: string;
  readonly split?: number;
  readonly beat?: number;
}> = ({ height, fill, line, split = 0.52, beat = 0 }) => {
  const cutX = 12 + split * 76;
  return (
    <svg
      viewBox="0 0 100 128"
      height={height}
      width={(height * 100) / 128}
      style={{ display: "block", overflow: "visible", scale: `${1 + 0.06 * beat}` }}
    >
      <defs>
        <clipPath id="rmbg-drop-clip">
          <path d="M50 3 C57 30 89 55 89 85 A39 39 0 1 1 11 85 C11 55 43 30 50 3 Z" />
        </clipPath>
        <pattern id="rmbg-drop-checker" width="16" height="16" patternUnits="userSpaceOnUse">
          <rect width="16" height="16" fill={fill} fillOpacity="0.16" />
          <rect width="8" height="8" fill={line} fillOpacity="0.72" />
          <rect x="8" y="8" width="8" height="8" fill={line} fillOpacity="0.72" />
        </pattern>
      </defs>
      <g clipPath="url(#rmbg-drop-clip)">
        <rect x="0" y="0" width="100" height="128" fill="url(#rmbg-drop-checker)" />
        <rect x="0" y="0" width={cutX} height="128" fill={fill} />
        <rect x={cutX - 2.4} y="0" width="4.8" height="128" fill={line} />
      </g>
      <path
        d="M50 3 C57 30 89 55 89 85 A39 39 0 1 1 11 85 C11 55 43 30 50 3 Z"
        fill="none"
        stroke={fill}
        strokeWidth="4"
      />
    </svg>
  );
};

export const Checkerboard: React.FC<{
  readonly variant: "dark" | "light";
  readonly cell?: number;
  readonly style?: React.CSSProperties;
}> = ({ variant, cell = 20, style }) => {
  const a = variant === "dark" ? "#160C10" : "#EAE0CE";
  const b = variant === "dark" ? "#26161C" : "#FBF5E9";
  return (
    <div
      style={{
        position: "absolute",
        inset: 0,
        backgroundColor: a,
        backgroundImage: `linear-gradient(45deg, ${b} 25%, transparent 25%), linear-gradient(-45deg, ${b} 25%, transparent 25%), linear-gradient(45deg, transparent 75%, ${b} 75%), linear-gradient(-45deg, transparent 75%, ${b} 75%)`,
        backgroundSize: `${cell * 2}px ${cell * 2}px`,
        backgroundPosition: `0 0, 0 ${cell}px, ${cell}px ${-cell}px, ${-cell}px 0px`,
        ...style,
      }}
    />
  );
};

export const ScanLine: React.FC<{
  readonly progress: number;
  readonly height: number | string;
  readonly color?: string;
  readonly handle?: boolean;
}> = ({ progress, height, color = HOT, handle = true }) => (
  <div
    style={{
      position: "absolute",
      top: 0,
      bottom: 0,
      left: `${progress * 100}%`,
      width: 4,
      marginLeft: -2,
      height,
      background: color,
      boxShadow: `0 0 22px 4px rgba(255, 59, 82, 0.72), 0 0 4px 1px ${CREAM}`,
      pointerEvents: "none",
    }}
  >
    {handle ? (
      <div
        style={{
          position: "absolute",
          top: "50%",
          left: "50%",
          width: 34,
          height: 34,
          marginLeft: -17,
          marginTop: -17,
          borderRadius: 999,
          background: CREAM,
          border: `4px solid ${color}`,
          boxShadow: "0 4px 16px rgba(13,7,9,0.45)",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          gap: 3,
        }}
      >
        <div style={{ width: 3, height: 12, borderRadius: 2, background: color }} />
        <div style={{ width: 3, height: 12, borderRadius: 2, background: color }} />
      </div>
    ) : null}
  </div>
);

const REVEAL_FRAMES = 30;
const FALL_FRAMES = 17;

const blob = (frame: number, radius: number, cx: number, cy: number) => {
  const points = Array.from({ length: 90 }, (_, i) => {
    const angle = (i / 90) * Math.PI * 2;
    const wobble =
      1 +
      0.05 * Math.sin(angle * 5 + frame * 0.22) +
      0.035 * Math.sin(angle * 8 - frame * 0.31);
    return `${(cx + Math.cos(angle) * radius * wobble).toFixed(1)}px ${(
      cy +
      Math.sin(angle) * radius * wobble
    ).toFixed(1)}px`;
  });
  return `polygon(${points.join(",")})`;
};

export const Splash: React.FC<{
  readonly background: string;
  readonly first?: boolean;
  readonly children: React.ReactNode;
}> = ({ background, first = false, children }) => {
  const frame = useCurrentFrame();
  const { width, height } = useVideoConfig();
  const grown = interpolate(frame, [0, REVEAL_FRAMES], [0.03, 1.25], {
    extrapolateRight: "clamp",
    easing: Easing.bezier(0.6, 0.02, 0.25, 1),
  });
  const hidden = !first && frame < REVEAL_FRAMES;
  return (
    <AbsoluteFill
      style={{
        background,
        overflow: "hidden",
        clipPath: hidden
          ? blob(frame, grown * Math.hypot(width, height) * 0.5, width / 2, height / 2)
          : undefined,
      }}
    >
      {children}
    </AbsoluteFill>
  );
};

export const FallingDrops: React.FC<{ readonly colors: Record<string, string> }> = ({
  colors,
}) => {
  const frame = useCurrentFrame();
  const { width, height } = useVideoConfig();
  const next = SCENES.slice(1).find(
    ({ from }) => frame >= from - FALL_FRAMES && frame < from + 3,
  );
  if (!next) return null;
  const fallen = Math.min(1, (frame - next.from + FALL_FRAMES) / FALL_FRAMES);
  const y = interpolate(fallen * fallen, [0, 1], [-160, height / 2 - 40]);
  return (
    <div
      style={{
        position: "absolute",
        left: width / 2 - 39,
        top: y - 62,
        scale: `${1 - 0.12 * fallen} ${1 + 0.35 * fallen}`,
      }}
    >
      <svg
        viewBox="0 0 100 128"
        width={78}
        height={100}
        style={{ display: "block", filter: "drop-shadow(0 0 1px rgba(0,0,0,.35))" }}
      >
        <path
          d="M50 3 C57 30 89 55 89 85 A39 39 0 1 1 11 85 C11 55 43 30 50 3 Z"
          fill={colors[next.id]}
        />
      </svg>
    </div>
  );
};

export const Footnote: React.FC<{
  readonly children: string;
  readonly color?: string;
}> = ({ children, color = CREAM }) => (
  <Label
    color={color}
    size={24}
    style={{
      position: "absolute",
      bottom: 48,
      left: 96,
      opacity: 0.72 * ramp(useCurrentFrame(), 24, 30),
    }}
  >
    {children}
  </Label>
);
