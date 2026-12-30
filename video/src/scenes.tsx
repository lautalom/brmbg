import { Video } from "@remotion/media";
import React from "react";
import { AbsoluteFill, Img, interpolate, staticFile, useCurrentFrame } from "remotion";
import { Blood } from "./Blood";
import {
  Checkerboard,
  Footnote,
  Header,
  Label,
  RmbgDrop,
  ScanLine,
  Splash,
  Words,
  ease,
  heartbeat,
  pop,
  pulse,
  ramp,
} from "./parts";
import { BLUSH, CREAM, CRIMSON, DISPLAY, HOT, INK, MONO } from "./theme";
import { BEAT, FPS, linesOf, loudnessAt, sceneFrames, useFilmFrame } from "./timeline";

export const BACKGROUND = {
  hook: INK,
  title: CREAM,
  size: CRIMSON,
  photo: INK,
  race: CREAM,
  network: INK,
  modes: CRIMSON,
  end: INK,
} as const;

export const HookScene: React.FC = () => {
  const frame = useCurrentFrame();
  const film = useFilmFrame("hook");
  const [look, claim] = linesOf("hook");
  const loud = loudnessAt(film);
  const total = sceneFrames("hook");
  const arrive = ramp(frame, 0, 50);
  const sweep = interpolate(frame, [look.from + 6, look.from + 126], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: ease,
  });
  const cardPop = pop(frame, 6, 15);
  const zoom = 1 + 0.04 * ramp(frame, look.from, total - look.from);
  const scanVisible = frame >= look.from && sweep < 0.995;

  return (
    <Splash background={BACKGROUND.hook} first>
      <Blood
        time={frame / FPS + 3}
        voice={loud}
        tear={0}
        pulse={heartbeat(frame)}
        zoom={interpolate(arrive, [0, 1], [1.4, 0.72])}
        glow={0.55 * arrive}
        shift={[0, 0.16]}
      />
      <AbsoluteFill
        style={{
          background:
            "radial-gradient(circle at 50% 42%, rgba(13,7,9,0.22) 0%, rgba(13,7,9,0.72) 72%, rgba(13,7,9,0.90) 100%)",
        }}
      />

      <div
        style={{
          position: "absolute",
          left: (1920 - 980) / 2,
          top: 72,
          width: 980,
          height: 696,
          borderRadius: 28,
          overflow: "hidden",
          border: "2px solid rgba(250,241,223,0.16)",
          boxShadow: "0 40px 100px rgba(0,0,0,0.65)",
          scale: `${0.92 + 0.08 * cardPop}`,
          opacity: Math.min(1, cardPop * 1.4),
        }}
      >
        <Img
          src={staticFile("media/lion_orig.jpg")}
          style={{
            width: "100%",
            height: "100%",
            objectFit: "cover",
            objectPosition: "50% 35%",
            scale: `${zoom}`,
          }}
        />

        <div
          style={{
            position: "absolute",
            inset: 0,
            clipPath: `inset(0 ${(1 - sweep) * 100}% 0 0)`,
          }}
        >
          <Checkerboard variant="dark" cell={22} />
          <div
            style={{
              position: "absolute",
              inset: 0,
              background:
                "radial-gradient(circle at 50% 58%, rgba(190,17,48,0.22) 0%, rgba(13,7,9,0.0) 68%)",
            }}
          />
          <Img
            src={staticFile("media/lion_cut.png")}
            style={{
              position: "absolute",
              inset: 0,
              width: "100%",
              height: "100%",
              objectFit: "cover",
              objectPosition: "50% 35%",
              scale: `${zoom}`,
              filter: "drop-shadow(0 18px 38px rgba(0,0,0,0.65))",
            }}
          />
        </div>

        {scanVisible ? <ScanLine progress={sweep} height="100%" /> : null}

        <div
          style={{
            position: "absolute",
            top: 22,
            left: 24,
            background: "rgba(13,7,9,0.72)",
            border: "1px solid rgba(255,59,82,0.45)",
            borderRadius: 999,
            padding: "8px 18px",
            opacity: ramp(frame, look.from + 12, 16),
          }}
        >
          <Label color={CREAM} size={20}>
            brmbg · 79.4 ms GPU · IoU 0.9995
          </Label>
        </div>
      </div>

      <div
        style={{
          position: "absolute",
          bottom: 78,
          left: 72,
          right: 72,
          height: 160,
          display: "flex",
          justifyContent: "center",
          alignItems: "center",
        }}
      >
        {frame < claim.from - 6 ? (
          <Words
            text={look.show}
            from={look.from}
            frames={Math.max(14, look.frames)}
            size={124}
            color={CREAM}
            align="center"
          />
        ) : (
          <Words
            text={claim.show}
            from={claim.from}
            frames={Math.max(24, claim.frames * 0.84)}
            size={72}
            color={CREAM}
            accent={{ "802": HOT, kilobyte: HOT }}
            align="center"
          />
        )}
      </div>
    </Splash>
  );
};

export const TitleScene: React.FC = () => {
  const frame = useCurrentFrame();
  const [name, what] = linesOf("title");
  const wipe = ramp(frame, 88, 120);
  const stripY = (1 - pop(frame, 52, 16)) * 120;

  return (
    <Splash background={BACKGROUND.title}>
      <div
        style={{
          position: "absolute",
          right: -120,
          top: -80,
          width: 720,
          height: 720,
          rotate: "-12deg",
          opacity: 0.08 * ramp(frame, 10, 48),
          translate: `0px ${interpolate(frame, [0, 324], [24, -24])}px`,
          backgroundImage: `linear-gradient(45deg, ${CRIMSON} 25%, transparent 25%), linear-gradient(-45deg, ${CRIMSON} 25%, transparent 25%), linear-gradient(45deg, transparent 75%, ${CRIMSON} 75%), linear-gradient(-45deg, transparent 75%, ${CRIMSON} 75%)`,
          backgroundSize: "144px 144px",
          backgroundPosition: "0 0, 0 72px, 72px -72px, -72px 0px",
          borderRadius: 48,
        }}
      />

      <Header left="ISNet-FP16" right="v0.1.0" color={INK} />

      <div
        style={{
          position: "absolute",
          left: 96,
          top: 204,
          display: "flex",
          alignItems: "flex-end",
          gap: 38,
        }}
      >
        <div style={{ translate: `0px ${(1 - pop(frame, 14, 11)) * -420}px` }}>
          <RmbgDrop
            height={208}
            fill={CRIMSON}
            line={CREAM}
            split={0.5 + 0.28 * Math.sin(frame * 0.05)}
            beat={pulse(frame)}
          />
        </div>
        <div
          style={{
            fontFamily: DISPLAY,
            fontWeight: 800,
            fontSize: 256,
            letterSpacing: "-0.055em",
            lineHeight: 0.92,
            display: "flex",
          }}
        >
          {[...name.show].map((letter, i) => (
            <span
              key={i}
              style={{
                color: i < 1 ? CRIMSON : INK,
                display: "inline-block",
                translate: `0px ${(1 - pop(frame, name.from - 10 + i * 2.4, 13)) * 280}px`,
                opacity: ramp(frame, name.from - 10 + i * 2.4, 6),
              }}
            >
              {letter}
            </span>
          ))}
        </div>
      </div>

      <div style={{ position: "absolute", left: 100, right: 96, top: 468, whiteSpace: "nowrap" }}>
        <Words
          text={what.show}
          from={what.from - 6}
          frames={Math.max(24, what.frames * 0.8)}
          size={74}
          color={INK}
          weight={700}
        />
      </div>

      <div
        style={{
          position: "absolute",
          left: 96,
          right: 96,
          bottom: 72,
          height: 360,
          display: "grid",
          gridTemplateColumns: "1fr 1fr 1fr",
          gap: 24,
          translate: `0px ${stripY}px`,
          opacity: ramp(frame, 52, 22),
        }}
      >
        {(
          [
            ["portrait", "media/portrait_orig.jpg", "media/portrait_cut.png", "50% 20%", "01_portrait"],
            ["car", "media/car_orig.jpg", "media/car_cut.png", "50% 55%", "02_product"],
            ["lion", "media/lion_orig.jpg", "media/lion_cut.png", "50% 35%", "03_pet"],
          ] as const
        ).map(([key, orig, cut, pos, caption], idx) => {
          const panelWipe = interpolate(wipe, [idx * 0.08, 0.72 + idx * 0.08], [0, 1], {
            extrapolateLeft: "clamp",
            extrapolateRight: "clamp",
          });
          return (
            <div
              key={key}
              style={{
                position: "relative",
                borderRadius: 20,
                overflow: "hidden",
                border: "2px solid rgba(13,7,9,0.14)",
                boxShadow: "0 18px 42px rgba(13,7,9,0.14)",
              }}
            >
              <Img
                src={staticFile(orig)}
                style={{ width: "100%", height: "100%", objectFit: "cover", objectPosition: pos }}
              />
              <div
                style={{
                  position: "absolute",
                  inset: 0,
                  clipPath: `inset(0 ${(1 - panelWipe) * 100}% 0 0)`,
                }}
              >
                <Checkerboard variant="light" cell={14} />
                <Img
                  src={staticFile(cut)}
                  style={{
                    position: "absolute",
                    inset: 0,
                    width: "100%",
                    height: "100%",
                    objectFit: "cover",
                    objectPosition: pos,
                  }}
                />
              </div>
              {panelWipe > 0.01 && panelWipe < 0.99 ? (
                <ScanLine progress={panelWipe} height="100%" color={CRIMSON} handle={false} />
              ) : null}
              <div
                style={{
                  position: "absolute",
                  bottom: 14,
                  left: 14,
                  background: "rgba(13,7,9,0.78)",
                  padding: "6px 12px",
                  borderRadius: 8,
                }}
              >
                <Label color={CREAM} size={18}>
                  {caption}
                </Label>
              </div>
            </div>
          );
        })}
      </div>
    </Splash>
  );
};

const REMBG_MB = 342.2;
const OURS_MB = 820818 / 1048576;
const SQUARE = 832;
const OURS_SQUARE = SQUARE * Math.sqrt(OURS_MB / REMBG_MB);
const LLVMLITE_MB = 111.9;
const PACKAGE_ROWS: [string, number][][] = [
  [
    ["onnxruntime", 79.4],
    ["scipy", 69.7],
  ],
  [
    ["numpy", 21.6],
    ["numba", 17.6],
    ["onnx", 16.6],
  ],
  [
    ["pillow", 12.0],
    ["everything else", 13.4],
  ],
];

export const SizeScene: React.FC = () => {
  const frame = useCurrentFrame();
  const [theirs, ours] = linesOf("size");
  const firstWidth = (SQUARE * LLVMLITE_MB) / REMBG_MB;
  const restWidth = SQUARE - firstWidth;
  const restMb = REMBG_MB - LLVMLITE_MB;
  const dim = 1 - 0.55 * ramp(frame, ours.from - 10, 24);
  let index = 0;

  const tile = (name: string, mb: number, width: number, height: number) => {
    const shown = pop(frame, 18 + index++ * 5, 16);
    const fontSize =
      name === "llvmlite"
        ? 52
        : name === "onnxruntime" || name === "scipy"
          ? 34
          : Math.min(26, Math.max(17, width / (name.length * 0.72)));
    const showMb = width > 120 && height > 120;
    return (
      <div key={name} style={{ width, height, padding: 3, boxSizing: "border-box" }}>
        <div
          style={{
            width: "100%",
            height: "100%",
            background: name === "llvmlite" ? INK : "#2A0D14",
            scale: `${shown}`,
            color: CREAM,
            display: "flex",
            flexDirection: "column",
            justifyContent: "center",
            alignItems: "center",
            overflow: "hidden",
            gap: 8,
            fontFamily: name === "llvmlite" ? DISPLAY : MONO,
            fontWeight: name === "llvmlite" ? 800 : 600,
            fontSize,
            letterSpacing: name === "llvmlite" ? "-0.03em" : 0,
            textAlign: "center",
            padding: 8,
            boxSizing: "border-box",
          }}
        >
          <div>{name}</div>
          {showMb ? (
            <Label color={BLUSH} size={name === "llvmlite" ? 28 : 22}>
              {mb.toFixed(1)} MB
            </Label>
          ) : null}
        </div>
      </div>
    );
  };

  const land = pop(frame, ours.from - 8, 10);

  return (
    <Splash background={BACKGROUND.size}>
      <div
        style={{
          position: "absolute",
          left: 96,
          top: 112,
          width: SQUARE,
          height: SQUARE,
          display: "flex",
          opacity: dim,
          scale: `${1 + 0.006 * pulse(frame)}`,
        }}
      >
        {tile("llvmlite", LLVMLITE_MB, firstWidth, SQUARE)}
        <div style={{ width: restWidth }}>
          {PACKAGE_ROWS.map((row, i) => {
            const mb = row.reduce((sum, [, size]) => sum + size, 0);
            const rowH = (SQUARE * mb) / restMb;
            return (
              <div key={i} style={{ display: "flex", height: rowH }}>
                {row.map(([name, size]) => tile(name, size, (restWidth * size) / mb, rowH))}
              </div>
            );
          })}
        </div>
      </div>

      <div style={{ position: "absolute", left: 1004, top: 148, whiteSpace: "nowrap", opacity: dim }}>
        <Words text="Python rembg" from={theirs.from} size={74} color={BLUSH} weight={700} />
        <Words
          text={`${Math.round(ramp(frame, theirs.from + 18, 104) * 342)} MB`}
          from={theirs.from + 12}
          size={198}
          color={CREAM}
          leading={1}
        />
      </div>

      <div style={{ position: "absolute", left: 1004, top: 518, whiteSpace: "nowrap" }}>
        <Words text="brmbg" from={ours.from - 6} size={74} color={BLUSH} weight={700} />
        <Words text="0.78 MB" from={ours.from + 2} size={198} color={CREAM} leading={1} />
      </div>

      <div
        style={{
          position: "absolute",
          left: 1010,
          top: 838,
          display: "flex",
          alignItems: "center",
          gap: 24,
          opacity: ramp(frame, ours.from - 8, 4),
        }}
      >
        <div
          style={{
            width: OURS_SQUARE,
            height: OURS_SQUARE,
            background: CREAM,
            translate: `0px ${(1 - land) * -760}px`,
            boxShadow: `0 0 0 ${10 * pulse(frame)}px rgba(250,241,223,.25)`,
          }}
        />
        <Label color={CREAM} size={26} style={{ opacity: ramp(frame, ours.from + 12, 20) }}>
          the same scale. Mac 0.78 MB, Linux 1.15 MB.
        </Label>
      </div>

      <Footnote>
        Install size, by area. Model weights are separate: 170 MB FP32 vs 84 MB FP16.
      </Footnote>
    </Splash>
  );
};

const COMMAND = "brmbg --model isnet.fp16.rmbg --in photo.jpg --out cut.png";
const ENTER = 2.4 * BEAT;
const SINGLE_IMAGE_MS: [string, number][] = [
  ["brmbg (Metal, Mac)", 86],
  ["brmbg (Vulkan, Linux)", 286],
  ["rembg (CoreML)", 204],
  ["rembg (CPU)", 702],
];
const AXIS_MS = 760;
const FIRST_RESULT_FRAME = ENTER + (86 / 1000) * FPS;

export const PhotoScene: React.FC = () => {
  const frame = useCurrentFrame();
  const typed = COMMAND.slice(
    0,
    Math.floor(
      interpolate(frame, [14, ENTER - 8], [0, COMMAND.length], {
        extrapolateLeft: "clamp",
        extrapolateRight: "clamp",
      }),
    ),
  );
  const elapsedMs = Math.max(0, ((frame - ENTER) / FPS) * 1000);
  const slam = pop(frame, FIRST_RESULT_FRAME, 11);
  const carWipe = ramp(frame, FIRST_RESULT_FRAME + 10, 64);

  return (
    <Splash background={BACKGROUND.photo}>
      <Header left="launch and single photo" right="Mac and Linux" color={CREAM} />

      <Label color={CREAM} size={30} style={{ position: "absolute", left: 96, top: 126 }}>
        <span style={{ color: HOT }}>$ </span>
        {typed}
        <span
          style={{
            background: CREAM,
            opacity: frame % 30 < 16 && frame < ENTER ? 1 : 0,
          }}
        >
          {" "}
        </span>
      </Label>

      <div
        style={{
          position: "absolute",
          left: 92,
          right: 96,
          top: 196,
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          opacity: frame >= FIRST_RESULT_FRAME ? 1 : 0,
        }}
      >
        <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
          <div
            style={{
              fontFamily: DISPLAY,
              fontWeight: 800,
              fontSize: 290,
              letterSpacing: "-0.06em",
              lineHeight: 0.88,
              color: HOT,
              scale: `${0.72 + 0.28 * slam}`,
              transformOrigin: "0 60%",
              whiteSpace: "nowrap",
            }}
          >
            86 ms
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 18 }}>
            <div
              style={{
                background: "rgba(255,59,82,0.16)",
                border: "1.5px solid rgba(255,59,82,0.5)",
                borderRadius: 999,
                padding: "8px 18px",
              }}
            >
              <Label color={BLUSH} size={23}>
                cold start: 110 ms Mac
              </Label>
            </div>
            <Label color={CREAM} size={21} style={{ opacity: 0.72 }}>
              Linux: 350 ms · CPU: 1,316 ms · CoreML: 6,633 ms
            </Label>
          </div>
        </div>

        <div
          style={{
            position: "relative",
            width: 570,
            height: 380,
            borderRadius: 22,
            overflow: "hidden",
            border: "2px solid rgba(250,241,223,0.18)",
            boxShadow: "0 24px 70px rgba(0,0,0,0.55)",
            scale: `${0.9 + 0.1 * slam}`,
          }}
        >
          <Img
            src={staticFile("media/car_orig.jpg")}
            style={{ width: "100%", height: "100%", objectFit: "cover" }}
          />
          <div
            style={{
              position: "absolute",
              inset: 0,
              clipPath: `inset(0 ${(1 - carWipe) * 100}% 0 0)`,
            }}
          >
            <Checkerboard variant="dark" cell={16} />
            <Img
              src={staticFile("media/car_cut.png")}
              style={{
                position: "absolute",
                inset: 0,
                width: "100%",
                height: "100%",
                objectFit: "cover",
              }}
            />
          </div>
          {carWipe > 0.01 && carWipe < 0.99 ? (
            <ScanLine progress={carWipe} height="100%" handle={false} />
          ) : null}
          <div
            style={{
              position: "absolute",
              bottom: 14,
              right: 14,
              background: "rgba(13,7,9,0.78)",
              padding: "6px 14px",
              borderRadius: 8,
            }}
          >
            <Label color={CREAM} size={20}>
              78.5 ms GPU · IoU 0.9996
            </Label>
          </div>
        </div>
      </div>

      <div
        style={{
          position: "absolute",
          left: 96,
          right: 96,
          top: 626,
          display: "flex",
          flexDirection: "column",
          gap: 16,
        }}
      >
        {SINGLE_IMAGE_MS.map(([name, ms], i) => {
          const isOurs = i < 2;
          const color = isOurs ? HOT : CREAM;
          const waiting = elapsedMs < ms;
          const barVal = Math.min(elapsedMs, ms);
          return (
            <div
              key={name}
              style={{
                display: "flex",
                alignItems: "center",
                height: 62,
                opacity: ramp(frame, 20 + i * 5, 20),
              }}
            >
              <Label color={color} size={29} style={{ width: 516 }}>
                {name}
              </Label>
              <div
                style={{
                  width: Math.max(6, (barVal / AXIS_MS) * 1000),
                  height: 50,
                  background: color,
                  opacity: waiting ? 0.55 : 1,
                  borderRadius: 8,
                }}
              />
              <Label
                color={color}
                size={34}
                style={{ marginLeft: 24, opacity: elapsedMs > 0 ? 1 : 0 }}
              >
                {Math.round(barVal).toLocaleString("en-US")} ms
              </Label>
            </div>
          );
        })}
      </div>

      <Footnote>
        Medians across 5 photos up to 4K (--bench delta-skip). Apple M6 (Metal) and AMD Radeon 890M (Vulkan).
      </Footnote>
    </Splash>
  );
};

const VIDEO_FPS_BARS: [string, number][] = [
  ["brmbg, Mac (skip)", 17.21],
  ["brmbg, Mac (full)", 11.9],
  ["brmbg, Linux (skip)", 8.24],
  ["rembg CoreML (Mac)", 6.05],
  ["rembg CPU (Mac)", 1.48],
];
const VIDEO_AXIS = 18.5;

const VIDEO_MEMORY_BARS: [string, number][] = [
  ["brmbg (Linux)", 169],
  ["brmbg (Mac)", 409],
  ["rembg CPU (Mac)", 3147],
];
const MEM_AXIS = 3350;

export const RaceScene: React.FC = () => {
  const frame = useCurrentFrame();
  const [intro, delta, verdict] = linesOf("race");
  const vidStart = Math.round(1.5 * BEAT);
  const clipFrame = frame >= vidStart ? (frame - vidStart) % 360 : 0;
  const isSceneCut = frame >= vidStart && Math.abs(clipFrame - 120) < 28;
  const isKeyframe = isSceneCut || Math.floor(clipFrame / 2) % 15 === 0;
  const wipe = 0.5 + 0.3 * Math.sin((frame - vidStart) * 0.032);
  const barGo = delta.from - 6;

  return (
    <Splash background={BACKGROUND.race}>
      <Header left="300 frames, 1080p" right="temporal delta skip" color={INK} />

      <div
        style={{
          position: "absolute",
          left: 96,
          right: 96,
          top: 116,
          height: 120,
          display: "flex",
          alignItems: "center",
          whiteSpace: "nowrap",
        }}
      >
        {frame < delta.from - 4 ? (
          <Words
            text={intro.show}
            from={intro.from}
            frames={Math.max(20, intro.frames * 0.85)}
            size={84}
            color={INK}
          />
        ) : frame < verdict.from - 4 ? (
          <Words
            text={delta.show}
            from={delta.from}
            frames={Math.max(20, delta.frames * 0.82)}
            size={74}
            color={INK}
            accent={{ GPU: CRIMSON }}
          />
        ) : (
          <Words
            text={verdict.show}
            from={verdict.from}
            frames={Math.max(20, verdict.frames * 0.82)}
            size={84}
            color={INK}
            accent={{ "17.2": CRIMSON, "FPS.": CRIMSON, "7.7x": CRIMSON }}
          />
        )}
      </div>

      <div
        style={{
          position: "absolute",
          left: 96,
          right: 96,
          top: 268,
          height: 680,
          display: "flex",
          gap: 54,
          alignItems: "flex-start",
        }}
      >
        <div
          style={{
            width: 880,
            display: "flex",
            flexDirection: "column",
            gap: 20,
            translate: `0px ${(1 - pop(frame, 18, 16)) * 180}px`,
            opacity: ramp(frame, 18, 18),
          }}
        >
          <div
            style={{
              position: "relative",
              width: 880,
              height: 495,
              borderRadius: 22,
              overflow: "hidden",
              background: INK,
              border: isSceneCut ? `4px solid ${CRIMSON}` : "2px solid rgba(13,7,9,0.22)",
              boxSizing: "border-box",
              boxShadow: isSceneCut
                ? "0 20px 60px rgba(190,17,48,0.38)"
                : "0 22px 54px rgba(13,7,9,0.20)",
            }}
          >
            <Video
              src={staticFile("media/video_orig.mp4")}
              from={vidStart}
              muted
              loop
              objectFit="cover"
              style={{
                position: "absolute",
                inset: 0,
                width: "100%",
                height: "100%",
              }}
            />
            <div
              style={{
                position: "absolute",
                inset: 0,
                clipPath: `inset(0 ${(1 - wipe) * 100}% 0 0)`,
              }}
            >
              <Video
                src={staticFile("media/video_cut_crimson.mp4")}
                from={vidStart}
                muted
                loop
                objectFit="cover"
                style={{
                  position: "absolute",
                  inset: 0,
                  width: "100%",
                  height: "100%",
                }}
              />
            </div>
            <ScanLine progress={wipe} height="100%" color={HOT} />

            <div
              style={{
                position: "absolute",
                top: 16,
                left: 16,
                padding: "7px 14px",
                borderRadius: 8,
                background: "rgba(13,7,9,0.82)",
              }}
            >
              <Label color={CREAM} size={18}>
                brmbg cutout
              </Label>
            </div>
            <div
              style={{
                position: "absolute",
                top: 16,
                right: 16,
                padding: "7px 14px",
                borderRadius: 8,
                background: "rgba(13,7,9,0.68)",
              }}
            >
              <Label color={CREAM} size={18}>
                original
              </Label>
            </div>
          </div>

          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 16,
            }}
          >
            <div
              style={{
                background: isSceneCut || isKeyframe ? CRIMSON : INK,
                borderRadius: 10,
                padding: "10px 20px",
              }}
            >
              <Label color={CREAM} size={22}>
                {isSceneCut
                  ? "SCENE CUT · KEYFRAME (IoU 1.000)"
                  : isKeyframe
                    ? "KEYFRAME · FULL INFERENCE"
                    : "DELTA SKIP · WARP + REFINE"}
              </Label>
            </div>
            <Label color={INK} size={22} style={{ opacity: 0.78 }}>
              196 keys · 104 skipped (34.7%)
            </Label>
          </div>
        </div>

        <div
          style={{
            flex: 1,
            display: "flex",
            flexDirection: "column",
            gap: 22,
            paddingTop: 4,
          }}
        >
          <div>
            <Label color={INK} size={20} style={{ opacity: 0.68, marginBottom: 12 }}>
              THROUGHPUT (1080p VIDEO FPS)
            </Label>
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              {VIDEO_FPS_BARS.map(([name, fps], i) => {
                const isOurs = i < 3;
                const color = isOurs ? CRIMSON : INK;
                const grow = ramp(frame, barGo + i * 8, 48);
                const val = fps * grow;
                return (
                  <div
                    key={name}
                    style={{
                      display: "flex",
                      flexDirection: "column",
                      gap: 5,
                      opacity: ramp(frame, barGo - 16 + i * 6, 18),
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between" }}>
                      <Label color={color} size={22}>
                        {name}
                      </Label>
                      <Label color={color} size={23}>
                        {val.toFixed(fps < 10 ? 2 : 1)} FPS
                      </Label>
                    </div>
                    <div
                      style={{
                        width: "100%",
                        height: 26,
                        background: "rgba(13,7,9,0.08)",
                        borderRadius: 6,
                        overflow: "hidden",
                      }}
                    >
                      <div
                        style={{
                          width: `${Math.max(2, (val / VIDEO_AXIS) * 100)}%`,
                          height: "100%",
                          background: color,
                          opacity: isOurs ? 1 : 0.8,
                          borderRadius: 6,
                        }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div
            style={{
              borderTop: "2px solid rgba(13,7,9,0.14)",
              paddingTop: 18,
              opacity: ramp(frame, verdict.from - 24, 24),
            }}
          >
            <Label color={INK} size={20} style={{ opacity: 0.68, marginBottom: 12 }}>
              PEAK MEMORY (RSS, 5 PHOTOS + 300 FRAMES)
            </Label>
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              {VIDEO_MEMORY_BARS.map(([name, mb], i) => {
                const isOurs = i < 2;
                const color = isOurs ? CRIMSON : INK;
                const grow = ramp(frame, verdict.from - 20 + i * 8, 44);
                const val = mb * grow;
                return (
                  <div key={name} style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                    <div style={{ display: "flex", justifyContent: "space-between" }}>
                      <Label color={color} size={22}>
                        {name}
                      </Label>
                      <Label color={color} size={23}>
                        {Math.round(val).toLocaleString("en-US")} MB
                      </Label>
                    </div>
                    <div
                      style={{
                        width: "100%",
                        height: 24,
                        background: "rgba(13,7,9,0.08)",
                        borderRadius: 6,
                        overflow: "hidden",
                      }}
                    >
                      <div
                        style={{
                          width: `${Math.max(2, (val / MEM_AXIS) * 100)}%`,
                          height: "100%",
                          background: color,
                          opacity: isOurs ? 1 : 0.8,
                          borderRadius: 6,
                        }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      <Footnote color={INK}>
        10s 1080p clip with hard scene cut at frame 150. Mean IoU vs full: 0.959 (median 1.000).
      </Footnote>
    </Splash>
  );
};

const Card: React.FC<{
  readonly title: string;
  readonly from: number;
  readonly children: React.ReactNode;
  readonly style: React.CSSProperties;
}> = ({ title, from, children, style }) => {
  const shown = pop(useCurrentFrame(), from, 17);
  return (
    <div
      style={{
        position: "absolute",
        background: "#1B0D11",
        border: "2px solid #4A1C27",
        borderRadius: 20,
        padding: "28px 36px 32px",
        translate: `0px ${(1 - shown) * 240}px`,
        opacity: Math.min(1, shown * 1.5),
        ...style,
      }}
    >
      <Label color={BLUSH} size={24} style={{ marginBottom: 18, opacity: 0.82 }}>
        {title}
      </Label>
      {children}
    </div>
  );
};

export const NetworkScene: React.FC = () => {
  const frame = useCurrentFrame();
  const [line] = linesOf("network");
  const parts = line.show.split(/(?<=\.) /);
  const promise = parts[0] ?? line.show;
  const proof = parts[1] ?? "";
  const compiler = line.from + line.frames * 0.6;
  const refused = compiler + 24;
  const glow = ramp(frame, 68, 22);

  return (
    <Splash background={BACKGROUND.network}>
      <Header left="no network" right="offline by construction" color={CREAM} />

      <div style={{ position: "absolute", left: 92, top: 148 }}>
        <Words
          text={promise}
          from={line.from}
          frames={Math.max(20, line.frames * 0.45)}
          size={116}
          color={CREAM}
        />
        <Words
          text={proof}
          from={compiler}
          frames={Math.max(16, line.frames * 0.3)}
          size={116}
          color={HOT}
        />
      </div>

      <Card
        title="pkg/rmbg_cli/package.blood"
        from={28}
        style={{ left: 96, top: 472, width: 856, height: 432, boxSizing: "border-box" }}
      >
        <Label color={CREAM} size={24} style={{ lineHeight: 1.72 }}>
          {'Package {\n    name: "rmbg.cli"\n    entry: "rmbg.cli.main"\n    '}
          <span
            style={{
              background: `rgba(255,59,82,${0.32 * glow})`,
              borderRadius: 8,
              padding: "4px 10px",
              margin: "0 -10px",
            }}
          >
            caps: [.Fs, .Stdio, .Env, .Process, .Clock]
          </span>
          {"\n}"}
        </Label>
        <div
          style={{
            marginTop: 44,
            borderTop: "1px solid rgba(250,241,223,0.14)",
            paddingTop: 20,
          }}
        >
          <Label color={BLUSH} size={22} style={{ opacity: 0.9 }}>
            pkg/rmbg_core/package.blood  →  caps: []
          </Label>
        </div>
      </Card>

      <Card
        title="a package that tries anyway"
        from={compiler - 18}
        style={{ left: 984, top: 472, width: 840, height: 432, boxSizing: "border-box" }}
      >
        <Label color={CREAM} size={25} style={{ lineHeight: 1.7 }}>
          {"pub fn main() needs { std.sys.Net } {"}
        </Label>
        <div style={{ opacity: ramp(frame, refused, 8) }}>
          <Label color={HOT} size={25} style={{ lineHeight: 1.62, marginTop: 26 }}>
            {"[check] rejected service_wiring: cannot\nprovide `std.sys.Net`: package does not\ndeclare capability `.Net`"}
          </Label>
        </div>
      </Card>

      <Footnote>
        Verified with otool -L, ldd, nm -u, and sandbox-exec (deny network*): zero socket, DNS, or TLS symbols.
      </Footnote>
    </Splash>
  );
};

export const ModesScene: React.FC = () => {
  const frame = useCurrentFrame();
  const lines = linesOf("modes");
  const current = lines.reduce((latest, line, i) => (frame >= line.from - 6 ? i : latest), 0);

  const pngWipe = ramp(frame, lines[0].from + 8, 56);
  const bokehBlend = ramp(frame, lines[1].from - 4, 24);
  const deconActive = current === 2;
  const settled = current === 3;

  const cards = [
    {
      name: "01_portrait_hair.jpg",
      orig: "media/portrait_orig.jpg",
      cut: "media/portrait_cut.png",
      bokeh: "media/portrait_bokeh.png",
      pos: "50% 20%",
      meta: "87.9 ms GPU · IoU 0.9998",
      flag: "--out cut.png",
      checker: "light" as const,
    },
    {
      name: "02_product.jpg",
      orig: "media/car_orig.jpg",
      cut: "media/car_crimson.png",
      bokeh: "media/car_bokeh.png",
      pos: "50% 55%",
      meta: "78.5 ms GPU · IoU 0.9996",
      flag: "--bg blur:14",
      checker: "light" as const,
    },
    {
      name: "03_pet.jpg",
      orig: "media/lion_orig.jpg",
      cut: "media/lion_cut.png",
      bokeh: "media/lion_bokeh.png",
      pos: "50% 35%",
      meta: "79.4 ms GPU · IoU 0.9995",
      flag: "--decontaminate",
      checker: "dark" as const,
    },
  ];

  return (
    <Splash background={BACKGROUND.modes}>
      <Header left="output modes" right="Metal and Vulkan" color={CREAM} />

      <div style={{ position: "absolute", left: 92, top: 126, height: 170 }}>
        <Words
          key={current}
          text={lines[current].show}
          from={lines[current].from - 4}
          frames={Math.max(16, lines[current].frames * 0.72)}
          size={136}
          color={CREAM}
        />
      </div>

      <div
        style={{
          position: "absolute",
          left: 96,
          top: 344,
          width: 1728,
          display: "grid",
          gridTemplateColumns: "repeat(3, 1fr)",
          gap: 30,
        }}
      >
        {cards.map((card, i) => {
          const shown = pop(frame, 12 + i * 6, 14);
          const highlighted = !settled && i === current;
          const imgZoom =
            deconActive && i === 2
              ? interpolate(frame, [lines[2].from - 4, lines[2].from + 48], [1, 1.32], {
                  extrapolateLeft: "clamp",
                  extrapolateRight: "clamp",
                  easing: ease,
                })
              : 1;
          const showBokeh = current === 1 ? bokehBlend : 0;
          const useSolidCar = i === 1 && current >= 2;
          const useDarkLion = i === 2 && current >= 2;

          return (
            <div
              key={card.name}
              style={{
                borderRadius: 24,
                overflow: "hidden",
                background: highlighted ? CREAM : "rgba(13,7,9,0.34)",
                border: highlighted ? `3px solid ${CREAM}` : "2px solid rgba(250,241,223,0.18)",
                boxShadow: highlighted
                  ? "0 28px 70px rgba(13,7,9,0.42)"
                  : "0 16px 40px rgba(13,7,9,0.22)",
                scale: `${shown * (highlighted ? 1.03 : 1)}`,
                display: "flex",
                flexDirection: "column",
              }}
            >
              <div style={{ position: "relative", height: 424, overflow: "hidden" }}>
                <Img
                  src={staticFile(card.orig)}
                  style={{
                    width: "100%",
                    height: "100%",
                    objectFit: "cover",
                    objectPosition: card.pos,
                    scale: `${imgZoom}`,
                  }}
                />
                <div
                  style={{
                    position: "absolute",
                    inset: 0,
                    clipPath: `inset(0 ${(1 - pngWipe) * 100}% 0 0)`,
                  }}
                >
                  <Checkerboard variant={useDarkLion ? "dark" : card.checker} cell={18} />
                  <Img
                    src={staticFile(
                      useSolidCar ? "media/car_crimson.png" : i === 1 ? "media/car_cut.png" : card.cut,
                    )}
                    style={{
                      position: "absolute",
                      inset: 0,
                      width: "100%",
                      height: "100%",
                      objectFit: "cover",
                      objectPosition: card.pos,
                      scale: `${imgZoom}`,
                    }}
                  />
                </div>
                {showBokeh > 0 ? (
                  <Img
                    src={staticFile(card.bokeh)}
                    style={{
                      position: "absolute",
                      inset: 0,
                      width: "100%",
                      height: "100%",
                      objectFit: "cover",
                      objectPosition: card.pos,
                      opacity: showBokeh,
                    }}
                  />
                ) : null}
                {pngWipe > 0.01 && pngWipe < 0.99 ? (
                  <ScanLine progress={pngWipe} height="100%" handle={false} />
                ) : null}
                <div
                  style={{
                    position: "absolute",
                    top: 14,
                    left: 14,
                    background: highlighted ? CRIMSON : "rgba(13,7,9,0.78)",
                    padding: "6px 14px",
                    borderRadius: 8,
                  }}
                >
                  <Label color={CREAM} size={18}>
                    {useSolidCar ? "--bg #BE1130" : card.flag}
                  </Label>
                </div>
              </div>

              <div
                style={{
                  padding: "20px 24px 22px",
                  display: "flex",
                  flexDirection: "column",
                  gap: 6,
                }}
              >
                <div
                  style={{
                    fontFamily: DISPLAY,
                    fontWeight: 700,
                    fontSize: 30,
                    letterSpacing: "-0.02em",
                    color: highlighted ? INK : CREAM,
                  }}
                >
                  {card.name}
                </div>
                <Label color={highlighted ? CRIMSON : BLUSH} size={22}>
                  {card.meta}
                </Label>
              </div>
            </div>
          );
        })}
      </div>

      <Footnote>
        Real outputs from brmbg on Apple M6. IoU measured against Python rembg CPU.
      </Footnote>
    </Splash>
  );
};

export const EndScene: React.FC = () => {
  const frame = useCurrentFrame();
  const film = useFilmFrame("end");
  const [offline, blood] = linesOf("end");
  const card = 9.75 * BEAT;
  const settle = ramp(frame, card, 50);
  const tear = ramp(frame, blood.from - 24, 70);
  const beat = heartbeat(frame);
  const total = sceneFrames("end");

  return (
    <Splash background={BACKGROUND.end}>
      <Blood
        time={frame / FPS + 20}
        voice={loudnessAt(film)}
        tear={tear}
        pulse={beat}
        zoom={interpolate(settle, [0, 1], [interpolate(tear, [0, 1], [0.6, 0.47]), 0.25])}
        glow={1}
        shift={[0, interpolate(settle, [0, 1], [interpolate(tear, [0, 1], [0.22, 0.08]), 0.46])]}
      />

      <div
        style={{
          position: "absolute",
          bottom: 100,
          left: 100,
          right: 100,
          opacity: 1 - ramp(frame, card - 6, 14),
        }}
      >
        {frame < blood.from - 6 ? (
          <Words
            text={offline.show}
            from={offline.from}
            frames={Math.max(20, offline.frames * 0.8)}
            size={92}
            color={CREAM}
            align="center"
          />
        ) : (
          <Words
            text={blood.show}
            from={blood.from}
            frames={Math.max(16, blood.frames * 0.8)}
            size={128}
            color={CREAM}
            accent={{ "Blood.": HOT }}
            align="center"
          />
        )}
      </div>

      <div
        style={{
          position: "absolute",
          top: 516,
          width: "100%",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
        }}
      >
        <div
          style={{
            fontFamily: DISPLAY,
            fontWeight: 800,
            fontSize: 228,
            letterSpacing: "-0.055em",
            lineHeight: 1,
            display: "flex",
          }}
        >
          {[..."brmbg"].map((letter, i) => (
            <span
              key={i}
              style={{
                color: i < 1 ? HOT : CREAM,
                display: "inline-block",
                translate: `0px ${(1 - pop(frame, card + 8 + i * 2, 14)) * 120}px`,
                opacity: ramp(frame, card + 8 + i * 2, 8),
              }}
            >
              {letter}
            </span>
          ))}
        </div>
        <Label color={CREAM} size={44} style={{ marginTop: 44, opacity: ramp(frame, card + 44, 24) }}>
          github.com/lautalom/brmbg
        </Label>
        <Label
          color={BLUSH}
          size={30}
          style={{ marginTop: 38, opacity: 0.88 * ramp(frame, card + 72, 24) }}
        >
          Mac and Linux. Every cutout in this video was rendered by it.
        </Label>
      </div>

      <AbsoluteFill style={{ background: INK, opacity: ramp(frame, total - 30, 28) }} />
    </Splash>
  );
};
