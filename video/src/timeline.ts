import { useCurrentFrame } from "remotion";
import generated from "./generated.json";
import timeline from "./timeline.json";

export const FPS = timeline.fps;
export const BEAT = timeline.framesPerBeat;

export type SceneId = "hook" | "title" | "size" | "photo" | "race" | "network" | "modes" | "end";

let beatsSoFar = 0;
export const SCENES = timeline.scenes.map(({ id, beats }) => {
  const from = beatsSoFar * BEAT;
  beatsSoFar += beats;
  return { id: id as SceneId, from, frames: beats * BEAT };
});

export const TOTAL_FRAMES = beatsSoFar * BEAT;

export const sceneStart = (id: SceneId) => SCENES.find((scene) => scene.id === id)!.from;
export const sceneFrames = (id: SceneId) => SCENES.find((scene) => scene.id === id)!.frames;

export const LINES = timeline.lines.map((line, i) => ({
  scene: line.scene as SceneId,
  show: line.show,
  from: line.at * BEAT,
  frames: generated.lines[i].seconds * FPS,
}));

export const linesOf = (id: SceneId) => LINES.filter((line) => line.scene === id);

const PEAKS_PER_FRAME = generated.peaksPerSecond / FPS;

export const peakAt = (filmFrame: number) =>
  generated.peaks[Math.round(filmFrame * PEAKS_PER_FRAME)] ?? 0;

export const loudnessAt = (filmFrame: number) => {
  let sum = 0;
  for (let back = 0; back < 8; back++) {
    sum += peakAt(filmFrame - back) * (1 - back / 8);
  }
  return Math.min(1, sum / 2.6);
};

export const useFilmFrame = (id: SceneId) => useCurrentFrame() + sceneStart(id);
