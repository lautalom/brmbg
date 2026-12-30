import { Audio } from "@remotion/media";
import React from "react";
import { AbsoluteFill, Composition, Folder, Sequence, staticFile } from "remotion";
import { FallingDrops } from "./parts";
import {
  BACKGROUND,
  EndScene,
  HookScene,
  ModesScene,
  NetworkScene,
  PhotoScene,
  RaceScene,
  SizeScene,
  TitleScene,
} from "./scenes";
import { FPS, SCENES, SceneId, TOTAL_FRAMES, sceneFrames } from "./timeline";

const COMPONENTS: Record<SceneId, React.FC> = {
  hook: HookScene,
  title: TitleScene,
  size: SizeScene,
  photo: PhotoScene,
  race: RaceScene,
  network: NetworkScene,
  modes: ModesScene,
  end: EndScene,
};

const OVERLAP_WHILE_THE_NEXT_SCENE_SPREADS = 30;

const Launch: React.FC = () => (
  <AbsoluteFill>
    {SCENES.map(({ id, from, frames }) => {
      const Scene = COMPONENTS[id];
      return (
        <Sequence
          key={id}
          from={from}
          durationInFrames={frames + OVERLAP_WHILE_THE_NEXT_SCENE_SPREADS}
          name={id}
        >
          <Scene />
        </Sequence>
      );
    })}
    <FallingDrops colors={BACKGROUND} />
    <Audio src={staticFile("generated/mix.wav")} />
  </AbsoluteFill>
);

export const Root: React.FC = () => (
  <>
    <Composition
      id="Launch"
      component={Launch}
      width={1920}
      height={1080}
      fps={FPS}
      durationInFrames={TOTAL_FRAMES}
    />
    <Folder name="Scenes">
      <Composition
        id="Hook"
        component={HookScene}
        width={1920}
        height={1080}
        fps={60}
        durationInFrames={sceneFrames("hook")}
      />
      <Composition
        id="Title"
        component={TitleScene}
        width={1920}
        height={1080}
        fps={60}
        durationInFrames={sceneFrames("title")}
      />
      <Composition
        id="Size"
        component={SizeScene}
        width={1920}
        height={1080}
        fps={60}
        durationInFrames={sceneFrames("size")}
      />
      <Composition
        id="Photo"
        component={PhotoScene}
        width={1920}
        height={1080}
        fps={60}
        durationInFrames={sceneFrames("photo")}
      />
      <Composition
        id="Race"
        component={RaceScene}
        width={1920}
        height={1080}
        fps={60}
        durationInFrames={sceneFrames("race")}
      />
      <Composition
        id="Network"
        component={NetworkScene}
        width={1920}
        height={1080}
        fps={60}
        durationInFrames={sceneFrames("network")}
      />
      <Composition
        id="Modes"
        component={ModesScene}
        width={1920}
        height={1080}
        fps={60}
        durationInFrames={sceneFrames("modes")}
      />
      <Composition
        id="End"
        component={EndScene}
        width={1920}
        height={1080}
        fps={60}
        durationInFrames={sceneFrames("end")}
      />
    </Folder>
  </>
);
