import React from "react";
import { Composition } from "remotion";
import telemetryJson from "../public/data/telemetry.json";
import syncJson from "../public/data/sync_manifest.json";
import statsJson from "../public/data/stats.json";
import type { StatsData, SyncManifest, TelemetryData } from "./types";
import {
  HOOK_FRAMES,
  OUTRO_FRAMES,
  ShowcaseLandscape,
  getBattleFrames,
} from "./ShowcaseLandscape";
import { ShowcaseVertical } from "./ShowcaseVertical";

const telemetry = telemetryJson as unknown as TelemetryData;
const sync = syncJson as unknown as SyncManifest;
const stats = statsJson as unknown as StatsData;

const totalFrames = HOOK_FRAMES + getBattleFrames(sync) + OUTRO_FRAMES;

export const RemotionRoot: React.FC = () => {
  return (
    <>
      <Composition
        id="ShowcaseLandscape"
        component={ShowcaseLandscape}
        durationInFrames={totalFrames}
        fps={60}
        width={1920}
        height={1080}
        defaultProps={{ telemetry, sync, stats }}
      />
      <Composition
        id="ShowcaseVertical"
        component={ShowcaseVertical}
        durationInFrames={totalFrames}
        fps={60}
        width={1080}
        height={1920}
        defaultProps={{ telemetry, sync, stats }}
      />
    </>
  );
};
