import React from "react";
import {
  AbsoluteFill,
  OffthreadVideo,
  Sequence,
  interpolate,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import type { ShowcaseProps } from "./ShowcaseLandscape";
import { HOOK_FRAMES, OUTRO_FRAMES, getBattleFrames } from "./ShowcaseLandscape";
import { IntroHook } from "./components/IntroHook";
import {
  COLORS,
  DecisionAndWinCard,
  FONTS,
  LayerActivationGrid,
  MemoryAndCriticPanel,
  SpatialAttentionPanel,
} from "./components/NeuralCockpit";
import { StatsOutro } from "./components/StatsOutro";
import type { SyncManifest, TelemetryData } from "./types";

function resolveStepAtMs(
  telemetry: TelemetryData,
  sync: SyncManifest,
  videoMs: number
) {
  const syncSteps = sync.steps;
  let idx = 0;
  for (let i = 0; i < syncSteps.length; i++) {
    if (videoMs >= syncSteps[i].video_ms) idx = i;
    else break;
  }
  const nextIdx = Math.min(telemetry.steps.length - 1, idx + 1);
  const t0 = syncSteps[idx]?.video_ms ?? 0;
  const t1 =
    nextIdx > idx
      ? syncSteps[nextIdx].video_ms
      : Math.max(t0 + 250, sync.sped_duration_ms);
  const rawFrac = (videoMs - t0) / Math.max(1, t1 - t0);
  const blend = rawFrac > 0.72 ? (rawFrac - 0.72) / 0.28 : 0;
  return { idx, nextIdx, blend: Math.max(0, Math.min(1, blend)) };
}

const BattleCockpitVertical: React.FC<{
  telemetry: TelemetryData;
  sync: SyncManifest;
  battleFrames: number;
}> = ({ telemetry, sync, battleFrames }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const videoMs = (frame / fps) * 1000;
  const { idx, nextIdx, blend } = resolveStepAtMs(telemetry, sync, videoMs);
  const step = telemetry.steps[idx];
  const nextStep = telemetry.steps[nextIdx];

  const opacity =
    interpolate(frame, [0, 10], [0, 1], { extrapolateRight: "clamp" }) *
    interpolate(frame, [battleFrames - 12, battleFrames], [1, 0], {
      extrapolateLeft: "clamp",
    });

  return (
    <AbsoluteFill
      style={{
        backgroundColor: COLORS.bg,
        color: COLORS.text,
        opacity,
        padding: 18,
        boxSizing: "border-box",
        display: "flex",
        flexDirection: "column",
        gap: 14,
        fontFamily: FONTS.sans,
      }}
    >
      {/* Top Edge-to-Edge 16:9 Showdown Stage (1044 x 588) */}
      <div
        style={{
          height: 588,
          borderRadius: 12,
          overflow: "hidden",
          position: "relative",
          border: `1px solid ${COLORS.border}`,
          background: COLORS.inset,
        }}
      >
        <OffthreadVideo
          src={staticFile(sync.video_file)}
          playbackRate={
            (sync.mp4_duration_ms || sync.sped_duration_ms) /
            Math.max(1, sync.sped_duration_ms)
          }
          style={{ width: "100%", height: "100%", objectFit: "cover" }}
        />
        <div
          style={{
            position: "absolute",
            top: 10,
            left: 10,
            padding: "4px 10px",
            borderRadius: 7,
            background: "rgba(20, 22, 27, 0.78)",
            border: "1px solid rgba(255,255,255,0.12)",
            fontFamily: FONTS.mono,
            fontSize: 12,
            fontWeight: 600,
          }}
        >
          {sync.speed_factor.toFixed(0)}× speed
        </div>
      </div>

      {/* Decision + Win Probability */}
      <DecisionAndWinCard
        telemetry={telemetry}
        step={step}
        nextStep={nextStep}
        blend={blend}
        width={1044}
        height={368}
      />

      {/* 10-Layer Activations */}
      <div
        style={{
          padding: "14px 18px",
          borderRadius: 12,
          background: COLORS.surface,
          border: `1px solid ${COLORS.border}`,
        }}
      >
        <LayerActivationGrid
          step={step}
          nextStep={nextStep}
          blend={blend}
          width={1008}
          height={340}
        />
      </div>

      {/* Bottom 2-column: Attention Focus + Memory & Critic */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "1fr 1fr",
          gap: 14,
          flex: 1,
        }}
      >
        <div
          style={{
            padding: "14px 16px",
            borderRadius: 12,
            background: COLORS.surface,
            border: `1px solid ${COLORS.border}`,
          }}
        >
          <SpatialAttentionPanel
            step={step}
            nextStep={nextStep}
            blend={blend}
            width={483}
            height={510}
          />
        </div>
        <div
          style={{
            padding: "14px 16px",
            borderRadius: 12,
            background: COLORS.surface,
            border: `1px solid ${COLORS.border}`,
          }}
        >
          <MemoryAndCriticPanel
            step={step}
            nextStep={nextStep}
            blend={blend}
            totalSteps={telemetry.num_steps}
            width={483}
            height={510}
          />
        </div>
      </div>
    </AbsoluteFill>
  );
};

export const ShowcaseVertical: React.FC<ShowcaseProps> = ({
  telemetry,
  sync,
  stats,
}) => {
  const battleFrames = getBattleFrames(sync);
  return (
    <AbsoluteFill style={{ backgroundColor: COLORS.bg }}>
      <Sequence from={0} durationInFrames={HOOK_FRAMES}>
        <IntroHook
          seedStep={telemetry.steps[0]}
          speedFactor={sync.speed_factor}
          vertical={true}
        />
      </Sequence>
      <Sequence from={HOOK_FRAMES} durationInFrames={battleFrames}>
        <BattleCockpitVertical
          telemetry={telemetry}
          sync={sync}
          battleFrames={battleFrames}
        />
      </Sequence>
      <Sequence from={HOOK_FRAMES + battleFrames} durationInFrames={OUTRO_FRAMES}>
        <StatsOutro stats={stats} vertical={true} />
      </Sequence>
    </AbsoluteFill>
  );
};
