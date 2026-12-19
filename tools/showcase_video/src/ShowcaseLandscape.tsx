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
import type { StatsData, SyncManifest, TelemetryData } from "./types";
import { IntroHook } from "./components/IntroHook";
import {
  COLORS,
  DecisionAndWinCard,
  FONTS,
  LayerActivationGrid,
  MemoryAndCriticPanel,
  SpatialAttentionPanel,
  TeamsAndBeliefsCard,
} from "./components/NeuralCockpit";
import { StatsOutro } from "./components/StatsOutro";

export type ShowcaseProps = {
  telemetry: TelemetryData;
  sync: SyncManifest;
  stats: StatsData;
};

export const HOOK_FRAMES = 90; // 1.5s @ 60fps
export const OUTRO_FRAMES = 330; // 5.5s @ 60fps

export function getBattleFrames(sync: SyncManifest): number {
  return Math.min(900, Math.max(180, Math.round((sync.sped_duration_ms / 1000) * 60)));
}

function resolveStepAtMs(
  telemetry: TelemetryData,
  sync: SyncManifest,
  videoMs: number
): { idx: number; nextIdx: number; blend: number } {
  const syncSteps = sync.steps;
  if (!syncSteps.length) {
    return { idx: 0, nextIdx: 0, blend: 0 };
  }
  let idx = 0;
  for (let i = 0; i < syncSteps.length; i++) {
    if (videoMs >= syncSteps[i].video_ms) {
      idx = i;
    } else {
      break;
    }
  }
  const nextIdx = Math.min(telemetry.steps.length - 1, idx + 1);
  const t0 = syncSteps[idx].video_ms;
  const t1 =
    nextIdx > idx
      ? syncSteps[nextIdx].video_ms
      : Math.max(t0 + 250, sync.sped_duration_ms);
  const rawFrac = (videoMs - t0) / Math.max(1, t1 - t0);
  const blend = rawFrac > 0.72 ? (rawFrac - 0.72) / 0.28 : 0;
  return {
    idx: Math.min(idx, telemetry.steps.length - 1),
    nextIdx,
    blend: Math.max(0, Math.min(1, blend)),
  };
}

const BattleCockpitLandscape: React.FC<{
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

  const enterOpacity = interpolate(frame, [0, 12], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const exitOpacity = interpolate(
    frame,
    [battleFrames - 14, battleFrames],
    [1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );

  return (
    <AbsoluteFill
      style={{
        backgroundColor: COLORS.bg,
        color: COLORS.text,
        opacity: enterOpacity * exitOpacity,
        fontFamily: FONTS.sans,
        padding: 18,
        boxSizing: "border-box",
        display: "flex",
        flexDirection: "column",
        gap: 14,
      }}
    >
      {/* TOP HERO SECTION (652px = 60% of frame height): Dominant 16:9 Showdown Stage + Clean Match Sidebar */}
      <div
        style={{
          height: 652,
          display: "grid",
          gridTemplateColumns: "1159px 1fr",
          gap: 14,
        }}
      >
        {/* Hero 16:9 Showdown Video Stage (52% larger area than before, zero cluttered banners over sprites) */}
        <div
          style={{
            position: "relative",
            borderRadius: 12,
            overflow: "hidden",
            background: COLORS.inset,
            border: `1px solid ${COLORS.border}`,
          }}
        >
          <OffthreadVideo
            src={staticFile(sync.video_file)}
            playbackRate={
              (sync.mp4_duration_ms || sync.sped_duration_ms) /
              Math.max(1, sync.sped_duration_ms)
            }
            style={{
              width: "100%",
              height: "100%",
              objectFit: "cover",
            }}
          />

          {/* Quiet minimal speed pill tucked neatly into left Showdown sidebar */}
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
              fontSize: 11.5,
              fontWeight: 600,
              color: COLORS.text,
            }}
          >
            {sync.speed_factor.toFixed(0)}× speed
          </div>
        </div>

        {/* Right Match Sidebar (711px wide): Policy + Win Curve on top, Teams + Opponent Reads below */}
        <div
          style={{
            display: "flex",
            flexDirection: "column",
            gap: 14,
            height: 652,
          }}
        >
          <DecisionAndWinCard
            telemetry={telemetry}
            step={step}
            nextStep={nextStep}
            blend={blend}
            width={711}
            height={368}
          />
          <TeamsAndBeliefsCard
            playerRoster={step.player_roster}
            opponentBeliefs={step.opponent_beliefs}
            playerAlive={step.player_alive}
            opponentAlive={step.opponent_alive}
            width={711}
            height={270}
          />
        </div>
      </div>

      {/* BOTTOM STRIP (378px): Calm, Tactile Neural Activations, Attention, and Battle Memory */}
      <div
        style={{
          flex: 1,
          display: "grid",
          gridTemplateColumns: "760px 556px 1fr",
          gap: 14,
          minHeight: 0,
        }}
      >
        <div
          style={{
            background: COLORS.surface,
            border: `1px solid ${COLORS.border}`,
            borderRadius: 12,
            padding: "14px 18px",
            boxSizing: "border-box",
          }}
        >
          <LayerActivationGrid
            step={step}
            nextStep={nextStep}
            blend={blend}
            width={724}
            height={350}
          />
        </div>

        <div
          style={{
            background: COLORS.surface,
            border: `1px solid ${COLORS.border}`,
            borderRadius: 12,
            padding: "14px 18px",
            boxSizing: "border-box",
          }}
        >
          <SpatialAttentionPanel
            step={step}
            nextStep={nextStep}
            blend={blend}
            width={520}
            height={350}
          />
        </div>

        <div
          style={{
            background: COLORS.surface,
            border: `1px solid ${COLORS.border}`,
            borderRadius: 12,
            padding: "14px 18px",
            boxSizing: "border-box",
          }}
        >
          <MemoryAndCriticPanel
            step={step}
            nextStep={nextStep}
            blend={blend}
            totalSteps={telemetry.num_steps}
            width={504}
            height={350}
          />
        </div>
      </div>
    </AbsoluteFill>
  );
};

export const ShowcaseLandscape: React.FC<ShowcaseProps> = ({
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
          vertical={false}
        />
      </Sequence>
      <Sequence from={HOOK_FRAMES} durationInFrames={battleFrames}>
        <BattleCockpitLandscape
          telemetry={telemetry}
          sync={sync}
          battleFrames={battleFrames}
        />
      </Sequence>
      <Sequence from={HOOK_FRAMES + battleFrames} durationInFrames={OUTRO_FRAMES}>
        <StatsOutro stats={stats} vertical={false} />
      </Sequence>
    </AbsoluteFill>
  );
};
