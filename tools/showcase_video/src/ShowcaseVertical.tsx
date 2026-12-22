import React, { useMemo } from "react";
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
import {
  HOOK_FRAMES,
  OUTRO_FRAMES,
  getBattleFrames,
  getMaxLayerEnergy,
  resolveStepAtMs,
} from "./ShowcaseLandscape";
import { useGeistFonts } from "./fonts";
import { IntroHook } from "./components/IntroHook";
import {
  COLORS,
  DecisionAndWinCard,
  FONTS,
  LayerActivationGrid,
  MemoryAndCriticPanel,
  SpatialAttentionPanel,
  TABULAR,
} from "./components/NeuralCockpit";
import { StatsOutro } from "./components/StatsOutro";
import type { SyncManifest, TelemetryData } from "./types";

const BattleCockpitVertical: React.FC<{
  telemetry: TelemetryData;
  sync: SyncManifest;
  battleFrames: number;
  maxEnergy: number;
}> = ({ telemetry, sync, battleFrames, maxEnergy }) => {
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
        boxSizing: "border-box",
        display: "flex",
        flexDirection: "column",
        fontFamily: FONTS.sans,
      }}
    >
      {/* Top Hairline Header (44px) */}
      <div
        style={{
          height: 44,
          boxSizing: "border-box",
          borderBottom: `1px solid ${COLORS.border}`,
          padding: "0 22px",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
        }}
      >
        <div style={{ display: "flex", alignItems: "baseline", gap: 10 }}>
          <span
            style={{
              fontSize: 15,
              fontWeight: 500,
              letterSpacing: "-0.02em",
              color: COLORS.text,
            }}
          >
            WinCon
          </span>
          <span style={{ ...TABULAR, fontSize: 13, color: COLORS.textMuted }}>
            Turn {step.showdown_turn}/{telemetry.max_turn}
          </span>
        </div>

        <div
          style={{
            fontFamily: FONTS.mono,
            fontSize: 12.5,
            color: COLORS.textMuted,
          }}
        >
          {sync.speed_factor < 10
            ? `${sync.speed_factor.toFixed(1)}×`
            : `${sync.speed_factor.toFixed(0)}×`}{" "}
          · {telemetry.battle_id}
        </div>
      </div>

      {/* Edge-to-Edge 16:9 Showdown Stage (1080 x 608) */}
      <div
        style={{
          height: 608,
          width: 1080,
          boxSizing: "border-box",
          borderBottom: `1px solid ${COLORS.border}`,
          overflow: "hidden",
          background: COLORS.surface,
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
      </div>

      {/* Policy + Win Trajectory */}
      <div
        style={{
          height: 396,
          boxSizing: "border-box",
          borderBottom: `1px solid ${COLORS.border}`,
        }}
      >
        <DecisionAndWinCard
          telemetry={telemetry}
          step={step}
          nextStep={nextStep}
          blend={blend}
          width={1080}
          height={395}
        />
      </div>

      {/* 10-Layer Activations */}
      <div
        style={{
          height: 364,
          boxSizing: "border-box",
          padding: "16px 22px",
          borderBottom: `1px solid ${COLORS.border}`,
        }}
      >
        <LayerActivationGrid
          step={step}
          nextStep={nextStep}
          blend={blend}
          maxEnergy={maxEnergy}
          width={1036}
          height={331}
        />
      </div>

      {/* Bottom 2-column ruled strip: Attention + Battle Memory & Value Distribution */}
      <div
        style={{
          height: 508,
          boxSizing: "border-box",
          display: "grid",
          gridTemplateColumns: "540px 1fr",
        }}
      >
        <div
          style={{
            boxSizing: "border-box",
            padding: "16px 20px",
            borderRight: `1px solid ${COLORS.border}`,
          }}
        >
          <SpatialAttentionPanel
            step={step}
            nextStep={nextStep}
            blend={blend}
            width={499}
            height={476}
            stacked={true}
          />
        </div>
        <div
          style={{
            boxSizing: "border-box",
            padding: "16px 20px",
          }}
        >
          <MemoryAndCriticPanel
            step={step}
            nextStep={nextStep}
            blend={blend}
            totalSteps={telemetry.num_steps}
            maxTurn={telemetry.max_turn}
            gammas={telemetry.gammas}
            width={500}
            height={476}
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
  useGeistFonts();
  const battleFrames = getBattleFrames(sync);
  const maxEnergy = useMemo(() => getMaxLayerEnergy(telemetry), [telemetry]);

  return (
    <AbsoluteFill style={{ backgroundColor: COLORS.bg }}>
      <Sequence from={0} durationInFrames={HOOK_FRAMES}>
        <IntroHook
          telemetry={telemetry}
          speedFactor={sync.speed_factor}
          stats={stats}
          vertical={true}
        />
      </Sequence>
      <Sequence from={HOOK_FRAMES} durationInFrames={battleFrames}>
        <BattleCockpitVertical
          telemetry={telemetry}
          sync={sync}
          battleFrames={battleFrames}
          maxEnergy={maxEnergy}
        />
      </Sequence>
      <Sequence from={HOOK_FRAMES + battleFrames} durationInFrames={OUTRO_FRAMES}>
        <StatsOutro stats={stats} vertical={true} />
      </Sequence>
    </AbsoluteFill>
  );
};
