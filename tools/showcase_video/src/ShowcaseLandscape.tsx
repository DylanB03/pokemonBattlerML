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
import type { StatsData, SyncManifest, TelemetryData } from "./types";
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

export function resolveStepAtMs(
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

export function getMaxLayerEnergy(telemetry: TelemetryData): number {
  let maxVal = 50;
  for (const s of telemetry.steps) {
    for (const e of s.layer_energies) {
      if (e > maxVal) maxVal = e;
    }
  }
  return maxVal;
}

const BattleCockpitLandscape: React.FC<{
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

  const enterOpacity = interpolate(frame, [0, 10], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const exitOpacity = interpolate(
    frame,
    [battleFrames - 12, battleFrames],
    [1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );

  const calloutDotColor =
    step.callout?.tone === "rose"
      ? COLORS.red
      : step.callout?.tone === "cyan"
      ? COLORS.blue
      : COLORS.text;

  return (
    <AbsoluteFill
      style={{
        backgroundColor: COLORS.bg,
        color: COLORS.text,
        opacity: enterOpacity * exitOpacity,
        fontFamily: FONTS.sans,
        boxSizing: "border-box",
        display: "flex",
        flexDirection: "column",
      }}
    >
      {/* TOP HAIRLINE HEADER (40px) — keeps all chrome cleanly off the Showdown canvas */}
      <div
        style={{
          height: 40,
          boxSizing: "border-box",
          borderBottom: `1px solid ${COLORS.border}`,
          padding: "0 22px",
          display: "grid",
          gridTemplateColumns: "320px 1fr 290px",
          alignItems: "center",
          background: COLORS.bg,
        }}
      >
        <div style={{ display: "flex", alignItems: "baseline", gap: 10 }}>
          <span
            style={{
              fontSize: 14,
              fontWeight: 500,
              letterSpacing: "-0.02em",
              color: COLORS.text,
            }}
          >
            WinCon
          </span>
          <span style={{ fontSize: 12.5, color: COLORS.textMuted }}>
            Gen 9 OU
          </span>
        </div>

        {/* Center quiet narrative note or turn matchup */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            gap: 8,
            fontSize: 12.5,
            color: step.callout ? COLORS.text : COLORS.textSecondary,
            fontWeight: step.callout ? 500 : 400,
            whiteSpace: "nowrap",
            overflow: "hidden",
            textOverflow: "ellipsis",
          }}
        >
          {step.callout ? (
            <>
              <span
                style={{
                  width: 6,
                  height: 6,
                  background: calloutDotColor,
                  flexShrink: 0,
                }}
              />
              <span>{step.callout.text}</span>
            </>
          ) : (
            <span style={TABULAR}>
              Turn {step.showdown_turn} of {telemetry.max_turn} ·{" "}
              {step.player_active} vs {step.opponent_active}
            </span>
          )}
        </div>

        {/* Right operational identifiers in Geist Mono */}
        <div
          style={{
            display: "flex",
            justifyContent: "flex-end",
            alignItems: "baseline",
            gap: 12,
            fontFamily: FONTS.mono,
            fontSize: 12,
            color: COLORS.textMuted,
          }}
        >
          <span>
            {sync.speed_factor < 10
              ? `${sync.speed_factor.toFixed(1)}×`
              : `${sync.speed_factor.toFixed(0)}×`}
          </span>
          <span style={{ color: COLORS.borderStrong }}>·</span>
          <span>{telemetry.battle_id}</span>
        </div>
      </div>

      {/* HERO ROW (684px = 63.3% of frame height): Uninterrupted 1216x684 Showdown + Ruled Sidebar */}
      <div
        style={{
          height: 684,
          boxSizing: "border-box",
          display: "grid",
          gridTemplateColumns: "1216px 1fr",
          borderBottom: `1px solid ${COLORS.border}`,
        }}
      >
        {/* Uninterrupted 16:9 Showdown Replay Stage (zero overlays or dark vignette) */}
        <div
          style={{
            width: 1216,
            height: 683,
            boxSizing: "border-box",
            borderRight: `1px solid ${COLORS.border}`,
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
            style={{
              width: "100%",
              height: "100%",
              objectFit: "cover",
            }}
          />
        </div>

        {/* Right Ruled Sidebar (704px wide): Policy + Trajectory above, Teams + Set Reads below */}
        <div
          style={{
            display: "flex",
            flexDirection: "column",
            height: 683,
            width: 704,
            boxSizing: "border-box",
          }}
        >
          <div
            style={{
              height: 393,
              boxSizing: "border-box",
              borderBottom: `1px solid ${COLORS.border}`,
            }}
          >
            <DecisionAndWinCard
              telemetry={telemetry}
              step={step}
              nextStep={nextStep}
              blend={blend}
              width={704}
              height={392}
            />
          </div>
          <div style={{ height: 290, boxSizing: "border-box" }}>
            <TeamsAndBeliefsCard
              playerRoster={step.player_roster}
              opponentBeliefs={step.opponent_beliefs}
              playerAlive={step.player_alive}
              opponentAlive={step.opponent_alive}
              width={704}
              height={290}
            />
          </div>
        </div>
      </div>

      {/* BOTTOM TELEMETRY STRIP (356px): One continuous canvas divided by aligned 1px hairlines */}
      <div
        style={{
          height: 356,
          boxSizing: "border-box",
          display: "grid",
          gridTemplateColumns: "740px 476px 1fr",
        }}
      >
        <div
          style={{
            boxSizing: "border-box",
            borderRight: `1px solid ${COLORS.border}`,
            padding: "16px 22px",
          }}
        >
          <LayerActivationGrid
            step={step}
            nextStep={nextStep}
            blend={blend}
            maxEnergy={maxEnergy}
            width={695}
            height={324}
          />
        </div>

        <div
          style={{
            boxSizing: "border-box",
            borderRight: `1px solid ${COLORS.border}`,
            padding: "16px 20px",
          }}
        >
          <SpatialAttentionPanel
            step={step}
            nextStep={nextStep}
            blend={blend}
            width={435}
            height={324}
          />
        </div>

        <div
          style={{
            boxSizing: "border-box",
            padding: "16px 22px",
          }}
        >
          <MemoryAndCriticPanel
            step={step}
            nextStep={nextStep}
            blend={blend}
            totalSteps={telemetry.num_steps}
            maxTurn={telemetry.max_turn}
            gammas={telemetry.gammas}
            width={660}
            height={324}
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
          vertical={false}
        />
      </Sequence>
      <Sequence from={HOOK_FRAMES} durationInFrames={battleFrames}>
        <BattleCockpitLandscape
          telemetry={telemetry}
          sync={sync}
          battleFrames={battleFrames}
          maxEnergy={maxEnergy}
        />
      </Sequence>
      <Sequence from={HOOK_FRAMES + battleFrames} durationInFrames={OUTRO_FRAMES}>
        <StatsOutro stats={stats} vertical={false} />
      </Sequence>
    </AbsoluteFill>
  );
};
