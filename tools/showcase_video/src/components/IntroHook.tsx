import React from "react";
import { interpolate, useCurrentFrame } from "remotion";
import type { StatsData, TelemetryData } from "../types";
import { COLORS, FONTS, TABULAR } from "./NeuralCockpit";

function formatSpeed(speedFactor: number): string {
  return speedFactor < 10 ? `${speedFactor.toFixed(1)}×` : `${speedFactor.toFixed(0)}×`;
}

/**
 * Clean 1.5s Vercel-style editorial title card on solid #FAFAFA.
 * Zero decorative background textures, grids, or gradients.
 */
export const IntroHook: React.FC<{
  telemetry: TelemetryData;
  speedFactor: number;
  stats?: StatsData;
  vertical?: boolean;
}> = ({ telemetry, speedFactor, stats, vertical = false }) => {
  const frame = useCurrentFrame();

  const rawEnter = interpolate(frame, [0, 16], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const enter = 1 - Math.pow(1 - rawEnter, 3);

  const fadeOut = interpolate(frame, [74, 90], [1, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  const opacity = enter * fadeOut;
  const translateY = (1 - enter) * 10;

  return (
    <div
      style={{
        width: "100%",
        height: "100%",
        backgroundColor: COLORS.surface,
        color: COLORS.text,
        fontFamily: FONTS.sans,
        padding: vertical ? "96px 72px" : "88px 96px",
        boxSizing: "border-box",
        display: "flex",
        flexDirection: "column",
        justifyContent: "space-between",
        opacity: fadeOut,
      }}
    >
      {/* Top quiet context row */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "baseline",
          opacity,
        }}
      >
        <span
          style={{
            fontSize: vertical ? 24 : 22,
            fontWeight: 400,
            color: COLORS.textSecondary,
            letterSpacing: "-0.02em",
          }}
        >
          Pokémon Gen 9 OU
        </span>
        <span
          style={{
            fontFamily: FONTS.mono,
            fontSize: vertical ? 20 : 18,
            fontWeight: 400,
            color: COLORS.textMuted,
          }}
        >
          {telemetry.battle_id}
        </span>
      </div>

      {/* Main typographic statement */}
      <div
        style={{
          opacity,
          transform: `translateY(${translateY}px)`,
          maxWidth: vertical ? 920 : 1380,
        }}
      >
        <div
          style={{
            fontSize: vertical ? 78 : 108,
            fontWeight: 500,
            letterSpacing: "-0.045em",
            lineHeight: 1.02,
            color: COLORS.text,
          }}
        >
          WinCon
        </div>
        <div
          style={{
            marginTop: vertical ? 28 : 24,
            fontSize: vertical ? 30 : 34,
            fontWeight: 400,
            letterSpacing: "-0.02em",
            lineHeight: 1.32,
            color: COLORS.textSecondary,
            maxWidth: vertical ? 780 : 960,
          }}
        >
          {stats?.match_subtitle
            ? stats.match_subtitle.replace("{speed}", formatSpeed(speedFactor))
            : `Live Showdown replay at ${formatSpeed(speedFactor)} speed with real layer activations and hidden-set inference.`}
        </div>
      </div>

      {/* Bottom ruled factual strip (zero boxes) */}
      <div
        style={{
          borderTop: `1px solid ${COLORS.border}`,
          paddingTop: vertical ? 32 : 28,
          display: "grid",
          gridTemplateColumns: vertical ? "1fr" : "repeat(3, 1fr)",
          gap: vertical ? 24 : 48,
          opacity,
        }}
      >
        <div>
          <div style={{ fontSize: vertical ? 18 : 16, color: COLORS.textMuted }}>
            Model size
          </div>
          <div
            style={{
              ...TABULAR,
              marginTop: 6,
              fontSize: vertical ? 24 : 22,
              fontWeight: 500,
              letterSpacing: "-0.02em",
              color: COLORS.text,
            }}
          >
            {(telemetry.model_params / 1e6).toFixed(1)}M custom transformer
          </div>
        </div>

        <div>
          <div style={{ fontSize: vertical ? 18 : 16, color: COLORS.textMuted }}>
            Architecture
          </div>
          <div
            style={{
              marginTop: 6,
              fontSize: vertical ? 24 : 22,
              fontWeight: 500,
              letterSpacing: "-0.02em",
              color: COLORS.text,
            }}
          >
            {telemetry.spatial_layers} spatial layers, {telemetry.temporal_layers}{" "}
            RoPE memory layers
          </div>
        </div>

        <div>
          <div style={{ fontSize: vertical ? 18 : 16, color: COLORS.textMuted }}>
            Replay trace
          </div>
          <div
            style={{
              ...TABULAR,
              marginTop: 6,
              fontSize: vertical ? 24 : 22,
              fontWeight: 500,
              letterSpacing: "-0.02em",
              color: COLORS.text,
            }}
          >
            {telemetry.max_turn} turns, {telemetry.num_steps} decisions at{" "}
            {formatSpeed(speedFactor)}
          </div>
        </div>
      </div>
    </div>
  );
};
