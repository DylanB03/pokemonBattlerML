import React from "react";
import { interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";
import type { TelemetryStep } from "../types";
import { COLORS, FONTS } from "./NeuralCockpit";

/**
 * Quiet, refined 1.5s editorial title opener — zero neon or AI hype clichés.
 */
export const IntroHook: React.FC<{
  seedStep: TelemetryStep;
  speedFactor: number;
  vertical?: boolean;
}> = ({ seedStep, speedFactor, vertical = false }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const enter = spring({
    frame,
    fps,
    config: { damping: 18, stiffness: 110 },
  });
  const fadeOut = interpolate(frame, [74, 90], [1, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  const rows = seedStep.layer_activations;
  const cols = rows[0]?.length || 32;

  return (
    <div
      style={{
        width: "100%",
        height: "100%",
        position: "relative",
        overflow: "hidden",
        background: COLORS.bg,
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "center",
        opacity: fadeOut,
        fontFamily: FONTS.sans,
      }}
    >
      {/* Very subtle matte activation texture in background */}
      <svg
        width="100%"
        height="100%"
        viewBox="0 0 1920 1080"
        preserveAspectRatio="xMidYMid slice"
        style={{ position: "absolute", inset: 0, opacity: 0.11 }}
      >
        {rows.map((row, r) =>
          row.map((val, c) => {
            const wave = Math.sin(frame * 0.08 + r * 0.4 + c * 0.18) * 0.25 + 0.75;
            const mag = Math.min(1, Math.abs(val) * wave);
            const isT = r >= 4;
            return (
              <rect
                key={`${r}-${c}`}
                x={80 + c * (1760 / cols)}
                y={90 + r * 90}
                width={1760 / cols - 12}
                height={58}
                rx={10}
                fill={
                  isT
                    ? `rgba(162, 155, 214, ${(0.08 + mag * 0.45).toFixed(2)})`
                    : `rgba(122, 164, 222, ${(0.08 + mag * 0.45).toFixed(2)})`
                }
              />
            );
          })
        )}
      </svg>

      <div
        style={{
          position: "relative",
          zIndex: 2,
          textAlign: "center",
          transform: `translateY(${(1 - enter) * 18}px)`,
          opacity: enter,
          padding: "0 56px",
        }}
      >
        <div
          style={{
            fontSize: vertical ? 19 : 16,
            fontWeight: 600,
            color: COLORS.blue,
            letterSpacing: "0.04em",
            marginBottom: 14,
          }}
        >
          Pokémon Gen 9 OU · 21.8M Custom Transformer
        </div>

        <div
          style={{
            fontSize: vertical ? 66 : 78,
            fontWeight: 800,
            letterSpacing: "-0.03em",
            lineHeight: 1.06,
            color: COLORS.text,
          }}
        >
          BattleSequencePolicy
        </div>

        <div
          style={{
            marginTop: 18,
            fontSize: vertical ? 22 : 22,
            color: COLORS.textSecondary,
            fontWeight: 400,
          }}
        >
          Live Showdown replay at {speedFactor.toFixed(0)}× speed with real layer
          activations
        </div>
      </div>
    </div>
  );
};
