import React from "react";
import { interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";
import type { StatsData } from "../types";
import { COLORS, FONTS } from "./NeuralCockpit";

/**
 * Calm editorial performance stats outro driven by `stats.json`.
 * Swaps cleanly to a 1,000-game campaign summary with one CLI arg.
 */
export const StatsOutro: React.FC<{
  stats: StatsData;
  vertical?: boolean;
}> = ({ stats, vertical = false }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const headerEnter = spring({
    frame,
    fps,
    config: { damping: 18, stiffness: 110 },
  });
  const ringProg = interpolate(frame, [6, 48], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const easedRing = 1 - Math.pow(1 - ringProg, 3);

  const displayWinPct = stats.win_rate * 100 * easedRing;
  const radius = vertical ? 112 : 122;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = circumference * (1 - stats.win_rate * easedRing);

  const cards = [
    {
      label: "Decision latency",
      value: `${stats.median_latency_ms.toFixed(1)} ms`,
      sub: `p95 ${stats.p95_latency_ms.toFixed(1)} ms · ${stats.fallbacks} fallbacks`,
      accent: COLORS.blue,
    },
    {
      label: "Tactical switching",
      value: `${(stats.non_forced_switch_rate * 100).toFixed(1)}%`,
      sub: `Non-forced switches · ${(stats.tera_battle_rate * 100).toFixed(0)}% Tera rate`,
      accent: COLORS.sand,
    },
    {
      label: "Hidden-set reads",
      value: `${(stats.belief_ability_top1 * 100).toFixed(1)}%`,
      sub: `Ability · ${(stats.belief_item_top1 * 100).toFixed(1)}% item · ${(stats.belief_move_top4_recall * 100).toFixed(1)}% moves`,
      accent: COLORS.periwinkle,
    },
    {
      label: "Win prediction",
      value: `${(stats.val_value_accuracy * 100).toFixed(1)}%`,
      sub: `Critic accuracy · ${stats.val_value_brier.toFixed(3)} Brier · ${(stats.val_preview_top1 * 100).toFixed(1)}% lead`,
      accent: COLORS.sage,
    },
  ];

  return (
    <div
      style={{
        width: "100%",
        height: "100%",
        background: COLORS.bg,
        display: "flex",
        flexDirection: "column",
        justifyContent: "space-between",
        padding: vertical ? "84px 56px" : "70px 96px",
        boxSizing: "border-box",
        color: COLORS.text,
        fontFamily: FONTS.sans,
      }}
    >
      {/* Header */}
      <div
        style={{
          opacity: headerEnter,
          transform: `translateY(${(1 - headerEnter) * 16}px)`,
          display: "flex",
          flexDirection: vertical ? "column" : "row",
          justifyContent: "space-between",
          alignItems: vertical ? "flex-start" : "flex-end",
          gap: 12,
        }}
      >
        <div>
          <div
            style={{
              fontSize: 15,
              fontWeight: 600,
              color: COLORS.blue,
              marginBottom: 6,
            }}
          >
            Evaluation Summary
          </div>
          <div
            style={{
              fontSize: vertical ? 46 : 50,
              fontWeight: 800,
              letterSpacing: "-0.025em",
              lineHeight: 1.08,
            }}
          >
            {stats.model_name}
          </div>
        </div>
        <div
          style={{
            padding: "8px 16px",
            borderRadius: 99,
            background: COLORS.surface,
            border: `1px solid ${COLORS.border}`,
            fontSize: 14,
            fontWeight: 500,
            color: COLORS.textSecondary,
          }}
        >
          {(stats.parameter_count / 1e6).toFixed(1)}M params ·{" "}
          {(stats.training_turns / 1e6).toFixed(2)}M training turns
        </div>
      </div>

      {/* Main Content */}
      <div
        style={{
          display: "flex",
          flexDirection: vertical ? "column" : "row",
          alignItems: "center",
          gap: vertical ? 40 : 56,
          flex: 1,
          justifyContent: "center",
        }}
      >
        {/* Hero Win-Rate Ring Card */}
        <div
          style={{
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            gap: 18,
            padding: vertical ? "32px 44px" : "38px 46px",
            borderRadius: 18,
            background: COLORS.surface,
            border: `1px solid ${COLORS.border}`,
            minWidth: vertical ? 460 : 390,
          }}
        >
          <div
            style={{
              position: "relative",
              width: (radius + 18) * 2,
              height: (radius + 18) * 2,
            }}
          >
            <svg width={(radius + 18) * 2} height={(radius + 18) * 2}>
              <circle
                cx={radius + 18}
                cy={radius + 18}
                r={radius}
                fill="none"
                stroke="rgba(255,255,255,0.07)"
                strokeWidth={13}
              />
              <circle
                cx={radius + 18}
                cy={radius + 18}
                r={radius}
                fill="none"
                stroke={COLORS.sage}
                strokeWidth={13}
                strokeLinecap="round"
                strokeDasharray={circumference}
                strokeDashoffset={dashOffset}
                transform={`rotate(-90 ${radius + 18} ${radius + 18})`}
              />
            </svg>
            <div
              style={{
                position: "absolute",
                inset: 0,
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "center",
              }}
            >
              <div
                style={{
                  fontSize: 60,
                  fontWeight: 700,
                  fontFamily: FONTS.mono,
                  color: COLORS.text,
                  lineHeight: 1,
                }}
              >
                {displayWinPct.toFixed(1)}%
              </div>
              <div
                style={{
                  fontSize: 14,
                  fontWeight: 600,
                  color: COLORS.sage,
                  marginTop: 8,
                }}
              >
                Win rate
              </div>
              <div
                style={{
                  fontSize: 14,
                  fontWeight: 500,
                  color: COLORS.textSecondary,
                  marginTop: 4,
                  fontFamily: FONTS.mono,
                }}
              >
                {stats.wins.toLocaleString()}W – {stats.losses.toLocaleString()}L
                ({stats.games_played.toLocaleString()})
              </div>
            </div>
          </div>
          <div
            style={{
              fontSize: 14.5,
              color: COLORS.textSecondary,
              textAlign: "center",
              fontWeight: 500,
            }}
          >
            {stats.benchmark_label}
          </div>
        </div>

        {/* 2x2 Metric Cards */}
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "1fr 1fr",
            gap: 20,
            flex: 1,
            width: vertical ? "100%" : undefined,
          }}
        >
          {cards.map((card, idx) => {
            const enter = spring({
              frame: Math.max(0, frame - 8 - idx * 5),
              fps,
              config: { damping: 18, stiffness: 120 },
            });
            return (
              <div
                key={card.label}
                style={{
                  opacity: enter,
                  transform: `translateY(${(1 - enter) * 20}px)`,
                  padding: "28px 30px",
                  borderRadius: 16,
                  background: COLORS.surface,
                  border: `1px solid ${COLORS.border}`,
                  display: "flex",
                  flexDirection: "column",
                  justifyContent: "space-between",
                  gap: 12,
                }}
              >
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: 8,
                    fontSize: 14,
                    fontWeight: 600,
                    color: COLORS.textSecondary,
                  }}
                >
                  <span
                    style={{
                      width: 8,
                      height: 8,
                      borderRadius: "50%",
                      background: card.accent,
                    }}
                  />
                  {card.label}
                </div>
                <div
                  style={{
                    fontSize: 46,
                    fontWeight: 700,
                    fontFamily: FONTS.mono,
                    lineHeight: 1,
                    color: COLORS.text,
                  }}
                >
                  {card.value}
                </div>
                <div
                  style={{
                    fontSize: 14,
                    color: COLORS.textMuted,
                    fontWeight: 500,
                  }}
                >
                  {card.sub}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Subtle Footer */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          borderTop: `1px solid ${COLORS.border}`,
          paddingTop: 18,
          fontSize: 13.5,
          color: COLORS.textMuted,
        }}
      >
        <span>
          Gen 9 OU · 4 spatial entity layers + 6 RoPE temporal memory layers
        </span>
        <span style={{ color: COLORS.textSecondary }}>
          {(stats.training_trajectories / 1e3).toFixed(1)}k trajectories ·{" "}
          {(stats.belief_tera_top1 * 100).toFixed(1)}% hidden Tera top-1
        </span>
      </div>
    </div>
  );
};
