import React from "react";
import { interpolate, useCurrentFrame } from "remotion";
import type { StatsData } from "../types";
import { COLORS, FONTS, TABULAR } from "./NeuralCockpit";

/**
 * Full-frame Vercel editorial benchmark outro driven by `stats.json`.
 * Scales directly to a 1,000-game evaluation run with zero card clutter.
 */
export const StatsOutro: React.FC<{
  stats: StatsData;
  vertical?: boolean;
}> = ({ stats, vertical = false }) => {
  const frame = useCurrentFrame();

  const rawEnter = interpolate(frame, [0, 18], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const enter = 1 - Math.pow(1 - rawEnter, 3);

  const barProg = interpolate(frame, [6, 46], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const easedBar = 1 - Math.pow(1 - barProg, 3);

  const displayWinPct = stats.win_rate * 100 * easedBar;
  const ciLow = Math.max(0, Math.min(1, stats.wilson_95[0]));
  const ciHigh = Math.max(0, Math.min(1, stats.wilson_95[1]));

  const elo = stats.elo_summary;
  const eloNet = elo ? elo.end - elo.start : 0;
  const peers = elo
    ? [
        {
          label: "Ladder rating",
          value: elo.peak.toLocaleString(),
          detail1: `Peak ELO, ${elo.start.toLocaleString()} to ${elo.end.toLocaleString()} (${eloNet >= 0 ? "+" : ""}${eloNet})`,
          detail2: `Beat peak opponent at ${elo.peak_opponent.toLocaleString()} ELO`,
        },
        {
          label: "Decision latency",
          value: `${stats.median_latency_ms.toFixed(1)} ms`,
          detail1: `Median latency, p95 ${stats.p95_latency_ms.toFixed(1)} ms`,
          detail2: `${stats.fallbacks.toLocaleString()} illegal-action fallbacks`,
        },
        {
          label: "Tactical play",
          value: `${(stats.non_forced_switch_rate * 100).toFixed(1)}%`,
          detail1: "Non-forced switch rate",
          detail2: `${(stats.tera_battle_rate * 100).toFixed(0)}% battles with Terastallization`,
        },
        {
          label: "Hidden-set inference",
          value: `${(stats.belief_ability_top1 * 100).toFixed(1)}%`,
          detail1: `Ability top-1, ${(stats.belief_item_top1 * 100).toFixed(1)}% item top-1`,
          detail2: `${(stats.belief_move_top4_recall * 100).toFixed(1)}% move top-4, ${(stats.belief_tera_top1 * 100).toFixed(1)}% Tera`,
        },
      ]
    : [
        {
          label: "Decision latency",
          value: `${stats.median_latency_ms.toFixed(1)} ms`,
          detail1: `Median latency, p95 ${stats.p95_latency_ms.toFixed(1)} ms`,
          detail2: `${stats.fallbacks.toLocaleString()} illegal-action fallbacks`,
        },
        {
          label: "Tactical play",
          value: `${(stats.non_forced_switch_rate * 100).toFixed(1)}%`,
          detail1: "Non-forced switch rate",
          detail2: `${(stats.tera_battle_rate * 100).toFixed(0)}% battles with Terastallization`,
        },
        {
          label: "Hidden-set inference",
          value: `${(stats.belief_ability_top1 * 100).toFixed(1)}%`,
          detail1: `Ability top-1, ${(stats.belief_item_top1 * 100).toFixed(1)}% item top-1`,
          detail2: `${(stats.belief_move_top4_recall * 100).toFixed(1)}% move top-4, ${(stats.belief_tera_top1 * 100).toFixed(1)}% Tera`,
        },
        {
          label: "Value calibration",
          value: `${(stats.val_value_accuracy * 100).toFixed(1)}%`,
          detail1: `Critic accuracy, ${stats.val_value_brier.toFixed(3)} Brier`,
          detail2: `${(stats.val_action_accuracy * 100).toFixed(1)}% action, ${(stats.val_preview_top1 * 100).toFixed(1)}% lead`,
        },
      ];

  const svgW = 820;
  const winBarW = svgW * stats.win_rate * easedBar;
  const ciLowX = svgW * ciLow;
  const ciHighX = svgW * ciHigh;
  const ciLabelX = Math.max(72, Math.min(svgW - 72, (ciLowX + ciHighX) / 2));

  return (
    <div
      style={{
        width: "100%",
        height: "100%",
        backgroundColor: COLORS.bg,
        color: COLORS.text,
        fontFamily: FONTS.sans,
        padding: vertical ? "84px 64px 64px 64px" : "76px 96px 64px 96px",
        boxSizing: "border-box",
        display: "flex",
        flexDirection: "column",
        justifyContent: "space-between",
      }}
    >
      {/* Row 1: Header anchored to top margin */}
      <div
        style={{
          display: "flex",
          flexDirection: vertical ? "column" : "row",
          justifyContent: "space-between",
          alignItems: vertical ? "flex-start" : "flex-end",
          gap: vertical ? 16 : 32,
          paddingBottom: 28,
          borderBottom: `1px solid ${COLORS.border}`,
          opacity: enter,
          transform: `translateY(${(1 - enter) * 8}px)`,
        }}
      >
        <div>
          <div
            style={{
              fontSize: vertical ? 50 : 54,
              fontWeight: 500,
              letterSpacing: "-0.05em",
              lineHeight: 1.05,
              color: COLORS.text,
            }}
          >
            {stats.model_name}
          </div>
          <div
            style={{
              marginTop: 10,
              fontSize: vertical ? 22 : 22,
              fontWeight: 400,
              letterSpacing: "-0.015em",
              color: COLORS.textSecondary,
            }}
          >
            {stats.benchmark_label}
          </div>
        </div>

        <div
          style={{
            textAlign: vertical ? "left" : "right",
            flexShrink: 0,
          }}
        >
          <div
            style={{
              ...TABULAR,
              fontSize: vertical ? 20 : 19,
              fontWeight: 500,
              color: COLORS.text,
            }}
          >
            {(stats.parameter_count / 1e6).toFixed(1)}M parameters ·{" "}
            {(stats.training_turns / 1e6).toFixed(2)}M training turns
          </div>
          <div
            style={{
              ...TABULAR,
              marginTop: 5,
              fontSize: vertical ? 18 : 16,
              color: COLORS.textMuted,
            }}
          >
            {stats.header_detail ??
              `${stats.games_played.toLocaleString()}-game held-out evaluation · ${stats.fallbacks.toLocaleString()} fallbacks`}
          </div>
        </div>
      </div>

      {/* Row 2: Full-height two-tier ruled evidence body */}
      <div
        style={{
          flex: 1,
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
        }}
      >
        {/* Upper focal tier: Hero Win Rate + Square Proportion Bar & Wilson 95% CI */}
        <div
          style={{
            flex: vertical ? 0.9 : 1.08,
            display: "grid",
            gridTemplateColumns: vertical ? "1fr" : "0.86fr 1.14fr",
            alignItems: "center",
            columnGap: 72,
            rowGap: vertical ? 36 : 0,
            borderBottom: `1px solid ${COLORS.border}`,
            padding: vertical ? "40px 0" : "24px 0",
          }}
        >
          <div style={{ opacity: enter }}>
            <div
              style={{
                ...TABULAR,
                fontSize: vertical ? 148 : 168,
                fontWeight: 500,
                letterSpacing: "-0.04em",
                lineHeight: 0.94,
                color: COLORS.text,
              }}
            >
              {displayWinPct.toFixed(1)}%
            </div>
            <div
              style={{
                ...TABULAR,
                marginTop: 18,
                fontSize: vertical ? 24 : 22,
                fontWeight: 400,
                color: COLORS.textSecondary,
              }}
            >
              {stats.games_caption ??
                `Win rate across ${stats.games_played.toLocaleString()} held-out games`}
            </div>
          </div>

          <div style={{ opacity: enter }}>
            <div
              style={{
                ...TABULAR,
                fontSize: vertical ? 38 : 40,
                fontWeight: 500,
                letterSpacing: "-0.03em",
                lineHeight: 1.12,
                color: COLORS.text,
              }}
            >
              {stats.wins.toLocaleString()} wins, {stats.losses.toLocaleString()}{" "}
              losses
            </div>
            <div
              style={{
                ...TABULAR,
                marginTop: 10,
                fontSize: vertical ? 21 : 20,
                fontWeight: 400,
                color: COLORS.textSecondary,
              }}
            >
              95% Wilson interval: {(ciLow * 100).toFixed(1)}% to{" "}
              {(ciHigh * 100).toFixed(1)}%
            </div>

            {/* Honest zero-baseline square win/loss proportion bar */}
            <svg
              viewBox={`0 0 ${svgW} 102`}
              style={{
                width: "100%",
                height: "auto",
                display: "block",
                marginTop: 28,
              }}
            >
              {/* 50% even reference label & dashed line */}
              <text
                x={svgW / 2}
                y={14}
                fill={COLORS.textMuted}
                fontSize={15}
                fontWeight={500}
                fontFamily={FONTS.sans}
                textAnchor="middle"
                style={TABULAR}
              >
                50% even
              </text>
              <line
                x1={svgW / 2}
                y1={20}
                x2={svgW / 2}
                y2={58}
                stroke={COLORS.textMuted}
                strokeWidth={1}
                strokeDasharray="4 4"
              />

              {/* Square full-scale track and win proportion bar */}
              <rect
                x={0}
                y={28}
                width={svgW}
                height={26}
                fill={COLORS.track}
              />
              <rect
                x={0}
                y={28}
                width={Math.max(2, winBarW)}
                height={26}
                fill={COLORS.text}
              />

              {/* 95% Wilson confidence interval bracket */}
              <line
                x1={ciLowX}
                y1={66}
                x2={ciHighX}
                y2={66}
                stroke={COLORS.blue}
                strokeWidth={2}
              />
              <line
                x1={ciLowX}
                y1={61}
                x2={ciLowX}
                y2={71}
                stroke={COLORS.blue}
                strokeWidth={2}
              />
              <line
                x1={ciHighX}
                y1={61}
                x2={ciHighX}
                y2={71}
                stroke={COLORS.blue}
                strokeWidth={2}
              />

              {/* Baseline scale labels */}
              <text
                x={0}
                y={96}
                fill={COLORS.textMuted}
                fontSize={15}
                fontFamily={FONTS.sans}
                style={TABULAR}
              >
                0%
              </text>
              <text
                x={ciLabelX}
                y={96}
                fill={COLORS.blue}
                fontSize={14}
                fontWeight={500}
                fontFamily={FONTS.sans}
                textAnchor="middle"
              >
                95% CI
              </text>
              <text
                x={svgW}
                y={96}
                fill={COLORS.textMuted}
                fontSize={15}
                fontFamily={FONTS.sans}
                textAnchor="end"
                style={TABULAR}
              >
                100%
              </text>
            </svg>
          </div>
        </div>

        {/* Lower tier: Hairline-ruled peer metrics (zero repeated card boxes) */}
        <div
          style={{
            flex: vertical ? 1.1 : 0.92,
            display: "grid",
            gridTemplateColumns: vertical ? "1fr 1fr" : "repeat(4, 1fr)",
            alignItems: "stretch",
          }}
        >
          {peers.map((peer, idx) => {
            const pRaw = interpolate(
              frame,
              [10 + idx * 4, 28 + idx * 4],
              [0, 1],
              { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
            );
            const pEnter = 1 - Math.pow(1 - pRaw, 3);

            const hasRightBorder = vertical ? idx % 2 === 0 : idx < 3;
            const hasBottomBorder = vertical ? idx < 2 : false;
            const padLeft = vertical
              ? idx % 2 === 0
                ? 0
                : 32
              : idx === 0
              ? 0
              : 32;
            const padRight = vertical
              ? idx % 2 === 0
                ? 32
                : 0
              : idx === 3
              ? 0
              : 32;

            return (
              <div
                key={peer.label}
                style={{
                  opacity: pEnter,
                  transform: `translateY(${(1 - pEnter) * 10}px)`,
                  paddingTop: vertical ? 36 : 32,
                  paddingBottom: vertical ? 36 : 32,
                  paddingLeft: padLeft,
                  paddingRight: padRight,
                  borderRight: hasRightBorder
                    ? `1px solid ${COLORS.border}`
                    : "none",
                  borderBottom: hasBottomBorder
                    ? `1px solid ${COLORS.border}`
                    : "none",
                  display: "flex",
                  flexDirection: "column",
                  justifyContent: "center",
                }}
              >
                <div
                  style={{
                    fontSize: vertical ? 21 : 20,
                    fontWeight: 500,
                    color: COLORS.textSecondary,
                  }}
                >
                  {peer.label}
                </div>
                <div
                  style={{
                    ...TABULAR,
                    marginTop: 18,
                    fontSize: vertical ? 66 : 66,
                    fontWeight: 500,
                    letterSpacing: "-0.03em",
                    lineHeight: 1.02,
                    color: COLORS.text,
                  }}
                >
                  {peer.value}
                </div>
                <div
                  style={{
                    ...TABULAR,
                    marginTop: 22,
                    fontSize: vertical ? 19 : 18,
                    lineHeight: 1.45,
                    color: COLORS.textSecondary,
                  }}
                >
                  {peer.detail1}
                </div>
                <div
                  style={{
                    ...TABULAR,
                    marginTop: 4,
                    fontSize: vertical ? 18 : 17,
                    lineHeight: 1.45,
                    color: COLORS.textMuted,
                  }}
                >
                  {peer.detail2}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Row 3: Quiet footer anchored to bottom margin */}
      <div
        style={{
          display: "flex",
          flexDirection: vertical ? "column" : "row",
          justifyContent: "space-between",
          alignItems: vertical ? "flex-start" : "center",
          gap: vertical ? 6 : 16,
          borderTop: `1px solid ${COLORS.border}`,
          paddingTop: 20,
          fontSize: vertical ? 17 : 17,
          color: COLORS.textMuted,
        }}
      >
        <span>
          {stats.footer_left ??
            "Pokémon Gen 9 OU · 4 spatial entity layers and 6 RoPE temporal memory layers"}
        </span>
        <span style={{ ...TABULAR, color: COLORS.textSecondary }}>
          {stats.footer_right ??
            `${(stats.training_trajectories / 1e3).toFixed(1)}k training trajectories · Pure neural inference (zero LLM)`}
        </span>
      </div>
    </div>
  );
};
