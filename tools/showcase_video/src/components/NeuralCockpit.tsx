import React from "react";
import type {
  OpponentBelief,
  RosterMon,
  TelemetryData,
  TelemetryStep,
} from "../types";

export const FONTS = {
  sans: '"Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
  mono: '"JetBrains Mono", ui-monospace, SFMono-Regular, monospace',
};

/**
 * Calm, matte warm-slate studio palette — easy on the eyes next to
 * Pokémon Showdown's bright daylight stage, with zero neon glow.
 */
export const COLORS = {
  bg: "#14161b",
  surface: "#1c1f26",
  inset: "#161920",
  border: "#2a2f3a",
  borderSubtle: "rgba(255, 255, 255, 0.06)",
  text: "#eceff4",
  textSecondary: "#a7b0bf",
  textMuted: "#737d8f",
  blue: "#7aa4de",
  periwinkle: "#a29bd6",
  sage: "#74be99",
  sand: "#deb178",
  coral: "#d7838c",
};

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * Math.max(0, Math.min(1, t));
}

export function lerpArray(a: number[], b: number[], t: number): number[] {
  const n = Math.min(a.length, b.length);
  const out = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    out[i] = lerp(a[i], b[i], t);
  }
  return out;
}

export function familyColor(family: "move" | "switch" | "tera"): string {
  if (family === "tera") return COLORS.periwinkle;
  if (family === "switch") return COLORS.sand;
  return COLORS.blue;
}

export function familyLabel(family: "move" | "switch" | "tera"): string {
  if (family === "tera") return "Tera";
  if (family === "switch") return "Switch";
  return "Move";
}

export function hpColor(hp: number): string {
  if (hp > 0.5) return COLORS.sage;
  if (hp > 0.22) return COLORS.sand;
  return COLORS.coral;
}

const LAYER_LABELS = [
  "Spatial 1",
  "Spatial 2",
  "Spatial 3",
  "Spatial 4",
  "Memory 1",
  "Memory 2",
  "Memory 3",
  "Memory 4",
  "Memory 5",
  "Memory 6",
];

/**
 * 10-layer x 32-channel matte activation heatmap driven by real GELU FFN activations.
 */
export const LayerActivationGrid: React.FC<{
  step: TelemetryStep;
  nextStep: TelemetryStep;
  blend: number;
  width: number;
  height: number;
}> = ({ step, nextStep, blend, width, height }) => {
  const layers = step.layer_activations.length;
  const cols = step.layer_activations[0]?.length || 32;
  const labelW = 68;
  const energyW = 46;
  const gridW = width - labelW - energyW - 12;
  const svgH = height - 28;
  const rowH = Math.floor(svgH / Math.max(1, layers));
  const cellW = gridW / cols;

  return (
    <div style={{ width, height, display: "flex", flexDirection: "column" }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "baseline",
          marginBottom: 8,
        }}
      >
        <span
          style={{
            fontSize: 13,
            fontWeight: 600,
            color: COLORS.text,
            fontFamily: FONTS.sans,
          }}
        >
          Layer Activations
        </span>
        <span
          style={{
            fontSize: 11,
            color: COLORS.textMuted,
            fontFamily: FONTS.sans,
          }}
        >
          4 spatial entity layers · 6 temporal memory layers
        </span>
      </div>

      <svg width={width} height={svgH} style={{ display: "block" }}>
        {step.layer_activations.map((row, rIdx) => {
          const nextRow = nextStep.layer_activations[rIdx] || row;
          const isTemporal = rIdx >= 4;
          const y = rIdx * rowH;
          const energy = lerp(
            step.layer_energies[rIdx] || 10,
            nextStep.layer_energies[rIdx] || 10,
            blend
          );
          const energyFrac = Math.min(1, energy / 46);
          return (
            <g key={rIdx}>
              <text
                x={0}
                y={y + rowH * 0.68}
                fill={COLORS.textSecondary}
                fontSize={11}
                fontWeight={500}
                fontFamily={FONTS.sans}
              >
                {LAYER_LABELS[rIdx] || `Layer ${rIdx + 1}`}
              </text>
              {row.map((val, cIdx) => {
                const v = lerp(val, nextRow[cIdx] ?? val, blend);
                const mag = Math.min(1, Math.abs(v));
                const positive = v >= 0;
                // Gentle desaturated slate-blue (spatial) and dusty periwinkle/sand (temporal)
                const rgb = isTemporal
                  ? positive
                    ? "162, 155, 214"
                    : "215, 131, 140"
                  : positive
                  ? "122, 164, 222"
                  : "116, 190, 153";
                const alpha = 0.08 + mag * 0.78;
                return (
                  <rect
                    key={cIdx}
                    x={labelW + cIdx * cellW + 1.5}
                    y={y + 2.5}
                    width={Math.max(3, cellW - 3)}
                    height={Math.max(5, rowH - 5)}
                    rx={3.5}
                    fill={`rgba(${rgb}, ${alpha.toFixed(3)})`}
                  />
                );
              })}
              {/* Quiet layer magnitude bar */}
              <rect
                x={labelW + gridW + 8}
                y={y + rowH * 0.3}
                width={energyW - 8}
                height={Math.max(4, rowH * 0.4)}
                rx={2.5}
                fill="rgba(255,255,255,0.06)"
              />
              <rect
                x={labelW + gridW + 8}
                y={y + rowH * 0.3}
                width={(energyW - 8) * energyFrac}
                height={Math.max(4, rowH * 0.4)}
                rx={2.5}
                fill={isTemporal ? COLORS.periwinkle : COLORS.blue}
                fillOpacity={0.75}
              />
            </g>
          );
        })}
      </svg>
    </div>
  );
};

/**
 * Clean Spatial Attention Focus panel (top attended Pokémon + soft 27x27 matrix).
 */
export const SpatialAttentionPanel: React.FC<{
  step: TelemetryStep;
  nextStep: TelemetryStep;
  blend: number;
  width: number;
  height: number;
}> = ({ step, nextStep, blend, width, height }) => {
  const matSize = Math.min(height - 34, 210);
  const cell = matSize / 27;
  const attnNorm = lerpArray(
    step.spatial_entity_attn_norm,
    nextStep.spatial_entity_attn_norm,
    blend
  );
  const attnRaw = lerpArray(
    step.spatial_entity_attn_raw,
    nextStep.spatial_entity_attn_raw,
    blend
  );

  const entities: {
    label: string;
    side: "P" | "O";
    norm: number;
    raw: number;
    active: boolean;
  }[] = [];
  for (let i = 0; i < 6; i++) {
    const mon = step.player_roster[i];
    if (mon) {
      entities.push({
        label: mon.species,
        side: "P",
        norm: attnNorm[i] ?? 0,
        raw: attnRaw[i] ?? 0,
        active: mon.active,
      });
    }
  }
  for (let i = 0; i < 6; i++) {
    const mon = step.opponent_roster[i];
    if (mon) {
      entities.push({
        label: mon.species,
        side: "O",
        norm: attnNorm[6 + i] ?? 0,
        raw: attnRaw[6 + i] ?? 0,
        active: mon.active,
      });
    }
  }
  const topEntities = [...entities].sort((a, b) => b.raw - a.raw).slice(0, 6);

  return (
    <div style={{ width, height, display: "flex", flexDirection: "column" }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "baseline",
          marginBottom: 10,
        }}
      >
        <span style={{ fontSize: 13, fontWeight: 600, color: COLORS.text }}>
          Entity Attention
        </span>
        <span style={{ fontSize: 11, color: COLORS.textMuted }}>
          Layer 4 focus · 27×27 map
        </span>
      </div>

      <div style={{ display: "flex", gap: 18, alignItems: "center", flex: 1 }}>
        <div
          style={{
            flex: 1,
            display: "flex",
            flexDirection: "column",
            gap: 10,
          }}
        >
          {topEntities.map((ent, idx) => {
            const barColor = ent.side === "O" ? COLORS.coral : COLORS.blue;
            return (
              <div
                key={`${ent.side}-${ent.label}-${idx}`}
                style={{ display: "flex", flexDirection: "column", gap: 4 }}
              >
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    fontSize: 12,
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: 7 }}>
                    <span
                      style={{
                        width: 6,
                        height: 6,
                        borderRadius: "50%",
                        background: barColor,
                        flexShrink: 0,
                      }}
                    />
                    <span
                      style={{
                        fontWeight: ent.active ? 700 : 500,
                        color: ent.active ? COLORS.text : COLORS.textSecondary,
                      }}
                    >
                      {ent.label}
                    </span>
                  </div>
                  <span
                    style={{
                      fontFamily: FONTS.mono,
                      fontSize: 11,
                      color: COLORS.textMuted,
                    }}
                  >
                    {(ent.raw * 100).toFixed(1)}%
                  </span>
                </div>
                <div
                  style={{
                    height: 6,
                    borderRadius: 99,
                    background: "rgba(255,255,255,0.06)",
                    overflow: "hidden",
                  }}
                >
                  <div
                    style={{
                      width: `${Math.max(5, ent.norm * 100)}%`,
                      height: "100%",
                      borderRadius: 99,
                      background: barColor,
                      opacity: 0.85,
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>

        {/* Soft muted 27x27 attention grid */}
        <svg
          width={matSize}
          height={matSize}
          style={{
            borderRadius: 8,
            border: `1px solid ${COLORS.border}`,
            background: COLORS.inset,
            flexShrink: 0,
          }}
        >
          {step.spatial_attn_matrix.map((row, r) =>
            row.map((val, c) => {
              const alpha = Math.min(0.92, val * 4.2);
              if (alpha < 0.05) return null;
              const isActionRow = r === 14 + step.chosen_action_id;
              return (
                <rect
                  key={`${r}-${c}`}
                  x={c * cell}
                  y={r * cell}
                  width={cell + 0.35}
                  height={cell + 0.35}
                  fill={
                    isActionRow
                      ? `rgba(222, 177, 120, ${Math.min(0.95, alpha * 1.25).toFixed(2)})`
                      : `rgba(122, 164, 222, ${alpha.toFixed(2)})`
                  }
                />
              );
            })
          )}
        </svg>
      </div>
    </div>
  );
};

/**
 * Combined Temporal RoPE Turn Memory + 51-Bin Win Distribution (bottom-right card).
 */
export const MemoryAndCriticPanel: React.FC<{
  step: TelemetryStep;
  nextStep: TelemetryStep;
  blend: number;
  totalSteps: number;
  width: number;
  height: number;
}> = ({ step, nextStep, blend, totalSteps, width, height }) => {
  const memH = Math.floor(height * 0.41);
  const distH = Math.floor(height * 0.38);

  const barW = (width - 4) / Math.max(1, totalSteps);
  const peak = step.temporal_attn_peak;
  const mean = step.temporal_attn_mean;

  const binsLong = lerpArray(step.v_bins_long, nextStep.v_bins_long, blend);
  const binsShort = lerpArray(step.v_bins_short, nextStep.v_bins_short, blend);
  const maxBin = Math.max(0.08, ...binsLong, ...binsShort);
  const binW = width / binsLong.length;

  const toAreaPath = (bins: number[], h: number) => {
    const pts = bins.map((v, i) => {
      const x = (i + 0.5) * binW;
      const y = h - (v / maxBin) * (h - 10);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    return `M 0,${h} L ${pts.join(" L ")} L ${width},${h} Z`;
  };
  const toLinePath = (bins: number[], h: number) => {
    const pts = bins.map((v, i) => {
      const x = (i + 0.5) * binW;
      const y = h - (v / maxBin) * (h - 10);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    return `M ${pts.join(" L ")}`;
  };

  return (
    <div
      style={{
        width,
        height,
        display: "flex",
        flexDirection: "column",
        justifyContent: "space-between",
      }}
    >
      {/* Top: Temporal Turn Memory */}
      <div>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "baseline",
            marginBottom: 6,
          }}
        >
          <span style={{ fontSize: 13, fontWeight: 600, color: COLORS.text }}>
            Battle Memory
          </span>
          <span style={{ fontSize: 11, color: COLORS.textMuted }}>
            Attention over past turns
          </span>
        </div>
        <svg
          width={width}
          height={memH}
          style={{
            background: COLORS.inset,
            borderRadius: 8,
            border: `1px solid ${COLORS.borderSubtle}`,
            display: "block",
          }}
        >
          {Array.from({ length: totalSteps }).map((_, idx) => {
            const isPast = idx <= step.step_index;
            const isCurrent = idx === step.step_index;
            const peakW = isPast ? peak[idx] || 0 : 0;
            const meanW = isPast ? mean[idx] || 0 : 0;
            const plotH = memH - 18;
            const hPeak = Math.max(isPast ? 4 : 2, peakW * plotH);
            const hMean = Math.max(0, meanW * plotH);
            const x = 2 + idx * barW;
            return (
              <g key={idx}>
                <rect
                  x={x + 1.5}
                  y={plotH - hPeak + 4}
                  width={Math.max(3, barW - 3)}
                  height={hPeak}
                  rx={2.5}
                  fill={
                    !isPast
                      ? "rgba(255,255,255,0.04)"
                      : isCurrent
                      ? COLORS.blue
                      : `rgba(162,155,214,${(0.22 + peakW * 0.65).toFixed(2)})`
                  }
                />
                {isPast && hMean > 2 && (
                  <rect
                    x={x + 1.5}
                    y={plotH - hMean + 4}
                    width={Math.max(3, barW - 3)}
                    height={hMean}
                    rx={2.5}
                    fill={isCurrent ? COLORS.text : COLORS.periwinkle}
                    fillOpacity={0.85}
                  />
                )}
              </g>
            );
          })}
          <text
            x={8}
            y={memH - 4}
            fill={COLORS.textMuted}
            fontSize={10}
            fontFamily={FONTS.sans}
          >
            Turn 1
          </text>
          <text
            x={width - 8}
            y={memH - 4}
            fill={COLORS.textMuted}
            fontSize={10}
            fontFamily={FONTS.sans}
            textAnchor="end"
          >
            Turn {step.showdown_turn}
          </text>
        </svg>
      </div>

      {/* Bottom: 51-Bin Win Distribution */}
      <div>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "baseline",
            marginBottom: 6,
          }}
        >
          <span style={{ fontSize: 13, fontWeight: 600, color: COLORS.text }}>
            Value Distribution
          </span>
          <span style={{ fontSize: 11, color: COLORS.textMuted }}>
            <span style={{ color: COLORS.blue }}>● Long-term</span>{" "}
            <span style={{ color: COLORS.sand, marginLeft: 8 }}>
              ⋯ Short-term
            </span>
          </span>
        </div>
        <svg
          width={width}
          height={distH}
          style={{
            background: COLORS.inset,
            borderRadius: 8,
            border: `1px solid ${COLORS.borderSubtle}`,
            display: "block",
          }}
        >
          <line
            x1={width / 2}
            y1={0}
            x2={width / 2}
            y2={distH}
            stroke="rgba(255,255,255,0.1)"
            strokeDasharray="3 3"
          />
          <path d={toAreaPath(binsLong, distH)} fill="rgba(122,164,222,0.22)" />
          <path
            d={toLinePath(binsLong, distH)}
            fill="none"
            stroke={COLORS.blue}
            strokeWidth={2}
          />
          <path
            d={toLinePath(binsShort, distH)}
            fill="none"
            stroke={COLORS.sand}
            strokeWidth={1.6}
            strokeDasharray="4 3"
          />
          <text
            x={8}
            y={15}
            fill={COLORS.coral}
            fontSize={10}
            fontFamily={FONTS.sans}
          >
            Loss
          </text>
          <text
            x={width - 8}
            y={15}
            fill={COLORS.sage}
            fontSize={10}
            fontFamily={FONTS.sans}
            textAnchor="end"
          >
            Win
          </text>
        </svg>
      </div>
    </div>
  );
};

/**
 * Right-top card: Decision distribution + calm Win Probability & Trajectory.
 */
export const DecisionAndWinCard: React.FC<{
  telemetry: TelemetryData;
  step: TelemetryStep;
  nextStep: TelemetryStep;
  blend: number;
  width: number;
  height: number;
}> = ({ telemetry, step, nextStep, blend, width, height }) => {
  const winProb = lerp(step.v_win_prob, nextStep.v_win_prob, blend);
  const winColor =
    winProb >= 0.55 ? COLORS.sage : winProb >= 0.28 ? COLORS.sand : COLORS.coral;

  const sparkW = width - 32;
  const sparkH = 62;
  const curve = telemetry.win_prob_curve;
  const xScale = (i: number) =>
    (i / Math.max(1, curve.length - 1)) * (sparkW - 12) + 6;
  const yScale = (v: number) => sparkH - 6 - v * (sparkH - 12);

  const pts: string[] = [];
  for (let i = 0; i <= step.step_index && i < curve.length; i++) {
    pts.push(`${xScale(i).toFixed(1)},${yScale(curve[i].v).toFixed(1)}`);
  }
  const curX = xScale(
    step.step_index + blend * (nextStep.step_index - step.step_index)
  );
  const curY = yScale(winProb);
  pts.push(`${curX.toFixed(1)},${curY.toFixed(1)}`);

  return (
    <div
      style={{
        width,
        height,
        padding: 16,
        background: COLORS.surface,
        border: `1px solid ${COLORS.border}`,
        borderRadius: 12,
        boxSizing: "border-box",
        display: "flex",
        flexDirection: "column",
        justifyContent: "space-between",
        gap: 10,
      }}
    >
      {/* Top row: Turn decision + Win probability */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
        }}
      >
        <div>
          <div style={{ fontSize: 12, color: COLORS.textMuted, fontWeight: 500 }}>
            Turn {step.showdown_turn} · {step.player_active} vs{" "}
            {step.opponent_active}
          </div>
          <div
            style={{
              fontSize: 21,
              fontWeight: 700,
              color: COLORS.text,
              marginTop: 2,
            }}
          >
            {step.chosen_label}
          </div>
        </div>
        <div style={{ textAlign: "right" }}>
          <div
            style={{
              fontSize: 30,
              fontWeight: 700,
              fontFamily: FONTS.mono,
              color: winColor,
              lineHeight: 1,
            }}
          >
            {(winProb * 100).toFixed(0)}%
          </div>
          <div style={{ fontSize: 11, color: COLORS.textMuted, marginTop: 3 }}>
            Win estimate · {step.latency_ms.toFixed(0)} ms
          </div>
        </div>
      </div>

      {/* Top 4 legal action bars */}
      <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
        {step.policy_cards.slice(0, 4).map((card) => {
          const col = familyColor(card.family);
          return (
            <div
              key={card.action_id}
              style={{
                padding: "7px 10px",
                borderRadius: 8,
                background: card.chosen
                  ? "rgba(255, 255, 255, 0.05)"
                  : COLORS.inset,
                border: card.chosen
                  ? `1px solid ${col}66`
                  : `1px solid ${COLORS.borderSubtle}`,
                display: "flex",
                flexDirection: "column",
                gap: 5,
              }}
            >
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <span
                    style={{
                      fontSize: 10.5,
                      fontWeight: 600,
                      padding: "1px 7px",
                      borderRadius: 99,
                      background: `${col}22`,
                      color: col,
                    }}
                  >
                    {familyLabel(card.family)}
                  </span>
                  <span
                    style={{
                      fontSize: 13.5,
                      fontWeight: card.chosen ? 700 : 500,
                      color: card.chosen ? COLORS.text : COLORS.textSecondary,
                    }}
                  >
                    {card.label}
                  </span>
                </div>
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: 12,
                    fontFamily: FONTS.mono,
                    fontSize: 12,
                  }}
                >
                  <span style={{ color: COLORS.textMuted, fontSize: 11 }}>
                    Q {(card.q_win_prob * 100).toFixed(0)}%
                  </span>
                  <span
                    style={{
                      color: card.chosen ? COLORS.text : COLORS.textSecondary,
                      fontWeight: card.chosen ? 700 : 500,
                      width: 44,
                      textAlign: "right",
                    }}
                  >
                    {(card.prob * 100).toFixed(1)}%
                  </span>
                </div>
              </div>
              <div
                style={{
                  height: 5,
                  borderRadius: 99,
                  background: "rgba(255,255,255,0.06)",
                  overflow: "hidden",
                }}
              >
                <div
                  style={{
                    width: `${Math.max(2, card.prob * 100)}%`,
                    height: "100%",
                    borderRadius: 99,
                    background: col,
                    opacity: card.chosen ? 0.95 : 0.55,
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>

      {/* Subtle comeback win-prob sparkline */}
      <svg
        width={sparkW}
        height={sparkH}
        style={{
          background: COLORS.inset,
          borderRadius: 8,
          border: `1px solid ${COLORS.borderSubtle}`,
          display: "block",
        }}
      >
        <line
          x1={0}
          y1={sparkH / 2}
          x2={sparkW}
          y2={sparkH / 2}
          stroke="rgba(255,255,255,0.08)"
          strokeDasharray="3 3"
        />
        <polyline
          points={pts.join(" ")}
          fill="none"
          stroke={winColor}
          strokeWidth={2.2}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <circle cx={curX} cy={curY} r={4.5} fill={winColor} />
      </svg>
    </div>
  );
};

/**
 * Right-bottom compact card: Your Team HP + Opponent Hidden-Set Reads side by side.
 */
export const TeamsAndBeliefsCard: React.FC<{
  playerRoster: RosterMon[];
  opponentBeliefs: OpponentBelief[];
  playerAlive: number;
  opponentAlive: number;
  width: number;
  height: number;
}> = ({
  playerRoster,
  opponentBeliefs,
  playerAlive,
  opponentAlive,
  width,
  height,
}) => {
  return (
    <div
      style={{
        width,
        height,
        padding: "14px 16px",
        background: COLORS.surface,
        border: `1px solid ${COLORS.border}`,
        borderRadius: 12,
        boxSizing: "border-box",
        display: "grid",
        gridTemplateColumns: "0.86fr 1.14fr",
        gap: 16,
      }}
    >
      {/* Left: Your Team */}
      <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "baseline",
            marginBottom: 2,
          }}
        >
          <span style={{ fontSize: 12.5, fontWeight: 600, color: COLORS.text }}>
            Your Team
          </span>
          <span
            style={{
              fontSize: 11.5,
              fontFamily: FONTS.mono,
              color: COLORS.textMuted,
            }}
          >
            {playerAlive}/6
          </span>
        </div>
        {playerRoster.map((mon) => (
          <div
            key={mon.slot}
            style={{
              display: "flex",
              flexDirection: "column",
              gap: 3,
              opacity: mon.fainted ? 0.34 : 1,
            }}
          >
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                fontSize: 12,
              }}
            >
              <span
                style={{
                  fontWeight: mon.active ? 700 : 500,
                  color: mon.active ? COLORS.text : COLORS.textSecondary,
                  textDecoration: mon.fainted ? "line-through" : "none",
                }}
              >
                {mon.species}
                {mon.terastallized ? ` · ${mon.tera_type}` : ""}
              </span>
              <span
                style={{
                  fontFamily: FONTS.mono,
                  fontSize: 11,
                  color: mon.fainted ? COLORS.coral : hpColor(mon.hp),
                }}
              >
                {mon.fainted ? "KO" : `${Math.round(mon.hp * 100)}%`}
              </span>
            </div>
            <div
              style={{
                height: 4,
                borderRadius: 99,
                background: "rgba(255,255,255,0.06)",
                overflow: "hidden",
              }}
            >
              <div
                style={{
                  width: `${mon.hp * 100}%`,
                  height: "100%",
                  borderRadius: 99,
                  background: hpColor(mon.hp),
                }}
              />
            </div>
          </div>
        ))}
      </div>

      {/* Right: Opponent Hidden-Set Reads */}
      <div
        style={{
          display: "flex",
          flexDirection: "column",
          gap: 6,
          borderLeft: `1px solid ${COLORS.borderSubtle}`,
          paddingLeft: 14,
        }}
      >
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "baseline",
            marginBottom: 2,
          }}
        >
          <span style={{ fontSize: 12.5, fontWeight: 600, color: COLORS.text }}>
            Opponent Set Reads
          </span>
          <span style={{ fontSize: 10.5, color: COLORS.textMuted }}>
            <span style={{ color: COLORS.periwinkle }}>● Est.</span>{" "}
            <span style={{ color: COLORS.sage, marginLeft: 6 }}>● Seen</span>
          </span>
        </div>
        {opponentBeliefs.map((b) => {
          const itemCol = b.item.confirmed ? COLORS.sage : COLORS.periwinkle;
          const teraCol = b.tera.confirmed ? COLORS.sage : COLORS.periwinkle;
          return (
            <div
              key={b.slot}
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: 6,
                opacity: b.fainted ? 0.34 : 1,
                fontSize: 11.5,
                padding: "2px 0",
              }}
            >
              <span
                style={{
                  fontWeight: b.active ? 700 : 500,
                  color: b.active ? COLORS.text : COLORS.textSecondary,
                  textDecoration: b.fainted ? "line-through" : "none",
                  whiteSpace: "nowrap",
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  maxWidth: 110,
                }}
              >
                {b.species}
              </span>
              <div style={{ display: "flex", gap: 5, alignItems: "center" }}>
                <span
                  style={{
                    fontSize: 10.5,
                    padding: "1px 6px",
                    borderRadius: 5,
                    background: `${teraCol}1a`,
                    color: teraCol,
                    whiteSpace: "nowrap",
                  }}
                >
                  {b.tera.predicted}
                  {b.tera.confirmed ? " ✓" : ""}
                </span>
                <span
                  style={{
                    fontSize: 10.5,
                    padding: "1px 6px",
                    borderRadius: 5,
                    background: `${itemCol}1a`,
                    color: itemCol,
                    whiteSpace: "nowrap",
                    maxWidth: 115,
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                  }}
                >
                  {b.item.predicted}
                </span>
              </div>
            </div>
          );
        })}
        <div
          style={{
            marginTop: "auto",
            display: "flex",
            justifyContent: "space-between",
            fontSize: 11,
            color: COLORS.textMuted,
            paddingTop: 4,
            borderTop: `1px solid ${COLORS.borderSubtle}`,
          }}
        >
          <span>Remaining</span>
          <span style={{ fontFamily: FONTS.mono }}>{opponentAlive}/6</span>
        </div>
      </div>
    </div>
  );
};
