import React from "react";
import type {
  OpponentBelief,
  RosterMon,
  TelemetryData,
  TelemetryStep,
} from "../types";

export const FONTS = {
  sans: '"Geist", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
  mono: '"Geist Mono", ui-monospace, SFMono-Regular, monospace',
};

/**
 * Vercel Light Theme foundation palette — monochrome-first neutral surfaces
 * with 1px structural hairlines and restrained semantic data accents.
 */
export const COLORS = {
  bg: "#FFFFFF",
  surface: "#FAFAFA",
  track: "#EFEFEF",
  cellBase: "#F5F5F5",
  border: "#EAEAEA",
  borderSubtle: "#F2F2F2",
  borderStrong: "#D4D4D4",
  text: "#171717",
  textSecondary: "#4D4D4D",
  textMuted: "#666666",
  barInactive: "#D4D4D4",
  barMid: "#737373",
  blue: "#0070F3",
  blueSoft: "#93C5FD",
  green: "#15803D",
  greenBar: "#16A34A",
  amber: "#D97706",
  amberText: "#B45309",
  red: "#DC2626",
  redText: "#B91C1C",
};

export const TABULAR: React.CSSProperties = {
  fontVariantNumeric: "tabular-nums",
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

export function familyLabel(family: "move" | "switch" | "tera"): string {
  if (family === "tera") return "Tera";
  if (family === "switch") return "Switch";
  return "Move";
}

export function familyTextColor(family: "move" | "switch" | "tera"): string {
  if (family === "tera") return COLORS.blue;
  if (family === "switch") return COLORS.amberText;
  return COLORS.textMuted;
}

export function hpColor(hp: number): string {
  if (hp > 0.5) return COLORS.greenBar;
  if (hp > 0.22) return COLORS.amber;
  return COLORS.red;
}

const LAYER_IDS = [
  "SP-1",
  "SP-2",
  "SP-3",
  "SP-4",
  "TM-1",
  "TM-2",
  "TM-3",
  "TM-4",
  "TM-5",
  "TM-6",
];

/**
 * 10-layer x 32-channel square GELU FFN activation matrix + shared-scale energy lane.
 */
export const LayerActivationGrid: React.FC<{
  step: TelemetryStep;
  nextStep: TelemetryStep;
  blend: number;
  maxEnergy: number;
  width: number;
  height: number;
}> = ({ step, nextStep, blend, maxEnergy, width, height }) => {
  const layers = step.layer_activations.length;
  const cols = step.layer_activations[0]?.length || 32;

  const headerH = 26;
  const svgH = Math.max(120, height - headerH);
  const colHeaderH = 18;
  const splitGap = 12;
  const labelW = 46;
  const energyBarW = 64;
  const energyValW = 34;
  const gapAfterLabel = 10;
  const gapBeforeEnergy = 14;
  const gapBeforeVal = 6;
  const gridX = labelW + gapAfterLabel;
  const gridW =
    width - gridX - gapBeforeEnergy - energyBarW - gapBeforeVal - energyValW;
  const energyX = gridX + gridW + gapBeforeEnergy;
  const cellW = gridW / cols;
  const availRowH = svgH - colHeaderH - splitGap;
  const rowH = availRowH / Math.max(1, layers);
  const scaleMax = Math.max(50, Math.ceil(maxEnergy / 20) * 20);

  return (
    <div style={{ width, height, display: "flex", flexDirection: "column" }}>
      <div
        style={{
          height: headerH,
          display: "flex",
          justifyContent: "space-between",
          alignItems: "baseline",
        }}
      >
        <span
          style={{
            fontSize: 14,
            fontWeight: 500,
            letterSpacing: "-0.02em",
            color: COLORS.text,
            fontFamily: FONTS.sans,
          }}
        >
          Layer activations
        </span>
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 14,
            fontSize: 11.5,
            color: COLORS.textMuted,
          }}
        >
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <span
              style={{
                width: 8,
                height: 8,
                background: COLORS.blue,
                display: "inline-block",
              }}
            />
            Spatial (4)
          </span>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <span
              style={{
                width: 8,
                height: 8,
                background: COLORS.text,
                display: "inline-block",
              }}
            />
            Temporal (6)
          </span>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <span
              style={{
                width: 8,
                height: 8,
                background: "rgba(180, 83, 9, 0.58)",
                display: "inline-block",
              }}
            />
            Negative
          </span>
        </div>
      </div>

      <svg width={width} height={svgH} style={{ display: "block" }}>
        {/* Column headers */}
        <text
          x={0}
          y={11}
          fill={COLORS.textMuted}
          fontSize={10.5}
          fontWeight={500}
          fontFamily={FONTS.sans}
        >
          Layer
        </text>
        <text
          x={gridX}
          y={11}
          fill={COLORS.textMuted}
          fontSize={10.5}
          fontWeight={500}
          fontFamily={FONTS.sans}
        >
          32 GELU FFN channels
        </text>
        <text
          x={width}
          y={11}
          fill={COLORS.textMuted}
          fontSize={10.5}
          fontWeight={500}
          fontFamily={FONTS.sans}
          textAnchor="end"
        >
          Norm (0–{scaleMax})
        </text>

        {/* Horizontal hairline separating spatial and temporal blocks */}
        <line
          x1={0}
          y1={colHeaderH + 4 * rowH + splitGap / 2}
          x2={width}
          y2={colHeaderH + 4 * rowH + splitGap / 2}
          stroke={COLORS.border}
          strokeWidth={1}
        />

        {step.layer_activations.map((row, rIdx) => {
          const nextRow = nextStep.layer_activations[rIdx] || row;
          const isTemporal = rIdx >= 4;
          const y = colHeaderH + rIdx * rowH + (isTemporal ? splitGap : 0);
          const cellPadY = 2.5;
          const cellH = Math.max(6, rowH - cellPadY * 2);
          const energy = lerp(
            step.layer_energies[rIdx] || 0,
            nextStep.layer_energies[rIdx] || 0,
            blend
          );
          const energyFrac = Math.max(0, Math.min(1, energy / scaleMax));
          const barH = Math.max(6, Math.round(cellH * 0.48));
          const barY = y + (rowH - barH) / 2;

          return (
            <g key={rIdx}>
              <text
                x={0}
                y={y + rowH * 0.66}
                fill={isTemporal ? COLORS.text : COLORS.blue}
                fontSize={11}
                fontWeight={500}
                fontFamily={FONTS.mono}
              >
                {LAYER_IDS[rIdx] || `L-${rIdx + 1}`}
              </text>

              {row.map((val, cIdx) => {
                const v = lerp(val, nextRow[cIdx] ?? val, blend);
                const mag = Math.min(1, Math.abs(v));
                const positive = v >= 0;
                const fill =
                  mag < 0.03
                    ? COLORS.cellBase
                    : !positive
                    ? `rgba(180, 83, 9, ${(0.12 + mag * 0.58).toFixed(3)})`
                    : isTemporal
                    ? `rgba(23, 23, 23, ${(0.08 + mag * 0.78).toFixed(3)})`
                    : `rgba(0, 112, 243, ${(0.08 + mag * 0.72).toFixed(3)})`;
                return (
                  <rect
                    key={cIdx}
                    x={gridX + cIdx * cellW + 1}
                    y={y + cellPadY}
                    width={Math.max(3, cellW - 2)}
                    height={cellH}
                    fill={fill}
                  />
                );
              })}

              {/* Shared-scale square layer norm bar */}
              <rect
                x={energyX}
                y={barY}
                width={energyBarW}
                height={barH}
                fill={COLORS.track}
              />
              <rect
                x={energyX}
                y={barY}
                width={Math.max(1, energyBarW * energyFrac)}
                height={barH}
                fill={isTemporal ? COLORS.text : COLORS.blue}
              />
              <text
                x={width}
                y={y + rowH * 0.66}
                fill={COLORS.textSecondary}
                fontSize={11}
                fontWeight={400}
                fontFamily={FONTS.sans}
                textAnchor="end"
                style={TABULAR}
              >
                {energy.toFixed(0)}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
};

/**
 * Spatial Entity Attention: shared-lane square bars + crisp square 27x27 matrix.
 */
export const SpatialAttentionPanel: React.FC<{
  step: TelemetryStep;
  nextStep: TelemetryStep;
  blend: number;
  width: number;
  height: number;
  stacked?: boolean;
}> = ({ step, nextStep, blend, width, height, stacked = false }) => {
  const attnRaw = lerpArray(
    step.spatial_entity_attn_raw,
    nextStep.spatial_entity_attn_raw,
    blend
  );

  const entities: {
    label: string;
    side: "P" | "O";
    raw: number;
    active: boolean;
  }[] = [];
  for (let i = 0; i < 6; i++) {
    const mon = step.player_roster[i];
    if (mon) {
      entities.push({
        label: mon.species,
        side: "P",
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
        raw: attnRaw[6 + i] ?? 0,
        active: mon.active,
      });
    }
  }
  const topEntities = [...entities].sort((a, b) => b.raw - a.raw).slice(0, 6);
  const maxRaw = Math.max(0.05, ...topEntities.map((e) => e.raw));

  const matSize = stacked
    ? Math.min(200, width - 20)
    : Math.min(height - 54, 198);
  const cell = matSize / 27;

  return (
    <div style={{ width, height, display: "flex", flexDirection: "column" }}>
      <div
        style={{
          height: 26,
          display: "flex",
          justifyContent: "space-between",
          alignItems: "baseline",
        }}
      >
        <span
          style={{
            fontSize: 14,
            fontWeight: 500,
            letterSpacing: "-0.02em",
            color: COLORS.text,
          }}
        >
          Entity attention
        </span>
        <span style={{ fontSize: 11.5, color: COLORS.textMuted }}>
          Layer 4 · 27×27 map
        </span>
      </div>

      <div
        style={{
          flex: 1,
          display: "flex",
          flexDirection: stacked ? "column" : "row",
          gap: stacked ? 14 : 18,
          alignItems: stacked ? "stretch" : "flex-start",
          marginTop: 6,
          minHeight: 0,
        }}
      >
        {/* Shared-lane horizontal bar layout */}
        <div
          style={{
            flex: 1,
            display: "flex",
            flexDirection: "column",
            minWidth: 0,
          }}
        >
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "8px 94px 1fr 40px",
              columnGap: 8,
              alignItems: "baseline",
              paddingBottom: 6,
              borderBottom: `1px solid ${COLORS.border}`,
              fontSize: 10.5,
              fontWeight: 500,
              color: COLORS.textMuted,
            }}
          >
            <span />
            <span>Entity</span>
            <span>Share</span>
            <span style={{ textAlign: "right" }}>Weight</span>
          </div>

          <div
            style={{
              display: "flex",
              flexDirection: "column",
              marginTop: 2,
            }}
          >
            {topEntities.map((ent, idx) => {
              const sideColor = ent.side === "O" ? COLORS.red : COLORS.blue;
              const frac = Math.max(0.02, ent.raw / maxRaw);
              return (
                <div
                  key={`${ent.side}-${ent.label}-${idx}`}
                  style={{
                    display: "grid",
                    gridTemplateColumns: "8px 94px 1fr 40px",
                    columnGap: 8,
                    alignItems: "center",
                    height: stacked ? 28 : 38,
                    borderBottom:
                      idx < topEntities.length - 1
                        ? `1px solid ${COLORS.borderSubtle}`
                        : "none",
                  }}
                >
                  <span
                    style={{
                      width: 6,
                      height: 6,
                      background: sideColor,
                      display: "inline-block",
                    }}
                  />
                  <span
                    style={{
                      fontSize: 12,
                      fontWeight: ent.active ? 600 : 400,
                      color: ent.active ? COLORS.text : COLORS.textSecondary,
                      whiteSpace: "nowrap",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                    }}
                  >
                    {ent.label}
                  </span>
                  <div
                    style={{
                      height: 7,
                      background: COLORS.track,
                      width: "100%",
                    }}
                  >
                    <div
                      style={{
                        width: `${frac * 100}%`,
                        height: "100%",
                        background: ent.active ? COLORS.text : COLORS.barMid,
                      }}
                    />
                  </div>
                  <span
                    style={{
                      ...TABULAR,
                      fontSize: 11.5,
                      fontWeight: ent.active ? 500 : 400,
                      color: ent.active ? COLORS.text : COLORS.textSecondary,
                      textAlign: "right",
                    }}
                  >
                    {(ent.raw * 100).toFixed(1)}%
                  </span>
                </div>
              );
            })}
          </div>

          <div
            style={{
              display: "flex",
              gap: 14,
              marginTop: 10,
              fontSize: 11,
              color: COLORS.textMuted,
            }}
          >
            <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <span
                style={{
                  width: 6,
                  height: 6,
                  background: COLORS.blue,
                  display: "inline-block",
                }}
              />
              Player
            </span>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <span
                style={{
                  width: 6,
                  height: 6,
                  background: COLORS.red,
                  display: "inline-block",
                }}
              />
              Opponent
            </span>
          </div>
        </div>

        {/* Crisp square 27x27 self-attention matrix */}
        <div
          style={{
            display: "flex",
            flexDirection: "column",
            alignItems: stacked ? "center" : "flex-start",
            flexShrink: 0,
            paddingTop: stacked ? 0 : 12,
          }}
        >
          <svg
            width={matSize}
            height={matSize}
            style={{
              border: `1px solid ${COLORS.border}`,
              background: COLORS.surface,
              display: "block",
            }}
          >
            {step.spatial_attn_matrix.map((row, r) =>
              row.map((val, c) => {
                const alpha = Math.min(0.92, val * 4.4);
                if (alpha < 0.05) return null;
                const isActionRow = r === 14 + step.chosen_action_id;
                return (
                  <rect
                    key={`${r}-${c}`}
                    x={c * cell}
                    y={r * cell}
                    width={cell + 0.3}
                    height={cell + 0.3}
                    fill={
                      isActionRow
                        ? `rgba(0, 112, 243, ${Math.min(0.95, alpha * 1.25).toFixed(2)})`
                        : `rgba(23, 23, 23, ${alpha.toFixed(2)})`
                    }
                  />
                );
              })
            )}
          </svg>
          <div
            style={{
              display: "flex",
              gap: 12,
              marginTop: 8,
              fontSize: 11,
              color: COLORS.textMuted,
            }}
          >
            <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <span
                style={{
                  width: 6,
                  height: 6,
                  background: COLORS.blue,
                  display: "inline-block",
                }}
              />
              Action row
            </span>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <span
                style={{
                  width: 6,
                  height: 6,
                  background: COLORS.text,
                  display: "inline-block",
                }}
              />
              Entity weights
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};

/**
 * Combined Temporal RoPE Turn Memory (square bars) + 51-Bin Win Distribution.
 */
export const MemoryAndCriticPanel: React.FC<{
  step: TelemetryStep;
  nextStep: TelemetryStep;
  blend: number;
  totalSteps: number;
  maxTurn: number;
  gammas: number[];
  width: number;
  height: number;
}> = ({ step, nextStep, blend, totalSteps, maxTurn, gammas, width, height }) => {
  const halfH = Math.floor((height - 16) / 2);
  const memSvgH = Math.max(76, halfH - 26);
  const distSvgH = Math.max(76, halfH - 26);

  const memTopPad = 16;
  const memBotPad = 18;
  const memPlotH = memSvgH - memTopPad - memBotPad;
  const barSlotW = width / Math.max(1, totalSteps);
  const peak = step.temporal_attn_peak;
  const mean = step.temporal_attn_mean;
  const curCenterX = (step.step_index + 0.5) * barSlotW;
  const curAnchor: "start" | "middle" | "end" =
    curCenterX < 18 ? "start" : curCenterX > width - 18 ? "end" : "middle";
  const curLabelX =
    curAnchor === "start" ? 1 : curAnchor === "end" ? width - 1 : curCenterX;

  const binsLong = lerpArray(step.v_bins_long, nextStep.v_bins_long, blend);
  const binsShort = lerpArray(step.v_bins_short, nextStep.v_bins_short, blend);
  const maxBin = Math.max(0.08, ...binsLong, ...binsShort);
  const binW = width / Math.max(1, binsLong.length);
  const distTopPad = 16;
  const distBotPad = 18;
  const distPlotH = distSvgH - distTopPad - distBotPad;
  const distBaseY = distTopPad + distPlotH;

  const gammaShort = gammas[0] ?? 0.9;
  const gammaLong = gammas[gammas.length - 1] ?? 0.999;

  const toAreaPath = (bins: number[]) => {
    const pts = bins.map((v, i) => {
      const x = (i + 0.5) * binW;
      const y = distBaseY - (v / maxBin) * (distPlotH - 4);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    return `M 0,${distBaseY} L ${pts.join(" L ")} L ${width},${distBaseY} Z`;
  };

  const toLinePath = (bins: number[]) => {
    const pts = bins.map((v, i) => {
      const x = (i + 0.5) * binW;
      const y = distBaseY - (v / maxBin) * (distPlotH - 4);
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
            height: 22,
            display: "flex",
            justifyContent: "space-between",
            alignItems: "baseline",
            marginBottom: 4,
          }}
        >
          <span
            style={{
              fontSize: 14,
              fontWeight: 500,
              letterSpacing: "-0.02em",
              color: COLORS.text,
            }}
          >
            Battle memory
          </span>
          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 12,
              fontSize: 11,
              color: COLORS.textMuted,
            }}
          >
            <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
              <span
                style={{
                  width: 7,
                  height: 7,
                  background: COLORS.borderStrong,
                  display: "inline-block",
                }}
              />
              Peak
            </span>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
              <span
                style={{
                  width: 7,
                  height: 7,
                  background: COLORS.textSecondary,
                  display: "inline-block",
                }}
              />
              Mean
            </span>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
              <span
                style={{
                  width: 7,
                  height: 7,
                  background: COLORS.blue,
                  display: "inline-block",
                }}
              />
              Current
            </span>
          </div>
        </div>

        <svg width={width} height={memSvgH} style={{ display: "block" }}>
          {/* Subtle 50% gridline and 0% baseline */}
          <line
            x1={0}
            y1={memTopPad + memPlotH * 0.5}
            x2={width}
            y2={memTopPad + memPlotH * 0.5}
            stroke={COLORS.borderSubtle}
            strokeWidth={1}
          />
          {/* Dashed vertical marker centered on current turn bar, behind data marks */}
          <line
            x1={curCenterX}
            y1={memTopPad}
            x2={curCenterX}
            y2={memTopPad + memPlotH}
            stroke={COLORS.textMuted}
            strokeWidth={1}
            strokeDasharray="3 3"
          />
          <text
            x={curLabelX}
            y={11}
            fill={COLORS.text}
            fontSize={10.5}
            fontWeight={500}
            fontFamily={FONTS.mono}
            textAnchor={curAnchor}
          >
            T{step.showdown_turn}
          </text>

          {Array.from({ length: totalSteps }).map((_, idx) => {
            const isPast = idx <= step.step_index;
            const isCurrent = idx === step.step_index;
            const peakW = isPast ? peak[idx] || 0 : 0;
            const meanW = isPast ? mean[idx] || 0 : 0;
            const hPeak = isPast ? Math.max(3, peakW * memPlotH) : 2;
            const hMean = isPast ? Math.max(0, meanW * memPlotH) : 0;
            const x = idx * barSlotW + 1.5;
            const w = Math.max(3, barSlotW - 3);
            const baseY = memTopPad + memPlotH;
            return (
              <g key={idx}>
                <rect
                  x={x}
                  y={baseY - hPeak}
                  width={w}
                  height={hPeak}
                  fill={
                    !isPast
                      ? COLORS.border
                      : isCurrent
                      ? COLORS.blueSoft
                      : COLORS.borderStrong
                  }
                />
                {isPast && hMean > 1 && (
                  <rect
                    x={x}
                    y={baseY - hMean}
                    width={w}
                    height={hMean}
                    fill={isCurrent ? COLORS.blue : COLORS.textSecondary}
                  />
                )}
              </g>
            );
          })}

          <line
            x1={0}
            y1={memTopPad + memPlotH}
            x2={width}
            y2={memTopPad + memPlotH}
            stroke={COLORS.borderStrong}
            strokeWidth={1}
          />
          <text
            x={0}
            y={memSvgH - 3}
            fill={COLORS.textMuted}
            fontSize={10.5}
            fontFamily={FONTS.sans}
          >
            Turn 1
          </text>
          <text
            x={width}
            y={memSvgH - 3}
            fill={COLORS.textMuted}
            fontSize={10.5}
            fontFamily={FONTS.sans}
            textAnchor="end"
          >
            Turn {maxTurn}
          </text>
        </svg>
      </div>

      {/* Hairline separator */}
      <div style={{ borderTop: `1px solid ${COLORS.border}`, margin: "4px 0" }} />

      {/* Bottom: 51-Bin Win Distribution */}
      <div>
        <div
          style={{
            height: 22,
            display: "flex",
            justifyContent: "space-between",
            alignItems: "baseline",
            marginBottom: 4,
          }}
        >
          <span
            style={{
              fontSize: 14,
              fontWeight: 500,
              letterSpacing: "-0.02em",
              color: COLORS.text,
            }}
          >
            Value distribution
          </span>
          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 12,
              fontSize: 11,
              color: COLORS.textMuted,
            }}
          >
            <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <span
                style={{
                  width: 8,
                  height: 8,
                  background: COLORS.text,
                  display: "inline-block",
                }}
              />
              Long horizon (γ={gammaLong})
            </span>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <span
                style={{
                  width: 12,
                  height: 0,
                  borderTop: `1.5px dashed ${COLORS.amber}`,
                  display: "inline-block",
                }}
              />
              Short (γ={gammaShort})
            </span>
          </div>
        </div>

        <svg width={width} height={distSvgH} style={{ display: "block" }}>
          <rect
            x={0}
            y={distTopPad}
            width={width}
            height={distPlotH}
            fill={COLORS.surface}
          />
          <line
            x1={width / 2}
            y1={distTopPad}
            x2={width / 2}
            y2={distBaseY}
            stroke={COLORS.textMuted}
            strokeOpacity={0.45}
            strokeWidth={1}
            strokeDasharray="3 3"
          />
          <text
            x={width / 2}
            y={11}
            fill={COLORS.textMuted}
            fontSize={10.5}
            fontFamily={FONTS.sans}
            textAnchor="middle"
            style={TABULAR}
          >
            50%
          </text>

          <path d={toAreaPath(binsLong)} fill="rgba(23, 23, 23, 0.08)" />
          <path
            d={toLinePath(binsLong)}
            fill="none"
            stroke={COLORS.text}
            strokeWidth={1.75}
          />
          <path
            d={toLinePath(binsShort)}
            fill="none"
            stroke={COLORS.amber}
            strokeWidth={1.5}
            strokeDasharray="4 3"
          />

          <line
            x1={0}
            y1={distBaseY}
            x2={width}
            y2={distBaseY}
            stroke={COLORS.borderStrong}
            strokeWidth={1}
          />
          <text
            x={0}
            y={distSvgH - 3}
            fill={COLORS.textMuted}
            fontSize={10.5}
            fontFamily={FONTS.sans}
          >
            0% (Loss)
          </text>
          <text
            x={width}
            y={distSvgH - 3}
            fill={COLORS.textMuted}
            fontSize={10.5}
            fontFamily={FONTS.sans}
            textAnchor="end"
          >
            100% (Win)
          </text>
        </svg>
      </div>
    </div>
  );
};

/**
 * Right-top ruled section: Decision distribution (shared horizontal lanes) + Win Trajectory.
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

  const padX = 22;
  const sparkW = width - padX * 2;
  const sparkH = Math.max(76, height - 294);
  const labelLaneW = 34;
  const plotLeft = labelLaneW;
  const plotRight = sparkW - 6;
  const plotW = Math.max(60, plotRight - plotLeft);
  const plotTop = 8;
  const plotBot = sparkH - 16;
  const plotH = Math.max(30, plotBot - plotTop);

  const curve = telemetry.win_prob_curve;
  const xScale = (i: number) =>
    plotLeft + (i / Math.max(1, curve.length - 1)) * plotW;
  const yScale = (v: number) => plotBot - Math.max(0, Math.min(1, v)) * plotH;

  const linePts: string[] = [];
  for (let i = 0; i <= step.step_index && i < curve.length; i++) {
    linePts.push(`${xScale(i).toFixed(1)},${yScale(curve[i].v).toFixed(1)}`);
  }
  const curIdx = step.step_index + blend * (nextStep.step_index - step.step_index);
  const curX = xScale(curIdx);
  const curY = yScale(winProb);
  linePts.push(`${curX.toFixed(1)},${curY.toFixed(1)}`);

  const areaPath =
    linePts.length >= 2
      ? `M ${plotLeft.toFixed(1)},${plotBot.toFixed(1)} L ${linePts.join(" L ")} L ${curX.toFixed(1)},${plotBot.toFixed(1)} Z`
      : "";

  const midY = yScale(0.5);

  return (
    <div
      style={{
        width,
        height,
        padding: `16px ${padX}px 14px ${padX}px`,
        background: COLORS.bg,
        boxSizing: "border-box",
        display: "flex",
        flexDirection: "column",
        justifyContent: "space-between",
      }}
    >
      {/* Top row: Turn decision left, Win estimate right */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "flex-start",
          gap: 12,
        }}
      >
        <div style={{ minWidth: 0 }}>
          <div
            style={{
              fontSize: 12.5,
              color: COLORS.textMuted,
              fontWeight: 400,
            }}
          >
            Turn {step.showdown_turn} · {step.player_active} vs{" "}
            {step.opponent_active}
            {step.forced_switch ? " · Forced switch" : ""}
          </div>
          <div
            style={{
              fontSize: 25,
              fontWeight: 500,
              letterSpacing: "-0.04em",
              lineHeight: 1.15,
              color: COLORS.text,
              marginTop: 4,
              whiteSpace: "nowrap",
              overflow: "hidden",
              textOverflow: "ellipsis",
            }}
          >
            {step.chosen_label}
          </div>
        </div>

        <div style={{ textAlign: "right", flexShrink: 0 }}>
          <div
            style={{
              ...TABULAR,
              fontSize: 38,
              fontWeight: 500,
              letterSpacing: "-0.03em",
              lineHeight: 1,
              color: COLORS.text,
              fontFamily: FONTS.sans,
            }}
          >
            {(winProb * 100).toFixed(0)}%
          </div>
          <div
            style={{
              ...TABULAR,
              fontSize: 11.5,
              color: COLORS.textMuted,
              marginTop: 5,
            }}
          >
            Win estimate · {step.latency_ms.toFixed(0)} ms
          </div>
        </div>
      </div>

      {/* Top 4 legal action bars — strict shared horizontal lanes */}
      <div style={{ display: "flex", flexDirection: "column" }}>
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "162px 46px 1fr 54px 52px",
            columnGap: 10,
            alignItems: "center",
            paddingBottom: 6,
            borderBottom: `1px solid ${COLORS.border}`,
            fontSize: 11,
            fontWeight: 500,
            color: COLORS.textMuted,
          }}
        >
          <span>Action</span>
          <span>Type</span>
          <span>Policy probability</span>
          <span style={{ textAlign: "right" }}>Q win</span>
          <span style={{ textAlign: "right" }}>Prob.</span>
        </div>

        {step.policy_cards.slice(0, 4).map((card, idx) => {
          const isTeraChosen = card.chosen && card.family === "tera";
          const barFill = card.chosen
            ? isTeraChosen
              ? COLORS.blue
              : COLORS.text
            : COLORS.barInactive;
          return (
            <div
              key={card.action_id}
              style={{
                display: "grid",
                gridTemplateColumns: "162px 46px 1fr 54px 52px",
                columnGap: 10,
                alignItems: "center",
                height: 32,
                borderBottom:
                  idx < 3 ? `1px solid ${COLORS.borderSubtle}` : "none",
              }}
            >
              <span
                style={{
                  fontSize: 13,
                  fontWeight: card.chosen ? 500 : 400,
                  color: card.chosen ? COLORS.text : COLORS.textSecondary,
                  whiteSpace: "nowrap",
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                }}
              >
                {card.label}
              </span>
              <span
                style={{
                  fontSize: 11.5,
                  fontWeight: card.family === "move" ? 400 : 500,
                  color: familyTextColor(card.family),
                }}
              >
                {familyLabel(card.family)}
              </span>
              <div
                style={{
                  height: 8,
                  width: "100%",
                  background: COLORS.track,
                }}
              >
                <div
                  style={{
                    width: `${Math.max(1.5, card.prob * 100)}%`,
                    height: "100%",
                    background: barFill,
                  }}
                />
              </div>
              <span
                style={{
                  ...TABULAR,
                  fontSize: 12,
                  color: COLORS.textMuted,
                  textAlign: "right",
                }}
              >
                {(card.q_win_prob * 100).toFixed(0)}%
              </span>
              <span
                style={{
                  ...TABULAR,
                  fontSize: 12.5,
                  fontWeight: card.chosen ? 500 : 400,
                  color: card.chosen ? COLORS.text : COLORS.textSecondary,
                  textAlign: "right",
                }}
              >
                {(card.prob * 100).toFixed(1)}%
              </span>
            </div>
          );
        })}
      </div>

      {/* Win-probability trajectory over match */}
      <div>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "baseline",
            marginBottom: 4,
          }}
        >
          <span
            style={{
              fontSize: 12,
              fontWeight: 500,
              color: COLORS.textSecondary,
            }}
          >
            Win probability over match
          </span>
          <span style={{ fontSize: 11, color: COLORS.textMuted }}>
            50% dashed reference
          </span>
        </div>

        <svg width={sparkW} height={sparkH} style={{ display: "block" }}>
          <rect
            x={plotLeft}
            y={plotTop}
            width={plotW}
            height={plotH}
            fill={COLORS.surface}
          />
          {/* 100%, 50%, 0% reference rules */}
          <line
            x1={plotLeft}
            y1={plotTop}
            x2={plotRight}
            y2={plotTop}
            stroke={COLORS.border}
            strokeWidth={1}
          />
          <line
            x1={plotLeft}
            y1={midY}
            x2={plotRight}
            y2={midY}
            stroke={COLORS.borderStrong}
            strokeWidth={1}
            strokeDasharray="3 3"
          />
          <line
            x1={plotLeft}
            y1={plotBot}
            x2={plotRight}
            y2={plotBot}
            stroke={COLORS.borderStrong}
            strokeWidth={1}
          />

          {/* Y-axis labels in dedicated clear lane */}
          <text
            x={plotLeft - 6}
            y={plotTop + 4}
            fill={COLORS.textMuted}
            fontSize={10}
            fontFamily={FONTS.sans}
            textAnchor="end"
            style={TABULAR}
          >
            100%
          </text>
          <text
            x={plotLeft - 6}
            y={midY + 3.5}
            fill={COLORS.textMuted}
            fontSize={10}
            fontFamily={FONTS.sans}
            textAnchor="end"
            style={TABULAR}
          >
            50%
          </text>
          <text
            x={plotLeft - 6}
            y={plotBot + 3}
            fill={COLORS.textMuted}
            fontSize={10}
            fontFamily={FONTS.sans}
            textAnchor="end"
            style={TABULAR}
          >
            0%
          </text>

          {/* Dashed vertical cursor behind current point */}
          <line
            x1={curX}
            y1={plotTop}
            x2={curX}
            y2={plotBot}
            stroke={COLORS.borderStrong}
            strokeWidth={1}
            strokeDasharray="2 3"
          />

          {areaPath && <path d={areaPath} fill="rgba(23, 23, 23, 0.05)" />}
          <polyline
            points={linePts.join(" ")}
            fill="none"
            stroke={COLORS.text}
            strokeWidth={1.8}
            strokeLinejoin="miter"
          />
          {/* Point mark may be a circle */}
          <circle
            cx={curX}
            cy={curY}
            r={4}
            fill={COLORS.blue}
            stroke={COLORS.bg}
            strokeWidth={1.5}
          />

          {/* X-axis endpoints */}
          <text
            x={plotLeft}
            y={sparkH - 2}
            fill={COLORS.textMuted}
            fontSize={10}
            fontFamily={FONTS.mono}
          >
            T1
          </text>
          <text
            x={plotRight}
            y={sparkH - 2}
            fill={COLORS.textMuted}
            fontSize={10}
            fontFamily={FONTS.mono}
            textAnchor="end"
          >
            T{telemetry.max_turn}
          </text>
        </svg>
      </div>
    </div>
  );
};

/**
 * Right-bottom ruled two-column table: Your team HP + Opponent set reads (zero pill capsules).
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
        background: COLORS.bg,
        boxSizing: "border-box",
        display: "flex",
        flexDirection: "column",
      }}
    >
      {/* Aligned 2-column roster & belief tables */}
      <div
        style={{
          flex: 1,
          minHeight: 0,
          display: "grid",
          gridTemplateColumns: "294px 1fr",
        }}
      >
        {/* Left: Your team */}
        <div
          style={{
            padding: "13px 18px 8px 22px",
            borderRight: `1px solid ${COLORS.border}`,
            display: "flex",
            flexDirection: "column",
          }}
        >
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
                fontSize: 13.5,
                fontWeight: 500,
                letterSpacing: "-0.02em",
                color: COLORS.text,
              }}
            >
              Your team
            </span>
            <span
              style={{
                ...TABULAR,
                fontSize: 12,
                color: COLORS.textMuted,
              }}
            >
              {playerAlive}/6 alive
            </span>
          </div>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "108px 1fr 34px",
              columnGap: 10,
              alignItems: "baseline",
              paddingBottom: 5,
              borderBottom: `1px solid ${COLORS.border}`,
              fontSize: 10.5,
              fontWeight: 500,
              color: COLORS.textMuted,
            }}
          >
            <span>Pokémon</span>
            <span>HP</span>
            <span style={{ textAlign: "right" }}>Rem.</span>
          </div>

          <div style={{ display: "flex", flexDirection: "column", flex: 1 }}>
            {playerRoster.map((mon, idx) => (
              <div
                key={mon.slot}
                style={{
                  display: "grid",
                  gridTemplateColumns: "108px 1fr 34px",
                  columnGap: 10,
                  alignItems: "center",
                  flex: 1,
                  opacity: mon.fainted ? 0.42 : 1,
                  borderBottom:
                    idx < playerRoster.length - 1
                      ? `1px solid ${COLORS.borderSubtle}`
                      : "none",
                }}
              >
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: 6,
                    minWidth: 0,
                  }}
                >
                  <span
                    style={{
                      width: 5,
                      height: 5,
                      background: mon.active ? COLORS.blue : "transparent",
                      flexShrink: 0,
                    }}
                  />
                  <span
                    style={{
                      fontSize: 12,
                      fontWeight: mon.active ? 600 : 400,
                      color: mon.active ? COLORS.text : COLORS.textSecondary,
                      textDecoration: mon.fainted ? "line-through" : "none",
                      whiteSpace: "nowrap",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                    }}
                  >
                    {mon.species}
                    {mon.terastallized ? ` · ${mon.tera_type}` : ""}
                  </span>
                </div>

                <div
                  style={{
                    height: 6,
                    background: COLORS.track,
                    width: "100%",
                  }}
                >
                  <div
                    style={{
                      width: `${Math.max(0, Math.min(100, mon.hp * 100))}%`,
                      height: "100%",
                      background: hpColor(mon.hp),
                    }}
                  />
                </div>

                <span
                  style={{
                    ...TABULAR,
                    fontSize: 11.5,
                    fontWeight: mon.fainted ? 500 : 400,
                    color: mon.fainted ? COLORS.redText : COLORS.textSecondary,
                    textAlign: "right",
                  }}
                >
                  {mon.fainted ? "KO" : `${Math.round(mon.hp * 100)}%`}
                </span>
              </div>
            ))}
          </div>
        </div>

        {/* Right: Opponent set reads */}
        <div
          style={{
            padding: "13px 22px 8px 18px",
            display: "flex",
            flexDirection: "column",
          }}
        >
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
                fontSize: 13.5,
                fontWeight: 500,
                letterSpacing: "-0.02em",
                color: COLORS.text,
              }}
            >
              Opponent set reads
            </span>
            <span style={{ ...TABULAR, fontSize: 12, color: COLORS.textMuted }}>
              {opponentAlive}/6 alive
            </span>
          </div>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "112px 78px 1fr",
              columnGap: 10,
              alignItems: "baseline",
              paddingBottom: 5,
              borderBottom: `1px solid ${COLORS.border}`,
              fontSize: 10.5,
              fontWeight: 500,
              color: COLORS.textMuted,
            }}
          >
            <span>Pokémon</span>
            <span>Tera</span>
            <span>Item</span>
          </div>

          <div style={{ display: "flex", flexDirection: "column", flex: 1 }}>
            {opponentBeliefs.map((b, idx) => (
              <div
                key={b.slot}
                style={{
                  display: "grid",
                  gridTemplateColumns: "112px 78px 1fr",
                  columnGap: 10,
                  alignItems: "center",
                  flex: 1,
                  opacity: b.fainted ? 0.42 : 1,
                  borderBottom:
                    idx < opponentBeliefs.length - 1
                      ? `1px solid ${COLORS.borderSubtle}`
                      : "none",
                }}
              >
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: 6,
                    minWidth: 0,
                  }}
                >
                  <span
                    style={{
                      width: 5,
                      height: 5,
                      background: b.active ? COLORS.red : "transparent",
                      flexShrink: 0,
                    }}
                  />
                  <span
                    style={{
                      fontSize: 12,
                      fontWeight: b.active ? 600 : 400,
                      color: b.active ? COLORS.text : COLORS.textSecondary,
                      textDecoration: b.fainted ? "line-through" : "none",
                      whiteSpace: "nowrap",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                    }}
                  >
                    {b.species}
                  </span>
                </div>

                <span
                  style={{
                    fontSize: 12,
                    fontWeight: b.tera.confirmed ? 500 : 400,
                    color: b.tera.confirmed ? COLORS.green : COLORS.textSecondary,
                    whiteSpace: "nowrap",
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                  }}
                >
                  {b.tera.predicted}
                  {b.tera.confirmed ? " ✓" : ""}
                </span>

                <span
                  style={{
                    fontSize: 12,
                    fontWeight: b.item.confirmed ? 500 : 400,
                    color: b.item.confirmed ? COLORS.green : COLORS.textSecondary,
                    whiteSpace: "nowrap",
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                  }}
                >
                  {b.item.predicted}
                  {b.item.confirmed ? " ✓" : ""}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Shared full-width quiet legend strip so all 6 left/right rows align pixel-for-pixel */}
      <div
        style={{
          height: 28,
          boxSizing: "border-box",
          borderTop: `1px solid ${COLORS.border}`,
          padding: "0 22px",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          fontSize: 10.5,
          color: COLORS.textMuted,
        }}
      >
        <div style={{ display: "flex", gap: 12, alignItems: "center" }}>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <span
              style={{
                width: 5,
                height: 5,
                background: COLORS.blue,
                display: "inline-block",
              }}
            />
            Active player
          </span>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <span
              style={{
                width: 5,
                height: 5,
                background: COLORS.red,
                display: "inline-block",
              }}
            />
            Active opponent
          </span>
        </div>
        <span>
          <span style={{ color: COLORS.green, fontWeight: 500 }}>✓</span>{" "}
          Confirmed in battle · Unmarked values are neural belief estimates
        </span>
      </div>
    </div>
  );
};
