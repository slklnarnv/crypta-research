import type { ReactNode } from "react";
import { fmtInt, fmtNum } from "./format";

/** Distinguishable series colors on the dark console palette. */
export const CHART_COLORS = [
  "#3dff9c",
  "#38dcf0",
  "#ffb454",
  "#ff7ac8",
  "#9d8cff",
  "#ffe066",
  "#5eead4",
  "#f87171",
  "#a3e635",
  "#60a5fa",
];

export const TICK = { fill: "#5f7d76", fontSize: 10, fontFamily: "monospace" };
export const GRID = "#122019";
export const AXIS = "#1e3630";

type TipEntry = { name?: ReactNode; value?: number | string | null; color?: string; stroke?: string };

/** Shared tooltip for line/bar charts. */
export function ChartTip({
  active,
  payload,
  label,
}: {
  active?: boolean;
  payload?: TipEntry[];
  label?: unknown;
}) {
  if (!active || !payload || payload.length === 0) return null;
  return (
    <div className="card px-2.5 py-1.5 text-[11px] font-mono">
      {label != null && label !== "" && (
        <div className="text-dust mb-1">{typeof label === "number" ? `evals ${fmtInt(label)}` : String(label)}</div>
      )}
      {payload.map((p, i) => (
        <div key={i} className="flex items-center gap-3 whitespace-nowrap">
          <span className="inline-block w-2 h-2 rounded-sm" style={{ background: p.color ?? p.stroke }} />
          <span>{p.name}</span>
          <span className="ml-auto tabular-nums text-ink">
            {typeof p.value === "number"
              ? Number.isInteger(p.value)
                ? fmtInt(p.value)
                : fmtNum(p.value, 3)
              : (p.value ?? "—")}
          </span>
        </div>
      ))}
    </div>
  );
}

/** Tooltip for scatter charts: shows every field of the hovered datum. */
export function ScatterTip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: Array<{ payload?: Record<string, unknown> }>;
}) {
  const d = active ? payload?.[0]?.payload : undefined;
  if (!d) return null;
  return (
    <div className="card px-2.5 py-1.5 text-[11px] font-mono whitespace-nowrap">
      {Object.entries(d).map(([k, v]) => (
        <div key={k} className="flex gap-3">
          <span className="text-dust">{k}</span>
          <span className="ml-auto tabular-nums text-ink">
            {typeof v === "number" ? fmtNum(v, 3) : String(v)}
          </span>
        </div>
      ))}
    </div>
  );
}
