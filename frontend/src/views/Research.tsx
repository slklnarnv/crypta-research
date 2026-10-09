import { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ErrorBar,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, errMsg } from "../api/client";
import type { Experiment, ResultsResponse } from "../api/types";
import { Empty, Labeled, Panel, Stat } from "../components/ui";
import { fmtCompact, fmtInt, fmtNum } from "../lib/format";
import { AXIS, CHART_COLORS, ChartTip, GRID, ScatterTip, TICK } from "../lib/charts";

const PCT = (v: number) => `${Math.round(v * 100)}%`;

export default function Research() {
  const [data, setData] = useState<ResultsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [expName, setExpName] = useState("");

  function reload() {
    setLoading(true);
    setError(null);
    api
      .results()
      .then((r) => {
        setData(r);
        const names = Object.keys(r.experiments ?? {});
        setExpName((cur) => (names.includes(cur) ? cur : names[0] ?? ""));
      })
      .catch((e) => setError(errMsg(e)))
      .finally(() => setLoading(false));
  }

  useEffect(reload, []);

  const expNames = Object.keys(data?.experiments ?? {});
  const exp: Experiment | undefined = expName ? data?.experiments?.[expName] : undefined;

  // grouped bars: success by length, one series per policy, Wilson CI whiskers
  const bars = useMemo(() => {
    if (!exp?.cells?.length) return null;
    const lengths = [...new Set(exp.cells.map((c) => c.length))].sort((a, b) => a - b);
    const policies = [...new Set(exp.cells.map((c) => c.policy))];
    const rows = lengths.map((L) => {
      const row: Record<string, number | [number, number]> = { length: L };
      for (const p of policies) {
        const cs = exp.cells.filter((c) => c.policy === p && c.length === L);
        if (cs.length === 0) continue;
        const n = cs.reduce((s, c) => s + c.n, 0);
        const succ = cs.reduce((s, c) => s + c.success * c.n, 0) / n;
        row[p] = succ;
        row[`${p}::ci`] = [
          Math.max(0, succ - Math.min(...cs.map((c) => c.ci_low))),
          Math.max(...cs.map((c) => c.ci_high)) - succ,
        ];
      }
      return row;
    });
    return { rows, policies };
  }, [exp]);

  // ECDF lines for the selected experiment
  const ecdf = useMemo(() => {
    const raw = exp?.ecdf;
    if (!raw) return null;
    const policies = Object.keys(raw);
    if (policies.length === 0) return null;
    const budgets = new Set<number>();
    for (const p of policies) for (const point of raw[p]) budgets.add(point[0]);
    const maps = new Map<string, Map<number, number>>();
    for (const p of policies) maps.set(p, new Map(raw[p].map((pt) => [pt[0], pt[1]])));
    const rows: Array<Record<string, number | null>> = [...budgets].sort((a, b) => a - b).map((b) => {
      const row: Record<string, number | null> = { budget: b };
      for (const p of policies) row[p] = maps.get(p)?.get(b) ?? null;
      return row;
    });
    return { rows, policies };
  }, [exp]);

  // screening scatter: raw_rank vs probe_rank, log-log with y = x
  const screening = useMemo(() => {
    const rows = (data?.screening ?? [])
      .filter((s) => s.raw_rank > 0 && s.probe_rank > 0)
      .map((s) => ({ x: s.raw_rank, y: s.probe_rank, length: s.length, plugs: s.plugs, seed: s.seed }));
    if (rows.length === 0) return null;
    const all = rows.flatMap((d) => [d.x, d.y]);
    return { rows, lo: Math.min(...all), hi: Math.max(...all) };
  }, [data]);

  // scorer calibration + stats
  const scorer = useMemo(() => {
    const s = data?.scorer;
    if (!s) return null;
    const samples = s.samples ?? [];
    return {
      stats: s,
      cnn: samples.map((t) => ({ x: t[0], y: t[1] })),
      eng: samples.map((t) => ({ x: t[2], y: t[1] })),
      hasSamples: samples.length > 0,
    };
  }, [data]);

  // controller training curve
  const controller = useMemo(() => {
    const hist = data?.controller?.history ?? [];
    if (hist.length === 0) return null;
    return hist.map((h) => ({ iteration: h.iteration, solved: h.solved, episodes: h.episodes, loss: h.loss }));
  }, [data]);

  return (
    <div className="space-y-3">
      <div className="flex items-center gap-3 flex-wrap">
        <Labeled label="experiment">
          <select
            className="select"
            value={expName}
            onChange={(e) => setExpName(e.target.value)}
            disabled={expNames.length === 0}
          >
            {expNames.length === 0 ? (
              <option value="">—</option>
            ) : (
              expNames.map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))
            )}
          </select>
        </Labeled>
        {exp && (
          <span className="text-[10px] text-dust font-mono">
            budget {fmtInt(exp.budget)} · {exp.cells.length} cells
          </span>
        )}
        <button className="btn ml-auto" onClick={reload} disabled={loading}>
          {loading ? "loading…" : "refresh"}
        </button>
      </div>

      {error && !data && (
        <Panel title="results">
          <Empty>{error}</Empty>
        </Panel>
      )}

      <Panel title={`success by length${expName ? ` · ${expName}` : ""}`}>
        {bars ? (
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={bars.rows} margin={{ top: 6, right: 12, bottom: 0, left: 0 }}>
              <CartesianGrid stroke={GRID} strokeDasharray="2 4" vertical={false} />
              <XAxis dataKey="length" tick={TICK} stroke={AXIS} />
              <YAxis domain={[0, 1]} tick={TICK} stroke={AXIS} width={38} tickFormatter={PCT} />
              <Tooltip content={<ChartTip />} cursor={{ fill: "rgba(61,255,156,0.05)" }} />
              <Legend wrapperStyle={{ fontSize: 10, fontFamily: "monospace" }} />
              {bars.policies.map((p, i) => (
                <Bar key={p} dataKey={p} fill={CHART_COLORS[i % CHART_COLORS.length]} fillOpacity={0.85} maxBarSize={26}>
                  <ErrorBar
                    dataKey={`${p}::ci`}
                    direction="y"
                    width={4}
                    strokeWidth={1}
                    stroke="rgba(207,231,221,0.55)"
                  />
                </Bar>
              ))}
            </BarChart>
          </ResponsiveContainer>
        ) : (
          <Empty hint="run crypta bench tier2">
            no benchmark cells {expName ? `for experiment "${expName}"` : "available"}
          </Empty>
        )}
      </Panel>

      <div className="grid gap-3 xl:grid-cols-2 items-start">
        <Panel title={`ecdf · ${expName || "—"}`}>
          {ecdf ? (
            <ResponsiveContainer width="100%" height={260}>
              <LineChart data={ecdf.rows} margin={{ top: 6, right: 12, bottom: 0, left: 0 }}>
                <CartesianGrid stroke={GRID} strokeDasharray="2 4" />
                <XAxis
                  dataKey="budget"
                  type="number"
                  domain={["auto", "auto"]}
                  tick={TICK}
                  stroke={AXIS}
                  tickFormatter={fmtCompact}
                />
                <YAxis domain={[0, 1]} tick={TICK} stroke={AXIS} width={38} tickFormatter={PCT} />
                <Tooltip content={<ChartTip />} />
                <Legend wrapperStyle={{ fontSize: 10, fontFamily: "monospace" }} />
                {ecdf.policies.map((p, i) => (
                  <Line
                    key={p}
                    type="monotone"
                    dataKey={p}
                    stroke={CHART_COLORS[i % CHART_COLORS.length]}
                    strokeWidth={1.5}
                    dot={false}
                    connectNulls
                    isAnimationActive={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <Empty hint={`run crypta bench ${expName || "tier2"}`}>no ecdf data for this experiment</Empty>
          )}
        </Panel>

        <Panel title="screening · raw rank vs probe rank">
          {screening ? (
            <ResponsiveContainer width="100%" height={260}>
              <ScatterChart margin={{ top: 6, right: 12, bottom: 0, left: 0 }}>
                <CartesianGrid stroke={GRID} strokeDasharray="2 4" />
                <XAxis
                  type="number"
                  dataKey="x"
                  name="raw_rank"
                  scale="log"
                  domain={[screening.lo * 0.7, screening.hi * 1.4]}
                  tick={TICK}
                  stroke={AXIS}
                  tickFormatter={fmtInt}
                />
                <YAxis
                  type="number"
                  dataKey="y"
                  name="probe_rank"
                  scale="log"
                  domain={[screening.lo * 0.7, screening.hi * 1.4]}
                  tick={TICK}
                  stroke={AXIS}
                  width={46}
                  tickFormatter={fmtInt}
                />
                <Tooltip content={<ScatterTip />} />
                <ReferenceLine
                  segment={[
                    { x: screening.lo, y: screening.lo },
                    { x: screening.hi, y: screening.hi },
                  ]}
                  stroke="#5f7d76"
                  strokeDasharray="4 4"
                />
                <Scatter data={screening.rows} fill="#38dcf0" fillOpacity={0.7} isAnimationActive={false} />
              </ScatterChart>
            </ResponsiveContainer>
          ) : (
            <Empty hint="run crypta bench screening">no screening rows</Empty>
          )}
          <div className="text-[10px] text-dust mt-1 font-mono">log–log; dashed line is y = x</div>
        </Panel>

        <Panel title="scorer calibration">
          {scorer ? (
            <div className="space-y-3">
              <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
                <Stat label="mae" value={fmtNum(scorer.stats.mae, 3)} />
                <Stat label="mae eng·affine" value={fmtNum(scorer.stats.mae_englishness_affine, 3)} />
                <Stat label="ρ cnn" value={fmtNum(scorer.stats.spearman_cnn, 3)} tone="ok" />
                <Stat label="ρ englishness" value={fmtNum(scorer.stats.spearman_englishness, 3)} tone="info" />
              </div>
              {scorer.hasSamples ? (
                <ResponsiveContainer width="100%" height={220}>
                  <ScatterChart margin={{ top: 6, right: 12, bottom: 0, left: 0 }}>
                    <CartesianGrid stroke={GRID} strokeDasharray="2 4" />
                    <XAxis type="number" dataKey="x" domain={[0, 1]} tick={TICK} stroke={AXIS} />
                    <YAxis type="number" dataKey="y" domain={[0, 1]} tick={TICK} stroke={AXIS} width={38} />
                    <Tooltip content={<ScatterTip />} />
                    <Legend wrapperStyle={{ fontSize: 10, fontFamily: "monospace" }} />
                    <Scatter
                      name="cnn pred vs true acc"
                      data={scorer.cnn}
                      fill="#3dff9c"
                      fillOpacity={0.7}
                      isAnimationActive={false}
                    />
                    <Scatter
                      name="englishness vs true acc"
                      data={scorer.eng}
                      fill="#38dcf0"
                      fillOpacity={0.45}
                      isAnimationActive={false}
                    />
                  </ScatterChart>
                </ResponsiveContainer>
              ) : (
                <Empty>scorer evaluated but no calibration samples recorded</Empty>
              )}
            </div>
          ) : (
            <Empty>scorer evaluation results missing — run the scorer evaluation to write results/scorer_eval.json</Empty>
          )}
        </Panel>

        <Panel title="controller training · solved per iteration">
          {controller ? (
            <ResponsiveContainer width="100%" height={220}>
              <LineChart data={controller} margin={{ top: 6, right: 12, bottom: 0, left: 0 }}>
                <CartesianGrid stroke={GRID} strokeDasharray="2 4" />
                <XAxis dataKey="iteration" type="number" domain={["auto", "auto"]} tick={TICK} stroke={AXIS} />
                <YAxis tick={TICK} stroke={AXIS} width={38} />
                <Tooltip content={<ChartTip />} />
                <Line
                  type="monotone"
                  dataKey="solved"
                  stroke="#3dff9c"
                  strokeWidth={1.5}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <Empty>no controller training history — run controller training first</Empty>
          )}
        </Panel>
      </div>
    </div>
  );
}
