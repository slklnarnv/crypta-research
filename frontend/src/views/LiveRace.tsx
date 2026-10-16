import { useEffect, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, errMsg } from "../api/client";
import type {
  Answer,
  Challenge,
  NullableKey,
  Policy,
  RaceRequest,
  RaceRun,
  RaceState,
} from "../api/types";
import { Empty, KeyView, Labeled, Panel, Stat } from "../components/ui";
import { fmtCompact, fmtInt, fmtNum } from "../lib/format";
import { AXIS, CHART_COLORS, ChartTip, GRID, TICK } from "../lib/charts";

type Mode = "challenge" | "custom";

const POLICY_GROUPS: Array<{ group: string; items: Policy[] }> = [
  { group: "baselines", items: ["random", "brute", "sa_full", "ga_full"] },
  { group: "fixed schedules", items: ["hc", "sa", "ga", "hybrid"] },
  { group: "controllers", items: ["rules", "learned"] },
  // v2: one FIELD round covers the entire rotor-position field (~169M trials
  // at tier 2), so expect minutes-to-first-step in tier-2 races.
  { group: "v2 solver", items: ["field"] },
];

const ACTION_ORDER = ["SCREEN", "PROBE", "HC", "SA", "GA", "RING", "POLISH", "FIELD"];

const RUN_TONE: Record<string, string> = {
  solved: "border-phosphor/40 bg-phosphor/10 text-phosphor",
  running: "border-glow/40 bg-glow/10 text-glow",
  queued: "border-line bg-white/5 text-dust",
  exhausted: "border-warn/40 bg-warn/10 text-warn",
  cancelled: "border-line bg-white/5 text-dust",
  error: "border-alert/40 bg-alert/10 text-alert",
};

const EMPTY_KNOWN: NullableKey = {
  reflector: null,
  rotors: null,
  rings: null,
  positions: null,
  plugboard: null,
};

export default function LiveRace() {
  const [mode, setMode] = useState<Mode>("challenge");

  // challenge generator
  const [tier, setTier] = useState<1 | 2 | 3>(2);
  const [length, setLength] = useState(250);
  const [plugs, setPlugs] = useState(10);
  const [seed, setSeed] = useState("");
  const [challenge, setChallenge] = useState<Challenge | null>(null);

  // free ciphertext
  const [cipher, setCipher] = useState("");
  const [known, setKnown] = useState<NullableKey>(EMPTY_KNOWN);

  // solvers
  const [selected, setSelected] = useState<Set<Policy>>(new Set(["rules", "learned", "hc", "sa"]));
  const [budget, setBudget] = useState("8000000");

  const [race, setRace] = useState<RaceState | null>(null);
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [busy, setBusy] = useState<"" | "challenge" | "race" | "cancel">("");
  const [error, setError] = useState<string | null>(null);

  // poll every 500 ms while the race is running
  useEffect(() => {
    if (!race || race.status !== "running") return;
    const id = race.race_id;
    const timer = window.setInterval(() => {
      api
        .raceState(id)
        .then(setRace)
        .catch(() => {
          // transient poll failure: keep polling until a terminal state arrives
        });
    }, 500);
    return () => window.clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [race?.race_id, race?.status]);

  function togglePolicy(p: Policy) {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(p)) next.delete(p);
      else next.add(p);
      return next;
    });
  }

  function setKnownField(field: keyof NullableKey, value: string) {
    setKnown((prev) => ({ ...prev, [field]: value.trim() === "" ? null : value }));
  }

  async function makeChallenge() {
    const seedNum = seed.trim() === "" ? null : Number(seed);
    if (seedNum !== null && !Number.isInteger(seedNum)) {
      setError("seed must be an integer (or blank for random)");
      return;
    }
    setBusy("challenge");
    setError(null);
    setAnswer(null);
    try {
      const ch = await api.challenge({ tier, length, plugs, seed: seedNum, split: "test" });
      setChallenge(ch);
      setRace(null);
    } catch (e) {
      setError(errMsg(e));
    } finally {
      setBusy("");
    }
  }

  async function startRace() {
    const budgetNum = Number(budget);
    if (!Number.isFinite(budgetNum) || budgetNum < 1) {
      setError("budget must be a positive number");
      return;
    }
    if (selected.size === 0) {
      setError("select at least one solver policy");
      return;
    }
    if (mode === "challenge" && !challenge) {
      setError("generate a challenge first, or switch to ciphertext mode");
      return;
    }
    setBusy("race");
    setError(null);
    setAnswer(null);
    try {
      const body: RaceRequest =
        mode === "challenge" && challenge
          ? { challenge_id: challenge.id, policies: [...selected], budget: budgetNum }
          : {
              ciphertext: cipher.toUpperCase().replace(/[^A-Z]/g, ""),
              known,
              policies: [...selected],
              budget: budgetNum,
            };
      const { race_id } = await api.race(body);
      setRace(await api.raceState(race_id));
    } catch (e) {
      setError(errMsg(e));
    } finally {
      setBusy("");
    }
  }

  async function cancelRace() {
    if (!race) return;
    setBusy("cancel");
    setError(null);
    try {
      await api.cancelRace(race.race_id);
      setRace(await api.raceState(race.race_id));
    } catch (e) {
      setError(errMsg(e));
    } finally {
      setBusy("");
    }
  }

  async function reveal() {
    if (!race?.challenge_id) return;
    setError(null);
    try {
      setAnswer(await api.answer(race.challenge_id));
    } catch (e) {
      setError(errMsg(e));
    }
  }

  const running = race?.status === "running";
  const budgetNum = Number(budget);
  const ready =
    selected.size > 0 &&
    Number.isFinite(budgetNum) &&
    budgetNum >= 1 &&
    (mode === "challenge" ? challenge !== null : cipher.trim().length > 0);

  return (
    <div className="flex flex-col xl:flex-row gap-3 items-start">
      <div className="xl:w-[330px] shrink-0 w-full space-y-3">
        <Panel title="problem">
          <div className="flex gap-1 mb-3">
            <button
              className={mode === "challenge" ? "btn btn-primary flex-1" : "btn flex-1"}
              onClick={() => setMode("challenge")}
            >
              challenge
            </button>
            <button
              className={mode === "custom" ? "btn btn-primary flex-1" : "btn flex-1"}
              onClick={() => setMode("custom")}
            >
              ciphertext
            </button>
          </div>

          {mode === "challenge" ? (
            <div className="space-y-2.5">
              <div className="grid grid-cols-3 gap-2">
                <Labeled label="tier">
                  <select
                    className="select w-full"
                    value={tier}
                    onChange={(e) => setTier(Number(e.target.value) as 1 | 2 | 3)}
                  >
                    <option value={1}>1</option>
                    <option value={2}>2</option>
                    <option value={3}>3</option>
                  </select>
                </Labeled>
                <Labeled label="length">
                  <input
                    className="input w-full"
                    type="number"
                    min={20}
                    max={2000}
                    value={length}
                    onChange={(e) => setLength(Number(e.target.value))}
                  />
                </Labeled>
                <Labeled label="plugs">
                  <input
                    className="input w-full"
                    type="number"
                    min={0}
                    max={13}
                    value={plugs}
                    onChange={(e) => setPlugs(Number(e.target.value))}
                  />
                </Labeled>
              </div>
              <Labeled label="seed — blank for random">
                <input
                  className="input w-full"
                  placeholder="e.g. 42"
                  value={seed}
                  onChange={(e) => setSeed(e.target.value)}
                />
              </Labeled>
              <button className="btn btn-primary w-full" disabled={busy !== ""} onClick={makeChallenge}>
                {busy === "challenge" ? "generating…" : "generate challenge"}
              </button>
              {challenge && (
                <div className="border border-line rounded-md p-2 space-y-1.5 bg-panel2">
                  <div className="flex items-baseline gap-2 text-[11px] font-mono flex-wrap">
                    <span className="text-phosphor">{challenge.id}</span>
                    <span className="text-dust">
                      tier {challenge.tier} · L{challenge.length} · {challenge.plugs} plugs
                    </span>
                  </div>
                  <KeyView k={challenge.known} />
                  <pre className="font-mono text-[10px] leading-relaxed text-dust max-h-24 overflow-auto whitespace-pre-wrap break-all m-0">
                    {challenge.ciphertext}
                  </pre>
                </div>
              )}
            </div>
          ) : (
            <div className="space-y-2.5">
              <Labeled label="ciphertext">
                <textarea
                  className="input w-full h-20 resize-y"
                  placeholder="paste intercepted ciphertext (A–Z)"
                  value={cipher}
                  onChange={(e) => setCipher(e.target.value)}
                />
              </Labeled>
              <div className="grid grid-cols-2 gap-2">
                <Labeled label="reflector">
                  <select
                    className="select w-full"
                    value={known.reflector ?? ""}
                    onChange={(e) => setKnownField("reflector", e.target.value)}
                  >
                    <option value="">?</option>
                    <option value="B">B</option>
                    <option value="C">C</option>
                  </select>
                </Labeled>
                <Labeled label="rotors">
                  <input
                    className="input w-full"
                    placeholder="II IV V"
                    value={known.rotors ?? ""}
                    onChange={(e) => setKnownField("rotors", e.target.value)}
                  />
                </Labeled>
                <Labeled label="rings">
                  <input
                    className="input w-full"
                    placeholder="BUL"
                    value={known.rings ?? ""}
                    onChange={(e) => setKnownField("rings", e.target.value)}
                  />
                </Labeled>
                <Labeled label="positions">
                  <input
                    className="input w-full"
                    placeholder="WXC"
                    value={known.positions ?? ""}
                    onChange={(e) => setKnownField("positions", e.target.value)}
                  />
                </Labeled>
              </div>
              <Labeled label="plugboard">
                <input
                  className="input w-full"
                  placeholder="AV BS CG — blank if unknown"
                  value={known.plugboard ?? ""}
                  onChange={(e) => setKnownField("plugboard", e.target.value)}
                />
              </Labeled>
            </div>
          )}
        </Panel>

        <Panel title="solvers">
          <div className="space-y-2">
            {POLICY_GROUPS.map((g) => (
              <div key={g.group}>
                <div className="label mb-1">{g.group}</div>
                <div className="grid grid-cols-2 gap-1">
                  {g.items.map((p) => (
                    <label key={p} className="flex items-center gap-1.5 text-[11px] font-mono cursor-pointer">
                      <input
                        type="checkbox"
                        className="checkbox"
                        checked={selected.has(p)}
                        onChange={() => togglePolicy(p)}
                      />
                      <span className={selected.has(p) ? "text-phosphor" : "text-dust"}>{p}</span>
                    </label>
                  ))}
                </div>
              </div>
            ))}
            <Labeled label="evals budget">
              <input
                className="input w-full"
                type="number"
                min={1}
                value={budget}
                onChange={(e) => setBudget(e.target.value)}
              />
            </Labeled>
            <div className="flex gap-2">
              <button className="btn btn-primary flex-1" disabled={!ready || busy !== ""} onClick={startRace}>
                {busy === "race" ? "starting…" : "start race"}
              </button>
              {running && (
                <button className="btn btn-danger" disabled={busy !== ""} onClick={cancelRace}>
                  {busy === "cancel" ? "cancelling…" : "cancel"}
                </button>
              )}
            </div>
          </div>
        </Panel>
      </div>

      <div className="flex-1 min-w-0 w-full space-y-3">
        {error && (
          <div className="border border-alert/40 bg-alert/10 text-alert text-[12px] rounded-md px-3 py-2 break-words">
            {error}
          </div>
        )}
        {race ? (
          <>
            <Panel
              title={`race ${race.race_id}`}
              right={
                <>
                  <span
                    className={`px-1.5 py-0.5 rounded border text-[10px] font-mono ${
                      RUN_TONE[race.status] ?? RUN_TONE.queued
                    }`}
                  >
                    {race.status}
                  </span>
                  <button className="btn" onClick={reveal} disabled={race.challenge_id == null}>
                    reveal
                  </button>
                </>
              }
            >
              <div className="flex flex-wrap gap-x-4 gap-y-1 text-[11px] font-mono text-dust mb-2">
                <span>
                  challenge: <span className="text-glow">{race.challenge_id ?? "free ciphertext"}</span>
                </span>
                <span>budget: {fmtInt(race.budget)}</span>
                <span>solvers: {Object.keys(race.runs).length}</span>
                <span>ciphertext: {race.ciphertext ? `${race.ciphertext.length} letters` : "—"}</span>
                {running && <span className="text-glow">polling 500 ms</span>}
              </div>
              <CompareChart race={race} />
            </Panel>

            {answer && (
              <Panel title="ground truth">
                <div className="space-y-2">
                  <KeyView k={answer.key} />
                  <pre className="font-mono text-[11px] leading-relaxed text-ink/90 bg-[#060c10] border border-line rounded p-2 max-h-28 overflow-auto whitespace-pre-wrap break-all m-0">
                    {answer.plaintext}
                  </pre>
                </div>
              </Panel>
            )}

            <div className="grid gap-3 lg:grid-cols-2 items-start">
              {Object.entries(race.runs).map(([policy, run], i) => (
                <PolicyCard key={policy} policy={policy} run={run} color={CHART_COLORS[i % CHART_COLORS.length]} />
              ))}
            </div>
          </>
        ) : (
          <Panel title="race">
            <Empty>no race yet — configure the problem, pick solvers, and start</Empty>
          </Panel>
        )}
      </div>
    </div>
  );
}

/** Englishness-vs-evals for every policy in one chart. */
function CompareChart({ race }: { race: RaceState }) {
  const policies = Object.keys(race.runs);
  const budgets = new Set<number>();
  const series = new Map<string, Map<number, number>>();
  for (const [policy, run] of Object.entries(race.runs)) {
    const pts = new Map<number, number>();
    for (const point of run.trajectory ?? []) {
      pts.set(point[0], point[1]);
      budgets.add(point[0]);
    }
    series.set(policy, pts);
  }
  const rows: Array<Record<string, number | null>> = [...budgets].sort((a, b) => a - b).map((x) => {
    const row: Record<string, number | null> = { evals: x };
    for (const p of policies) row[p] = series.get(p)?.get(x) ?? null;
    return row;
  });
  return (
    <ResponsiveContainer width="100%" height={300}>
      <LineChart data={rows} margin={{ top: 6, right: 12, bottom: 0, left: 0 }}>
        <CartesianGrid stroke={GRID} strokeDasharray="2 4" />
        <XAxis
          dataKey="evals"
          type="number"
          domain={["auto", "auto"]}
          tick={TICK}
          stroke={AXIS}
          tickFormatter={fmtCompact}
        />
        <YAxis
          domain={[0, 1]}
          ticks={[0, 0.25, 0.5, 0.75, 1]}
          tick={TICK}
          stroke={AXIS}
          width={36}
          tickFormatter={(v: number) => v.toFixed(2)}
        />
        <Tooltip content={<ChartTip />} isAnimationActive={false} />
        <Legend wrapperStyle={{ fontSize: 10, fontFamily: "monospace" }} />
        {policies.map((p, i) => (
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
  );
}

function PolicyCard({ policy, run, color }: { policy: string; run: RaceRun; color: string }) {
  const traj = (run.trajectory ?? []).map((point) => ({
    evals: point[0],
    englishness: point[1],
    accuracy: point[2],
  }));
  return (
    <section className="card">
      <header className="flex items-center gap-2 px-3 py-2 border-b border-line flex-wrap">
        <span className="inline-block w-2 h-2 rounded-sm shrink-0" style={{ background: color }} />
        <h3 className="font-mono text-[12px] tracking-[0.15em] uppercase">{policy}</h3>
        <span className={`ml-auto px-1.5 py-0.5 rounded border text-[10px] font-mono ${RUN_TONE[run.status] ?? RUN_TONE.queued}`}>
          {run.status}
        </span>
        {run.last_action && (
          <span className="px-1.5 py-0.5 rounded border border-glow/30 bg-glow/10 text-glow text-[10px] font-mono">
            {run.last_action}
          </span>
        )}
      </header>
      <div className="p-3 space-y-3">
        <div className="grid grid-cols-3 gap-2">
          <Stat label="evals" value={fmtInt(run.evals)} />
          <Stat label="seconds" value={fmtNum(run.seconds, 2)} />
          <Stat label="englishness" value={fmtNum(run.englishness, 3)} tone="ok" />
          <Stat label="confidence" value={fmtNum(run.confidence, 3)} tone="info" />
          <Stat
            label="accuracy"
            value={fmtNum(run.accuracy, 3)}
            tone={run.accuracy != null && run.accuracy >= 0.9 ? "ok" : "ink"}
          />
          <Stat label="solved at" value={run.solved_at != null ? fmtInt(run.solved_at) : "—"} tone="ok" />
          {run.field_rounds != null && run.field_rounds > 0 && (
            <Stat
              label="field rounds"
              value={fmtInt(run.field_rounds)}
              tone={run.field_done ? "ok" : "info"}
            />
          )}
          {run.field_conf && (
            <Stat
              label="field conf"
              value={`eng ${fmtNum(run.field_conf.englishness, 2)} · z ${fmtNum(run.field_conf.gap_z, 1)}`}
              tone={run.field_conf.confident ? "ok" : "ink"}
            />
          )}
        </div>

        <ActionStrip actions={run.actions} />

        <div>
          <div className="label mb-1">best key</div>
          <KeyView k={run.key} />
        </div>

        <div>
          <div className="label mb-1">plaintext</div>
          <pre className="font-mono text-[11px] leading-relaxed text-ink/90 bg-[#060c10] border border-line rounded p-2 max-h-24 overflow-auto whitespace-pre-wrap break-all m-0">
            {run.plaintext ?? "—"}
          </pre>
        </div>

        {run.correct && (
          <div>
            <div className="label mb-1">correct vs truth</div>
            <CorrectBlocks correct={run.correct} plaintext={run.plaintext} />
          </div>
        )}

        <div>
          <div className="label mb-1">englishness vs evals</div>
          <ResponsiveContainer width="100%" height={110}>
            <LineChart data={traj} margin={{ top: 4, right: 8, bottom: 0, left: 0 }}>
              <CartesianGrid stroke={GRID} strokeDasharray="2 4" />
              <XAxis dataKey="evals" tick={TICK} stroke={AXIS} tickFormatter={fmtCompact} />
              <YAxis
                domain={[0, 1]}
                ticks={[0, 0.5, 1]}
                tick={TICK}
                stroke={AXIS}
                width={32}
                tickFormatter={(v: number) => v.toFixed(1)}
              />
              <Tooltip content={<ChartTip />} isAnimationActive={false} />
              <Line
                type="monotone"
                dataKey="englishness"
                stroke="#3dff9c"
                strokeWidth={1.5}
                dot={false}
                isAnimationActive={false}
              />
              <Line
                type="monotone"
                dataKey="accuracy"
                stroke="#38dcf0"
                strokeWidth={1}
                strokeDasharray="3 3"
                dot={false}
                connectNulls
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
    </section>
  );
}

function ActionStrip({ actions }: { actions: Record<string, number> | null }) {
  if (!actions || Object.keys(actions).length === 0) {
    return <div className="text-[11px] text-dust">no controller actions (baseline solver)</div>;
  }
  const keys = [...new Set([...ACTION_ORDER.filter((a) => a in actions), ...Object.keys(actions)])];
  const max = Math.max(1, ...keys.map((k) => actions[k] ?? 0));
  return (
    <div>
      <div className="label mb-1">action counts</div>
      <div className="flex items-end gap-1">
        {keys.map((k) => {
          const v = actions[k] ?? 0;
          return (
            <div key={k} className="flex-1 min-w-0" title={`${k}: ${fmtInt(v)}`}>
              <div className="text-[10px] tabular-nums text-center text-ink/80">{fmtCompact(v)}</div>
              <div className="h-5 rounded-sm border border-line bg-panel2 relative overflow-hidden">
                <div className="absolute inset-y-0 left-0 bg-phosphor/50" style={{ width: `${(v / max) * 100}%` }} />
              </div>
              <div className="text-[9px] text-dust text-center truncate mt-0.5">{k}</div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function CorrectBlocks({ correct, plaintext }: { correct: string; plaintext: string | null }) {
  const MAX = 400;
  const shown = correct.slice(0, MAX);
  return (
    <div>
      <div className="flex flex-wrap gap-px font-mono text-[10px] leading-none">
        {shown.split("").map((c, i) => (
          <span
            key={i}
            title={`letter ${i + 1}`}
            className={`w-[14px] h-[17px] flex items-center justify-center rounded-[2px] ${
              c === "1" ? "bg-phosphor/15 text-phosphor" : "bg-alert/15 text-alert"
            }`}
          >
            {plaintext ? (plaintext[i] ?? "·") : "·"}
          </span>
        ))}
      </div>
      {correct.length > MAX && <div className="mt-1 text-[10px] text-dust">+{correct.length - MAX} more letters</div>}
    </div>
  );
}
