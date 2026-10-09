import { Fragment, useState } from "react";
import { api, errMsg } from "../api/client";
import type { EncryptResponse, EnigmaKey } from "../api/types";
import { KeyView, Labeled, Panel } from "../components/ui";

const DEFAULT_KEY: EnigmaKey = {
  reflector: "B",
  rotors: "II IV V",
  rings: "AAA",
  positions: "AAA",
  plugboard: "",
};

/** plugboard-in, right, middle, left, reflector, left, middle, right, plugboard-out */
const PATH_LABELS = ["plug", "R", "M", "L", "refl", "L", "M", "R", "plug"];

export default function MachineView() {
  const [key, setKey] = useState<EnigmaKey>(DEFAULT_KEY);
  const [randomKey, setRandomKey] = useState(false);
  const [text, setText] = useState("attack at dawn");
  const [res, setRes] = useState<EncryptResponse | null>(null);
  const [sel, setSel] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  function setField<K extends keyof EnigmaKey>(field: K, value: string) {
    setKey((prev) => ({ ...prev, [field]: value }));
  }

  async function run() {
    setBusy(true);
    setError(null);
    setSel(0);
    try {
      setRes(await api.encrypt({ text, key: randomKey ? null : key, trace: true }));
    } catch (e) {
      setError(errMsg(e));
    } finally {
      setBusy(false);
    }
  }

  const trace = res?.trace ?? [];
  const step = trace[sel] ?? trace[0] ?? null;

  return (
    <div className="flex flex-col xl:flex-row gap-3 items-start">
      <div className="xl:w-[330px] shrink-0 w-full space-y-3">
        <Panel title="key">
          <div className="space-y-2.5">
            <label className="flex items-center gap-2 text-[11px] font-mono cursor-pointer">
              <input
                type="checkbox"
                className="checkbox"
                checked={randomKey}
                onChange={(e) => setRandomKey(e.target.checked)}
              />
              <span className={randomKey ? "text-phosphor" : "text-dust"}>random key (server picks)</span>
            </label>
            <div className={randomKey ? "opacity-40 pointer-events-none space-y-2.5" : "space-y-2.5"}>
              <div className="grid grid-cols-2 gap-2">
                <Labeled label="reflector">
                  <select
                    className="select w-full"
                    value={key.reflector}
                    onChange={(e) => setField("reflector", e.target.value)}
                  >
                    <option value="B">B</option>
                    <option value="C">C</option>
                  </select>
                </Labeled>
                <Labeled label="rotors (L M R)">
                  <input
                    className="input w-full"
                    placeholder="II IV V"
                    value={key.rotors}
                    onChange={(e) => setField("rotors", e.target.value)}
                  />
                </Labeled>
                <Labeled label="rings">
                  <input
                    className="input w-full"
                    placeholder="BUL"
                    maxLength={3}
                    value={key.rings}
                    onChange={(e) => setField("rings", e.target.value)}
                  />
                </Labeled>
                <Labeled label="positions">
                  <input
                    className="input w-full"
                    placeholder="WXC"
                    maxLength={3}
                    value={key.positions}
                    onChange={(e) => setField("positions", e.target.value)}
                  />
                </Labeled>
              </div>
              <Labeled label="plugboard pairs">
                <input
                  className="input w-full"
                  placeholder="AV BS CG"
                  value={key.plugboard}
                  onChange={(e) => setField("plugboard", e.target.value)}
                />
              </Labeled>
            </div>
          </div>
        </Panel>

        <Panel title="text">
          <div className="space-y-2.5">
            <Labeled label="plaintext in">
              <textarea className="input w-full h-24 resize-y" value={text} onChange={(e) => setText(e.target.value)} />
            </Labeled>
            <button className="btn btn-primary w-full" disabled={busy || text.trim().length === 0} onClick={run}>
              {busy ? "encrypting…" : "encrypt"}
            </button>
            <div className="text-[10px] text-dust leading-relaxed">
              non-letters are dropped; encryption = decryption (involution)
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
        {res ? (
          <>
            <Panel
              title="output"
              right={<span className="text-[11px] font-mono text-dust">{res.ciphertext.length} letters</span>}
            >
              <div className="space-y-2">
                <pre className="font-mono text-[12px] leading-relaxed text-phosphor bg-[#060c10] border border-line rounded p-2 max-h-32 overflow-auto whitespace-pre-wrap break-all m-0">
                  {res.ciphertext}
                </pre>
                <div>
                  <div className="label mb-1">{randomKey ? "key chosen by server" : "key used"}</div>
                  <KeyView k={res.key} />
                </div>
              </div>
            </Panel>

            {trace.length > 0 && (
              <Panel title={`trace · ${trace.length} letter${trace.length === 1 ? "" : "s"} traced`}>
                <div className="flex gap-1 overflow-x-auto pb-1">
                  {trace.map((t, i) => (
                    <button
                      key={i}
                      title={`${t.input} → ${t.output} at ${t.positions}`}
                      onClick={() => setSel(i)}
                      className={`shrink-0 w-11 rounded border py-1 font-mono text-center transition-colors duration-150 ${
                        i === sel ? "border-phosphor/60 bg-phosphor/10" : "border-line hover:border-phosphor/40"
                      }`}
                    >
                      <div className={`text-[11px] ${i === sel ? "text-phosphor" : "text-ink/80"}`}>{t.positions}</div>
                      <div className="text-[9px] text-dust">
                        {t.input}→{t.output}
                      </div>
                    </button>
                  ))}
                </div>
                <div className="mt-1.5 text-[10px] text-dust">click a window to inspect its signal path</div>
              </Panel>
            )}

            {step && (
              <Panel
                title={`signal path · ${step.input} → ${step.output}`}
                right={<span className="text-[11px] font-mono text-dust">step {sel + 1} · positions {step.positions}</span>}
              >
                <div className="flex flex-wrap items-center gap-1">
                  {step.path.map((letter, i) => (
                    <Fragment key={i}>
                      {i > 0 && <span className="text-dust text-[12px] px-0.5">→</span>}
                      <div
                        className={`flex flex-col items-center rounded border w-12 py-1 ${
                          i === 4 ? "border-glow/60 bg-glow/10" : "border-line bg-panel2"
                        }`}
                      >
                        <span className="text-[8px] tracking-wider text-dust uppercase">{PATH_LABELS[i]}</span>
                        <span className={`font-mono text-lg ${i === 4 ? "text-glow" : "text-phosphor"}`}>{letter}</span>
                      </div>
                    </Fragment>
                  ))}
                </div>
                <div className="mt-2 text-[10px] text-dust font-mono">
                  plugboard → right → middle → left → reflector → left → middle → right → plugboard
                </div>
              </Panel>
            )}
          </>
        ) : (
          <Panel title="output">
            <div className="border border-dashed border-line rounded-md px-4 py-6 text-center text-[12px] text-dust">
              enter a key and text, then encrypt to see the ciphertext and the traced signal path
            </div>
          </Panel>
        )}
      </div>
    </div>
  );
}
