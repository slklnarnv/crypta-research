import { useEffect, useState } from "react";
import { api } from "./api/client";
import LiveRace from "./views/LiveRace";
import MachineView from "./views/MachineView";
import Research from "./views/Research";

type Tab = "race" | "machine" | "research";

const TABS: Array<{ id: Tab; label: string }> = [
  { id: "race", label: "LIVE RACE" },
  { id: "machine", label: "MACHINE" },
  { id: "research", label: "RESEARCH" },
];

export default function App() {
  const [tab, setTab] = useState<Tab>("race");
  const [health, setHealth] = useState<"unknown" | "ok" | "down">("unknown");

  useEffect(() => {
    let alive = true;
    api
      .health()
      .then((h) => {
        if (alive) setHealth(h.status === "ok" ? "ok" : "down");
      })
      .catch(() => {
        if (alive) setHealth("down");
      });
    return () => {
      alive = false;
    };
  }, []);

  return (
    <div className="min-h-screen flex flex-col">
      <header className="border-b border-line bg-panel/80 sticky top-0 z-10">
        <div className="max-w-[1440px] mx-auto px-4 h-12 flex items-center gap-6">
          <div className="flex items-baseline gap-3 min-w-0">
            <span className="text-phosphor font-mono text-lg tracking-[0.35em] font-bold select-none">CRYPTA</span>
            <span className="hidden md:block text-[10px] text-dust tracking-[0.25em] uppercase truncate">
              enigma cryptanalysis console
            </span>
          </div>
          <nav className="ml-auto flex items-center gap-1">
            {TABS.map((t) => (
              <button
                key={t.id}
                onClick={() => setTab(t.id)}
                className={`px-3 py-1.5 text-[11px] font-mono tracking-[0.18em] rounded border transition-colors duration-150 ${
                  tab === t.id
                    ? "text-phosphor bg-phosphor/10 border-phosphor/30"
                    : "text-dust border-transparent hover:text-ink"
                }`}
              >
                {t.label}
              </button>
            ))}
            <span
              title={`api ${health}`}
              className={`ml-2 w-2 h-2 rounded-full shrink-0 ${
                health === "ok"
                  ? "bg-phosphor shadow-[0_0_6px_rgba(61,255,156,0.9)]"
                  : health === "down"
                    ? "bg-alert"
                    : "bg-dust"
              }`}
            />
          </nav>
        </div>
      </header>
      <main className="flex-1 w-full max-w-[1440px] mx-auto px-4 py-4">
        {/* views stay mounted so a running race keeps polling across tab switches */}
        <div className={tab === "race" ? "" : "hidden"}>
          <LiveRace />
        </div>
        <div className={tab === "machine" ? "" : "hidden"}>
          <MachineView />
        </div>
        <div className={tab === "research" ? "" : "hidden"}>
          <Research />
        </div>
      </main>
    </div>
  );
}
