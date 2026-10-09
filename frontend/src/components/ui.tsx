import type { ReactNode } from "react";
import type { EnigmaKey, NullableKey } from "../api/types";

export function Panel({
  title,
  right,
  children,
  className = "",
}: {
  title?: string;
  right?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`card ${className}`}>
      {title && (
        <header className="flex items-center gap-3 px-3 py-2 border-b border-line">
          <h2 className="text-[11px] tracking-[0.2em] text-dust uppercase">{title}</h2>
          <div className="ml-auto flex items-center gap-2">{right}</div>
        </header>
      )}
      <div className="p-3">{children}</div>
    </section>
  );
}

const STAT_TONE = {
  ink: "text-ink",
  ok: "text-phosphor",
  info: "text-glow",
  warn: "text-warn",
  alert: "text-alert",
} as const;

export function Stat({
  label,
  value,
  tone = "ink",
}: {
  label: string;
  value: ReactNode;
  tone?: keyof typeof STAT_TONE;
}) {
  return (
    <div className="border border-line rounded-md bg-panel2 px-2.5 py-2 min-w-0">
      <div className="label truncate">{label}</div>
      <div
        className={`text-base tabular-nums truncate ${STAT_TONE[tone]}`}
        title={typeof value === "string" ? value : undefined}
      >
        {value}
      </div>
    </div>
  );
}

export function Empty({ hint, children }: { hint?: string; children: ReactNode }) {
  return (
    <div className="border border-dashed border-line rounded-md px-4 py-6 text-center">
      <div className="text-[12px] text-dust">{children}</div>
      {hint && <div className="mt-1.5 text-[12px] font-mono text-phosphor/80">$ {hint}</div>}
    </div>
  );
}

export function Labeled({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="block">
      <span className="label block mb-1">{label}</span>
      {children}
    </label>
  );
}

/** Renders a key in monospace; unknown fields (null) display as "?". */
export function KeyView({ k }: { k: EnigmaKey | NullableKey | null | undefined }) {
  if (!k) return null;
  const fields: Array<[string, string]> = [
    ["refl", k.reflector ?? "?"],
    ["rot", k.rotors ?? "?"],
    ["ring", k.rings ?? "?"],
    ["pos", k.positions ?? "?"],
    ["plug", k.plugboard ?? "?"],
  ];
  return (
    <div className="flex flex-wrap gap-x-4 gap-y-0.5 font-mono text-[11px]">
      {fields.map(([label, value]) => (
        <span key={label} className="whitespace-nowrap">
          <span className="text-dust uppercase">{label} </span>
          <span className={value === "?" ? "text-dust/70" : "text-ink"}>{value}</span>
        </span>
      ))}
    </div>
  );
}
