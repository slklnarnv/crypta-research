/** Wire models for the CRYPTA HTTP API — mirrors docs/api.md exactly. */

/** Enigma key in human notation. */
export interface EnigmaKey {
  /** "B" | "C" */
  reflector: string;
  /** left middle right, from I..V, distinct — e.g. "II IV V" */
  rotors: string;
  /** Ringstellung, left middle right — e.g. "BUL" */
  rings: string;
  /** start positions (window letters) — e.g. "WXC" */
  positions: string;
  /** space-separated pairs, at most 13 — e.g. "AV BS CG" */
  plugboard: string;
}

/** Key as the analyst sees it: null = field unknown. */
export type NullableKey = { [K in keyof EnigmaKey]: EnigmaKey[K] | null };

export interface Health {
  status: string;
  version: string;
  controller: boolean;
  scorer: boolean;
}

export interface EncryptRequest {
  text: string;
  /** null -> server picks a random key */
  key: EnigmaKey | null;
  trace: boolean;
}

/** One entry per letter (max 200 letters traced). */
export interface TraceStep {
  input: string;
  output: string;
  /** window letters after stepping for this key press */
  positions: string;
  /** signal after: plugboard-in, right, middle, left, reflector, left, middle, right, plugboard-out */
  path: string[];
}

export interface EncryptResponse {
  ciphertext: string;
  key: EnigmaKey;
  trace?: TraceStep[];
}

export interface ChallengeRequest {
  tier: 1 | 2 | 3;
  length: number;
  plugs: number;
  seed: number | null;
  split: string;
}

export interface Challenge {
  id: string;
  tier: 1 | 2 | 3;
  length: number;
  plugs: number;
  ciphertext: string;
  known: NullableKey;
}

export interface Answer {
  key: EnigmaKey;
  plaintext: string;
}

export const POLICIES = [
  // unstructured baselines
  "random",
  "brute",
  "sa_full",
  "ga_full",
  // fixed schedules
  "hc",
  "sa",
  "ga",
  "hybrid",
  // adaptive controllers
  "rules",
  "learned",
  // v2 whole-field solver
  "field",
] as const;

export type Policy = (typeof POLICIES)[number];

export interface RaceRequest {
  /** or omit and give ciphertext + known */
  challenge_id?: string;
  ciphertext?: string;
  known?: NullableKey | null;
  policies: Policy[];
  budget: number;
}

export type RaceStatus = "running" | "done" | "cancelled";

export type RunStatus = "queued" | "running" | "solved" | "exhausted" | "cancelled" | "error";

/** [evals, englishness, accuracy|null] */
export type TrajectoryPoint = [number, number, number | null];

export interface RaceRun {
  status: RunStatus;
  evals: number;
  seconds: number;
  /** SCREEN PROBE HC SA GA RING POLISH FIELD, or baseline name */
  last_action: string | null;
  actions: Record<string, number> | null;
  /** trigram score normalised: ~0 random text, ~1 English */
  englishness: number | null;
  /** neural estimate of character accuracy, null if no scorer */
  confidence: number | null;
  /** true character accuracy, null without a known answer */
  accuracy: number | null;
  /** evals when accuracy first reached 0.9, null otherwise */
  solved_at: number | null;
  key: EnigmaKey;
  plaintext: string | null;
  /** per-letter correctness vs truth, null without answer */
  correct: string | null;
  trajectory: TrajectoryPoint[];
  /** FIELD rounds completed (v2 field solver only) */
  field_rounds?: number;
  /** true once the field confidence rule accepted the winner */
  field_done?: boolean;
  /** last field confidence readout (field solver only) */
  field_conf?: { englishness: number; gap_z: number; confident: boolean } | null;
}

export interface RaceState {
  race_id: string;
  status: RaceStatus;
  challenge_id: string | null;
  ciphertext: string | null;
  budget: number;
  runs: Record<string, RaceRun>;
}

export interface BenchCell {
  policy: string;
  length: number;
  plugs: number;
  n: number;
  success: number;
  /** Wilson 95% interval */
  ci_low: number;
  ci_high: number;
  /** over solved runs, null if none */
  median_evals: number | null;
  mean_seconds: number | null;
}

export interface Experiment {
  budget: number;
  cells: BenchCell[];
  /** fraction solved vs evaluation budget, over all cells of the experiment */
  ecdf: Record<string, [number, number][]>;
}

export interface ScreeningRow {
  length: number;
  plugs: number;
  seed: number;
  raw_rank: number;
  probe_rank: number;
}

export interface ScorerResults {
  mae: number | null;
  mae_englishness_affine: number | null;
  spearman_cnn: number | null;
  spearman_englishness: number | null;
  /** [cnn_pred, true_acc, englishness, length] */
  samples: [number, number, number, number][] | null;
}

export interface ControllerIteration {
  iteration: number;
  episodes: number;
  solved: number;
  transitions: number;
  loss: number | null;
}

export interface ResultsResponse {
  experiments: Record<string, Experiment> | null;
  screening: ScreeningRow[] | null;
  scorer: ScorerResults | null;
  controller: { history: ControllerIteration[] } | null;
}
