import type {
  Answer,
  Challenge,
  ChallengeRequest,
  EncryptRequest,
  EncryptResponse,
  Health,
  RaceRequest,
  RaceState,
  ResultsResponse,
} from "./types";

/** Same-origin by default; override via `?api=http://host:port` query param. */
export const API_BASE = new URLSearchParams(window.location.search).get("api") ?? "";

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      headers: { "Content-Type": "application/json" },
      ...init,
    });
  } catch {
    throw new Error(`cannot reach API at ${API_BASE || "origin"}${path} — is \`crypta serve\` running?`);
  }
  if (!res.ok) {
    let detail = "";
    try {
      detail = await res.text();
    } catch {
      // ignore body read failures
    }
    throw new ApiError(res.status, `HTTP ${res.status}${detail ? `: ${detail.slice(0, 300)}` : ""}`);
  }
  return (await res.json()) as T;
}

export function errMsg(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

export const api = {
  health: () => request<Health>("/api/health"),

  encrypt: (body: EncryptRequest) =>
    request<EncryptResponse>("/api/encrypt", { method: "POST", body: JSON.stringify(body) }),

  challenge: (body: ChallengeRequest) =>
    request<Challenge>("/api/challenge", { method: "POST", body: JSON.stringify(body) }),

  answer: (challengeId: string) =>
    request<Answer>(`/api/challenge/${encodeURIComponent(challengeId)}/answer`),

  race: (body: RaceRequest) =>
    request<{ race_id: string }>("/api/race", { method: "POST", body: JSON.stringify(body) }),

  raceState: (raceId: string) => request<RaceState>(`/api/race/${encodeURIComponent(raceId)}`),

  cancelRace: (raceId: string) =>
    request<{ status: string }>(`/api/race/${encodeURIComponent(raceId)}/cancel`, {
      method: "POST",
      body: "{}",
    }),

  results: () => request<ResultsResponse>("/api/results"),
};
