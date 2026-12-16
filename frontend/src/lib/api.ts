import type { AskResponse, IncidentItem, TelemetryMetrics } from "./types";

export const DEFAULT_API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

const STORAGE_KEY = "streamwatch_api_base";

export function getStoredApiBase(): string {
  if (typeof window === "undefined") {
    return DEFAULT_API_BASE;
  }
  return window.localStorage.getItem(STORAGE_KEY) || DEFAULT_API_BASE;
}

export function setStoredApiBase(url: string): string {
  const cleaned = url.trim().replace(/\/+$/, "") || DEFAULT_API_BASE;
  if (typeof window !== "undefined") {
    window.localStorage.setItem(STORAGE_KEY, cleaned);
  }
  return cleaned;
}

export function resolveMediaUrl(apiBase: string, path: string | null): string | null {
  if (!path) return null;
  if (path.startsWith("http://") || path.startsWith("https://")) {
    return path;
  }
  const base = apiBase.replace(/\/+$/, "");
  return `${base}${path.startsWith("/") ? path : `/${path}`}`;
}

export function buildWsUrl(apiBase: string): string {
  const clean = apiBase.replace(/\/+$/, "");
  if (clean.startsWith("https://")) {
    return clean.replace("https://", "wss://") + "/ws/stream";
  }
  return clean.replace("http://", "ws://") + "/ws/stream";
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text || res.statusText}`);
  }
  return (await res.json()) as T;
}

export async function fetchMetrics(apiBase: string): Promise<{
  telemetry: TelemetryMetrics;
  benchmarks: Record<string, unknown>;
}> {
  return requestJson(`${apiBase}/api/metrics`);
}

export async function fetchIncidents(
  apiBase: string,
  params?: { verdict?: string; zone_id?: string }
): Promise<{ count: number; incidents: IncidentItem[] }> {
  const search = new URLSearchParams();
  if (params?.verdict && params.verdict !== "ALL") {
    search.set("verdict", params.verdict);
  }
  if (params?.zone_id && params.zone_id !== "ALL") {
    search.set("zone_id", params.zone_id);
  }
  const qs = search.toString();
  return requestJson(`${apiBase}/api/incidents${qs ? `?${qs}` : ""}`);
}

export async function simulateBurst(
  apiBase: string
): Promise<{ created_count: number; telemetry: TelemetryMetrics }> {
  return requestJson(`${apiBase}/api/incidents/simulate`, {
    method: "POST",
    body: JSON.stringify({ num_frames: 160, fps: 10.0 }),
  });
}

export async function setStreamSource(
  apiBase: string,
  mode: "synthetic" | "paused" | "reset"
): Promise<{ source_mode: string }> {
  return requestJson(`${apiBase}/api/stream/source`, {
    method: "POST",
    body: JSON.stringify({ mode }),
  });
}

export async function askVideo(
  apiBase: string,
  query: string,
  topK: number = 5
): Promise<AskResponse> {
  return requestJson(`${apiBase}/api/ask`, {
    method: "POST",
    body: JSON.stringify({ query, top_k: topK }),
  });
}
