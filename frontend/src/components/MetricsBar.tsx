"use client";

import { useState } from "react";
import {
  Cpu,
  Lightning,
  LinkSimple,
  Pulse,
  ShieldCheck,
} from "@phosphor-icons/react";
import type { TelemetryMetrics } from "@/lib/types";

interface MetricsBarProps {
  apiBase: string;
  onApiBaseChange: (nextUrl: string) => void;
  telemetry: TelemetryMetrics | null;
  wsStatus: "connecting" | "connected" | "disconnected";
  simulating: boolean;
  onSimulateBurst: () => void;
}

export function MetricsBar({
  apiBase,
  onApiBaseChange,
  telemetry,
  wsStatus,
  simulating,
  onSimulateBurst,
}: MetricsBarProps) {
  const [editingUrl, setEditingUrl] = useState(false);
  const [draftUrl, setDraftUrl] = useState(apiBase);

  const handleSaveUrl = (e: React.FormEvent) => {
    e.preventDefault();
    onApiBaseChange(draftUrl);
    setEditingUrl(false);
  };

  return (
    <header className="border-b border-zinc-800 bg-zinc-950/95">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
        <div className="flex items-center gap-3">
          <div className="flex h-8 w-8 items-center justify-center rounded-md border border-zinc-800 bg-zinc-900 text-emerald-400">
            <ShieldCheck size={18} weight="bold" />
          </div>
          <div>
            <div className="flex items-center gap-2.5">
              <h1 className="text-sm font-semibold tracking-tight text-zinc-100">
                StreamWatch
              </h1>
              <span
                className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 font-mono text-[11px] ${
                  wsStatus === "connected"
                    ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-400"
                    : wsStatus === "connecting"
                    ? "border-amber-500/30 bg-amber-500/10 text-amber-300"
                    : "border-rose-500/30 bg-rose-500/10 text-rose-300"
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    wsStatus === "connected"
                      ? "bg-emerald-400"
                      : wsStatus === "connecting"
                      ? "bg-amber-400"
                      : "bg-rose-400"
                  }`}
                />
                {wsStatus === "connected"
                  ? "STREAM LIVE"
                  : wsStatus === "connecting"
                  ? "CONNECTING"
                  : "OFFLINE"}
              </span>
            </div>
            <p className="text-xs text-zinc-400">
              Event-Gated Multimodal Video Investigator
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-4 border-zinc-800 sm:gap-6">
          <div className="flex items-center gap-4 divide-x divide-zinc-800 font-mono text-xs tabular-nums">
            <div className="flex items-center gap-1.5">
              <Pulse size={14} className="text-zinc-500" />
              <span className="text-zinc-400">FPS</span>
              <span className="font-medium text-zinc-100">
                {telemetry ? telemetry.fps.toFixed(1) : "--"}
              </span>
            </div>
            <div className="flex items-center gap-1.5 pl-4">
              <span className="text-zinc-400">TRACKS</span>
              <span className="font-medium text-zinc-100">
                {telemetry ? telemetry.active_tracks : "--"}
              </span>
            </div>
            <div className="flex items-center gap-1.5 pl-4">
              <span className="text-zinc-400">TRIGGERS</span>
              <span className="font-medium text-zinc-100">
                {telemetry ? telemetry.events_triggered : "--"}
              </span>
            </div>
            <div className="flex items-center gap-1.5 pl-4">
              <Cpu size={14} className="text-zinc-500" />
              <span className="text-zinc-400">VLM SAVINGS</span>
              <span className="font-medium text-emerald-400">
                {telemetry ? `${telemetry.vlm_savings_pct.toFixed(1)}%` : "--"}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setDraftUrl(apiBase);
                setEditingUrl((v) => !v);
              }}
              className="inline-flex items-center gap-1.5 rounded-md border border-zinc-800 bg-zinc-900 px-2.5 py-1.5 text-xs font-medium text-zinc-300 transition-colors hover:border-zinc-700 hover:text-zinc-100 active:scale-[0.98]"
            >
              <LinkSimple size={14} />
              <span>Endpoint</span>
            </button>

            <button
              type="button"
              onClick={onSimulateBurst}
              disabled={simulating}
              className="inline-flex items-center gap-1.5 rounded-md border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-medium text-emerald-300 transition-colors hover:bg-emerald-500/25 disabled:cursor-not-allowed disabled:opacity-50 active:scale-[0.98]"
            >
              <Lightning size={14} weight="bold" />
              <span>{simulating ? "Running Burst..." : "Run Demo Burst"}</span>
            </button>
          </div>
        </div>
      </div>

      {editingUrl && (
        <div className="border-t border-zinc-800 bg-zinc-900/60 px-4 py-2.5 sm:px-6">
          <form
            onSubmit={handleSaveUrl}
            className="mx-auto flex max-w-[1440px] flex-wrap items-end gap-2"
          >
            <div className="flex min-w-[260px] flex-1 flex-col gap-1">
              <label
                htmlFor="backend-url-input"
                className="text-[11px] font-medium uppercase tracking-wider text-zinc-400"
              >
                Backend / Colab GPU Tunnel URL
              </label>
              <input
                id="backend-url-input"
                type="url"
                value={draftUrl}
                onChange={(e) => setDraftUrl(e.target.value)}
                placeholder="http://localhost:8000"
                className="w-full rounded-md border border-zinc-700 bg-zinc-950 px-3 py-1.5 font-mono text-xs text-zinc-100 outline-none focus:border-emerald-500"
              />
            </div>
            <button
              type="submit"
              className="rounded-md bg-emerald-600 px-3 py-1.5 text-xs font-medium text-zinc-950 hover:bg-emerald-500 active:scale-[0.98]"
            >
              Connect
            </button>
            <button
              type="button"
              onClick={() => setEditingUrl(false)}
              className="rounded-md border border-zinc-700 px-3 py-1.5 text-xs font-medium text-zinc-300 hover:bg-zinc-800"
            >
              Cancel
            </button>
          </form>
        </div>
      )}
    </header>
  );
}
