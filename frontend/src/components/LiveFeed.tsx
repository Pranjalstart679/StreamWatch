"use client";

import { useEffect, useState } from "react";
import {
  ArrowsClockwise,
  Pause,
  Play,
  VideoCamera,
  WarningCircle,
} from "@phosphor-icons/react";
import { buildWsUrl, setStreamSource } from "@/lib/api";
import type { StreamPacket, TelemetryMetrics } from "@/lib/types";

interface LiveFeedProps {
  apiBase: string;
  onTelemetryUpdate: (telemetry: TelemetryMetrics) => void;
  onWsStatusChange: (status: "connecting" | "connected" | "disconnected") => void;
  onNewIncidentDetected: () => void;
}

export function LiveFeed({
  apiBase,
  onTelemetryUpdate,
  onWsStatusChange,
  onNewIncidentDetected,
}: LiveFeedProps) {
  const [packet, setPacket] = useState<StreamPacket | null>(null);
  const [wsError, setWsError] = useState<string | null>(null);
  const [sourceMode, setSourceMode] = useState<string>("synthetic");

  useEffect(() => {
    let active = true;
    let ws: WebSocket | null = null;
    let lastIncidentCount = -1;

    onWsStatusChange("connecting");
    setWsError(null);

    try {
      ws = new WebSocket(buildWsUrl(apiBase));
      ws.onopen = () => {
        if (!active) return;
        onWsStatusChange("connected");
        setWsError(null);
      };
      ws.onmessage = (event) => {
        if (!active) return;
        try {
          const parsed = JSON.parse(event.data) as StreamPacket;
          setPacket(parsed);
          setSourceMode(parsed.telemetry.source_mode);
          onTelemetryUpdate(parsed.telemetry);
          if (
            lastIncidentCount >= 0 &&
            parsed.telemetry.incidents_investigated > lastIncidentCount
          ) {
            onNewIncidentDetected();
          }
          lastIncidentCount = parsed.telemetry.incidents_investigated;
        } catch {
          // Ignore malformed frame packets.
        }
      };
      ws.onerror = () => {
        if (!active) return;
        setWsError("Unable to reach WebSocket stream. Verify backend server.");
      };
      ws.onclose = () => {
        if (!active) return;
        onWsStatusChange("disconnected");
      };
    } catch {
      onWsStatusChange("disconnected");
      setWsError("Invalid backend WebSocket URL.");
    }

    return () => {
      active = false;
      if (ws && ws.readyState <= WebSocket.OPEN) {
        ws.close();
      }
    };
  }, [apiBase, onNewIncidentDetected, onTelemetryUpdate, onWsStatusChange]);

  const handleModeSwitch = async (mode: "synthetic" | "paused" | "reset") => {
    try {
      const res = await setStreamSource(apiBase, mode);
      setSourceMode(res.source_mode);
    } catch (err) {
      setWsError(err instanceof Error ? err.message : "Failed to switch stream");
    }
  };

  return (
    <section className="flex flex-col border border-zinc-800 bg-zinc-900/40">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 px-4 py-2.5">
        <div className="flex items-center gap-2">
          <VideoCamera size={16} className="text-emerald-400" />
          <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-200">
            Tier 1 Edge Feed
          </h2>
          {packet && (
            <span className="font-mono text-[11px] tabular-nums text-zinc-400">
              FRAME #{packet.frame_idx}
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => handleModeSwitch("synthetic")}
            className={`inline-flex items-center gap-1 rounded border px-2 py-1 text-[11px] font-medium transition-colors ${
              sourceMode === "synthetic"
                ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                : "border-zinc-800 bg-zinc-900 text-zinc-400 hover:text-zinc-200"
            }`}
          >
            <Play size={12} weight="fill" />
            <span>Synthetic</span>
          </button>
          <button
            type="button"
            onClick={() => handleModeSwitch("paused")}
            className={`inline-flex items-center gap-1 rounded border px-2 py-1 text-[11px] font-medium transition-colors ${
              sourceMode === "paused"
                ? "border-amber-500/40 bg-amber-500/15 text-amber-300"
                : "border-zinc-800 bg-zinc-900 text-zinc-400 hover:text-zinc-200"
            }`}
          >
            <Pause size={12} weight="fill" />
            <span>Pause</span>
          </button>
          <button
            type="button"
            onClick={() => handleModeSwitch("reset")}
            className="inline-flex items-center gap-1 rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-[11px] font-medium text-zinc-400 transition-colors hover:text-zinc-200"
          >
            <ArrowsClockwise size={12} />
            <span>Reset</span>
          </button>
        </div>
      </div>

      <div className="relative aspect-video w-full overflow-hidden bg-zinc-950">
        {packet?.jpeg_base64 ? (
          <img
            src={`data:image/jpeg;base64,${packet.jpeg_base64}`}
            alt="Annotated live Tier 1 edge stream"
            className="h-full w-full object-contain"
          />
        ) : wsError ? (
          <div className="flex h-full flex-col items-center justify-center gap-2 px-6 text-center">
            <WarningCircle size={28} className="text-rose-400" />
            <p className="text-xs font-medium text-zinc-200">{wsError}</p>
            <p className="font-mono text-[11px] text-zinc-500">
              Start backend: uvicorn backend.main:app --reload
            </p>
          </div>
        ) : (
          <div className="flex h-full flex-col items-center justify-center gap-3 p-6">
            <div className="h-8 w-44 animate-pulse rounded bg-zinc-900" />
            <p className="font-mono text-xs text-zinc-500">
              Awaiting Tier 1 annotated frames...
            </p>
          </div>
        )}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-zinc-800 px-4 py-2 text-[11px] text-zinc-400">
        <div className="flex flex-wrap items-center gap-3 font-mono">
          <span>
            PROVIDER:{" "}
            <strong className="font-medium text-zinc-200">
              {packet?.telemetry.vlm_provider ?? "mock"}
            </strong>
          </span>
          <span>
            ZONES:{" "}
            <strong className="font-medium text-zinc-200">
              {packet?.zones.map((z) => z.zone_id).join(", ") || "loading"}
            </strong>
          </span>
        </div>
        <div className="font-mono tabular-nums text-zinc-400">
          VLM CALLS: {packet?.telemetry.vlm_calls_made ?? 0} /{" "}
          {packet?.telemetry.naive_1fps_baseline_calls ?? 0} (1-FPS BASELINE)
        </div>
      </div>
    </section>
  );
}
