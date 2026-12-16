"use client";

import { useState } from "react";
import {
  CaretDown,
  CaretRight,
  Clock,
  FilmStrip,
  TerminalWindow,
  Warning,
} from "@phosphor-icons/react";
import { resolveMediaUrl } from "@/lib/api";
import type { IncidentItem, Verdict } from "@/lib/types";

interface IncidentFeedProps {
  apiBase: string;
  incidents: IncidentItem[];
  loading: boolean;
  error: string | null;
  verdictFilter: string;
  onVerdictFilterChange: (verdict: string) => void;
  onSimulateBurst: () => void;
}

function verdictBadgeClass(verdict: Verdict): string {
  if (verdict === "ESCALATE") {
    return "border-rose-500/40 bg-rose-500/15 text-rose-300";
  }
  if (verdict === "WATCH") {
    return "border-amber-500/40 bg-amber-500/15 text-amber-300";
  }
  return "border-zinc-700 bg-zinc-800/80 text-zinc-300";
}

export function IncidentFeed({
  apiBase,
  incidents,
  loading,
  error,
  verdictFilter,
  onVerdictFilterChange,
  onSimulateBurst,
}: IncidentFeedProps) {
  const [expandedId, setExpandedId] = useState<string | null>(null);

  return (
    <section className="flex h-full flex-col border border-zinc-800 bg-zinc-900/40">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 px-4 py-2.5">
        <div className="flex items-center gap-2">
          <TerminalWindow size={16} className="text-emerald-400" />
          <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-200">
            Tier 2 Investigator Feed
          </h2>
          <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[11px] tabular-nums text-zinc-300">
            {incidents.length}
          </span>
        </div>

        <div className="flex items-center gap-1">
          {(["ALL", "ESCALATE", "WATCH", "DISMISS"] as const).map((v) => (
            <button
              key={v}
              type="button"
              onClick={() => onVerdictFilterChange(v)}
              className={`rounded px-2 py-1 font-mono text-[11px] transition-colors ${
                verdictFilter === v
                  ? "bg-zinc-100 font-semibold text-zinc-950"
                  : "text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
              }`}
            >
              {v}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div className="flex items-center gap-2 border-b border-rose-500/30 bg-rose-500/10 px-4 py-2 text-xs text-rose-300">
          <Warning size={15} />
          <span>{error}</span>
        </div>
      )}

      <div className="flex-1 divide-y divide-zinc-800 overflow-y-auto max-h-[620px]">
        {loading && incidents.length === 0 ? (
          <div className="space-y-3 p-4">
            {[0, 1, 2].map((idx) => (
              <div
                key={idx}
                className="h-20 animate-pulse rounded border border-zinc-800 bg-zinc-900/70"
              />
            ))}
          </div>
        ) : incidents.length === 0 ? (
          <div className="flex flex-col items-center justify-center gap-3 px-6 py-12 text-center">
            <p className="text-sm font-medium text-zinc-200">
              No investigated incidents recorded
            </p>
            <p className="max-w-xs text-xs text-zinc-400">
              Trigger a synthetic scene burst or wait for Tier 1 spatio-temporal
              rules to fire.
            </p>
            <button
              type="button"
              onClick={onSimulateBurst}
              className="rounded-md border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-medium text-emerald-300 hover:bg-emerald-500/25 active:scale-[0.98]"
            >
              Run Demo Burst
            </button>
          </div>
        ) : (
          incidents.map((item) => {
            const eventId = item.event.event_id;
            const isOpen = expandedId === eventId;
            const clipUrl = resolveMediaUrl(apiBase, item.clip_url);
            return (
              <article key={eventId} className="bg-zinc-950/40">
                <button
                  type="button"
                  onClick={() => setExpandedId(isOpen ? null : eventId)}
                  className="flex w-full items-start justify-between gap-3 px-4 py-3 text-left transition-colors hover:bg-zinc-900/60"
                >
                  <div className="min-w-0 flex-1 space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span
                        className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${verdictBadgeClass(
                          item.report.verdict
                        )}`}
                      >
                        {item.report.verdict}
                      </span>
                      <span className="font-mono text-[11px] uppercase text-zinc-300">
                        {item.event.trigger_type}
                      </span>
                      {item.event.zone_id && (
                        <span className="font-mono text-[11px] text-zinc-500">
                          {item.event.zone_id}
                        </span>
                      )}
                    </div>
                    <p className="line-clamp-2 text-xs leading-relaxed text-zinc-300">
                      {item.report.summary}
                    </p>
                    <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] tabular-nums text-zinc-500">
                      <span className="inline-flex items-center gap-1">
                        <Clock size={12} />
                        {item.event.timestamp_iso.slice(11, 19)} UTC
                      </span>
                      <span>{item.tool_steps.length} tool steps</span>
                      <span>{item.investigation_latency_ms.toFixed(1)} ms</span>
                    </div>
                  </div>
                  <span className="mt-0.5 text-zinc-500">
                    {isOpen ? <CaretDown size={15} /> : <CaretRight size={15} />}
                  </span>
                </button>

                {isOpen && (
                  <div className="space-y-3 border-t border-zinc-800/80 bg-zinc-900/50 px-4 py-3 text-xs">
                    <div className="space-y-1">
                      <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                        Evidence Reasoning
                      </div>
                      <p className="leading-relaxed text-zinc-200">
                        {item.report.evidence_reasoning}
                      </p>
                      {item.report.false_alarm_reason && (
                        <p className="rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-[11px] text-zinc-300">
                          Dismissal reason: {item.report.false_alarm_reason}
                        </p>
                      )}
                    </div>

                    <div className="space-y-1.5">
                      <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                        LangGraph Tool-Call Trace
                      </div>
                      <div className="divide-y divide-zinc-800 border border-zinc-800 bg-zinc-950">
                        {item.tool_steps.map((step) => (
                          <div
                            key={step.step_index}
                            className="space-y-1 px-2.5 py-2 font-mono text-[11px]"
                          >
                            <div className="flex items-center justify-between text-emerald-400">
                              <span>
                                [{step.step_index}] {step.tool_name}
                              </span>
                              <span className="tabular-nums text-zinc-500">
                                {step.latency_ms.toFixed(2)} ms
                              </span>
                            </div>
                            <div className="text-zinc-300">{step.result_summary}</div>
                          </div>
                        ))}
                      </div>
                    </div>

                    {item.artifact_urls.length > 0 && (
                      <div className="space-y-1.5">
                        <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                          Visual Evidence Crops & Keyframes
                        </div>
                        <div className="grid grid-cols-3 gap-2">
                          {item.artifact_urls.slice(0, 6).map((art) => {
                            const src = resolveMediaUrl(apiBase, art.url);
                            if (!src) return null;
                            return (
                              <a
                                key={art.artifact_id}
                                href={src}
                                target="_blank"
                                rel="noreferrer"
                                className="group overflow-hidden border border-zinc-800 bg-zinc-950"
                              >
                                <img
                                  src={src}
                                  alt={art.description || art.kind}
                                  className="aspect-video w-full object-cover transition-transform group-hover:scale-105"
                                />
                                <div className="truncate px-1.5 py-1 font-mono text-[10px] text-zinc-400">
                                  {art.kind}
                                </div>
                              </a>
                            );
                          })}
                        </div>
                      </div>
                    )}

                    {clipUrl && (
                      <div className="space-y-1.5">
                        <div className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                          <FilmStrip size={13} />
                          <span>Evidence Clip</span>
                        </div>
                        <video
                          controls
                          preload="metadata"
                          src={clipUrl}
                          className="w-full border border-zinc-800 bg-zinc-950"
                        />
                      </div>
                    )}
                  </div>
                )}
              </article>
            );
          })
        )}
      </div>
    </section>
  );
}
