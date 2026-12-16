"use client";

import { useState } from "react";
import {
  Eye,
  MagnifyingGlass,
  PlayCircle,
  WarningCircle,
} from "@phosphor-icons/react";
import { askVideo, resolveMediaUrl } from "@/lib/api";
import type { AskResponse, CitationItem } from "@/lib/types";

interface AskVideoChatProps {
  apiBase: string;
}

const SAMPLE_QUERIES = [
  "Show unattended backpack in zone b lobby",
  "What color was the unattended backpack in lobby?",
  "Was there a critical fall or collapse?",
  "Show dismissed incidents in zone a vault",
];

export function AskVideoChat({ apiBase }: AskVideoChatProps) {
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [response, setResponse] = useState<AskResponse | null>(null);
  const [selectedCitation, setSelectedCitation] = useState<CitationItem | null>(
    null
  );

  const runQuery = async (text: string) => {
    const trimmed = text.trim();
    if (!trimmed) return;
    setLoading(true);
    setError(null);
    try {
      const res = await askVideo(apiBase, trimmed, 5);
      setResponse(res);
      setSelectedCitation(res.citations[0] ?? null);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to query episodic memory"
      );
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    void runQuery(query);
  };

  const activeClipUrl = selectedCitation
    ? resolveMediaUrl(apiBase, selectedCitation.clip_url)
    : null;

  return (
    <section className="border border-zinc-800 bg-zinc-900/40">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 px-4 py-2.5">
        <div className="flex items-center gap-2">
          <MagnifyingGlass size={16} className="text-emerald-400" />
          <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-200">
            Tier 3 Ask-Your-Video Episodic Memory
          </h2>
        </div>
        {response?.visual_reinspection_used && (
          <span className="inline-flex items-center gap-1.5 rounded border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 font-mono text-[11px] text-emerald-300">
            <Eye size={13} />
            VLM VISUAL RE-INSPECTION USED
          </span>
        )}
      </div>

      <div className="grid grid-cols-1 gap-6 p-4 lg:grid-cols-12">
        <div className="space-y-4 lg:col-span-7">
          <form onSubmit={handleSubmit} className="space-y-2">
            <label
              htmlFor="ask-video-input"
              className="block text-xs font-medium text-zinc-300"
            >
              Query indexed video history in natural language
            </label>
            <div className="flex gap-2">
              <input
                id="ask-video-input"
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="e.g., What color was the unattended backpack in Zone B?"
                className="flex-1 rounded-md border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 placeholder:text-zinc-500 outline-none focus:border-emerald-500"
              />
              <button
                type="submit"
                disabled={loading || !query.trim()}
                className="rounded-md bg-emerald-600 px-4 py-2 text-xs font-semibold text-zinc-950 transition-colors hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-50 active:scale-[0.98]"
              >
                {loading ? "Searching..." : "Ask Memory"}
              </button>
            </div>
            <div className="flex flex-wrap gap-1.5 pt-1">
              {SAMPLE_QUERIES.map((sample) => (
                <button
                  key={sample}
                  type="button"
                  onClick={() => {
                    setQuery(sample);
                    void runQuery(sample);
                  }}
                  className="rounded border border-zinc-800 bg-zinc-950 px-2 py-1 text-[11px] text-zinc-400 transition-colors hover:border-zinc-700 hover:text-zinc-200"
                >
                  {sample}
                </button>
              ))}
            </div>
          </form>

          {error && (
            <div className="flex items-center gap-2 rounded border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
              <WarningCircle size={15} />
              <span>{error}</span>
            </div>
          )}

          {loading ? (
            <div className="space-y-2">
              <div className="h-14 animate-pulse rounded bg-zinc-900" />
              <div className="h-24 animate-pulse rounded bg-zinc-900" />
            </div>
          ) : response ? (
            <div className="space-y-3">
              <div className="rounded border border-zinc-800 bg-zinc-950 p-3">
                <div className="mb-1 flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                    Grounded Answer
                  </span>
                  {Object.keys(response.applied_filters).length > 0 && (
                    <span className="font-mono text-[10px] text-zinc-500">
                      filters: {JSON.stringify(response.applied_filters)}
                    </span>
                  )}
                </div>
                <p className="text-sm leading-relaxed text-zinc-100">
                  {response.answer}
                </p>
              </div>

              {response.citations.length > 0 && (
                <div className="divide-y divide-zinc-800 border border-zinc-800 bg-zinc-950">
                  {response.citations.map((cit) => {
                    const isSelected =
                      selectedCitation?.event_id === cit.event_id;
                    return (
                      <button
                        key={cit.event_id}
                        type="button"
                        onClick={() => setSelectedCitation(cit)}
                        className={`flex w-full items-center justify-between gap-3 px-3 py-2 text-left transition-colors ${
                          isSelected
                            ? "bg-emerald-500/10"
                            : "hover:bg-zinc-900/70"
                        }`}
                      >
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
                            <span className="font-semibold text-emerald-400">
                              {cit.event_id}
                            </span>
                            <span className="text-zinc-400">
                              {cit.zone_id || "scene"}
                            </span>
                            <span className="text-zinc-500">
                              {cit.verdict}
                            </span>
                            <span className="tabular-nums text-zinc-500">
                              score={cit.score.toFixed(3)}
                            </span>
                          </div>
                          <p className="truncate text-xs text-zinc-300">
                            {cit.summary}
                          </p>
                        </div>
                        <PlayCircle
                          size={18}
                          className={
                            isSelected ? "text-emerald-400" : "text-zinc-500"
                          }
                        />
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          ) : (
            <div className="rounded border border-dashed border-zinc-800 px-4 py-6 text-center text-xs text-zinc-500">
              Run a demo burst or wait for incidents, then query episodic memory
              to inspect timestamped clip citations.
            </div>
          )}
        </div>

        <div className="lg:col-span-5">
          <div className="flex h-full flex-col border border-zinc-800 bg-zinc-950">
            <div className="flex items-center justify-between border-b border-zinc-800 px-3 py-2 font-mono text-[11px] text-zinc-400">
              <span>CITED CLIP PLAYER</span>
              {selectedCitation && (
                <span className="truncate text-emerald-400">
                  {selectedCitation.event_id}
                </span>
              )}
            </div>
            <div className="flex flex-1 items-center justify-center p-3">
              {activeClipUrl ? (
                <video
                  key={activeClipUrl}
                  controls
                  autoPlay
                  muted
                  src={activeClipUrl}
                  className="aspect-video w-full border border-zinc-800 bg-zinc-950"
                />
              ) : (
                <p className="py-12 text-center font-mono text-xs text-zinc-500">
                  Select a citation to play its MP4 evidence clip.
                </p>
              )}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
