"use client";

import { useCallback, useEffect, useState } from "react";
import { AskVideoChat } from "@/components/AskVideoChat";
import { IncidentFeed } from "@/components/IncidentFeed";
import { LiveFeed } from "@/components/LiveFeed";
import { MetricsBar } from "@/components/MetricsBar";
import {
  DEFAULT_API_BASE,
  fetchIncidents,
  fetchMetrics,
  getStoredApiBase,
  setStoredApiBase,
  simulateBurst,
} from "@/lib/api";
import type { IncidentItem, TelemetryMetrics } from "@/lib/types";

export default function ConsolePage() {
  const [apiBase, setApiBase] = useState<string>(DEFAULT_API_BASE);
  const [telemetry, setTelemetry] = useState<TelemetryMetrics | null>(null);
  const [wsStatus, setWsStatus] = useState<
    "connecting" | "connected" | "disconnected"
  >("connecting");
  const [incidents, setIncidents] = useState<IncidentItem[]>([]);
  const [loadingIncidents, setLoadingIncidents] = useState(true);
  const [incidentsError, setIncidentsError] = useState<string | null>(null);
  const [verdictFilter, setVerdictFilter] = useState<string>("ALL");
  const [simulating, setSimulating] = useState(false);

  useEffect(() => {
    setApiBase(getStoredApiBase());
  }, []);

  const refreshData = useCallback(async () => {
    setLoadingIncidents(true);
    setIncidentsError(null);
    try {
      const [incRes, metRes] = await Promise.all([
        fetchIncidents(apiBase, { verdict: verdictFilter }),
        fetchMetrics(apiBase),
      ]);
      setIncidents(incRes.incidents);
      setTelemetry(metRes.telemetry);
    } catch (err) {
      setIncidentsError(
        err instanceof Error ? err.message : "Failed to load incidents"
      );
    } finally {
      setLoadingIncidents(false);
    }
  }, [apiBase, verdictFilter]);

  useEffect(() => {
    void refreshData();
  }, [refreshData]);

  const handleApiBaseChange = (nextUrl: string) => {
    const saved = setStoredApiBase(nextUrl);
    setApiBase(saved);
  };

  const handleSimulateBurst = async () => {
    setSimulating(true);
    setIncidentsError(null);
    try {
      const res = await simulateBurst(apiBase);
      setTelemetry(res.telemetry);
      await refreshData();
    } catch (err) {
      setIncidentsError(
        err instanceof Error ? err.message : "Simulation burst failed"
      );
    } finally {
      setSimulating(false);
    }
  };

  return (
    <div className="flex min-h-[100dvh] flex-col bg-zinc-950 text-zinc-100">
      <MetricsBar
        apiBase={apiBase}
        onApiBaseChange={handleApiBaseChange}
        telemetry={telemetry}
        wsStatus={wsStatus}
        simulating={simulating}
        onSimulateBurst={() => void handleSimulateBurst()}
      />

      <main className="mx-auto w-full max-w-[1440px] flex-1 space-y-6 px-4 py-5 sm:px-6">
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="lg:col-span-7">
            <LiveFeed
              apiBase={apiBase}
              onTelemetryUpdate={setTelemetry}
              onWsStatusChange={setWsStatus}
              onNewIncidentDetected={() => void refreshData()}
            />
          </div>
          <div className="lg:col-span-5">
            <IncidentFeed
              apiBase={apiBase}
              incidents={incidents}
              loading={loadingIncidents}
              error={incidentsError}
              verdictFilter={verdictFilter}
              onVerdictFilterChange={setVerdictFilter}
              onSimulateBurst={() => void handleSimulateBurst()}
            />
          </div>
        </div>

        <AskVideoChat apiBase={apiBase} />
      </main>
    </div>
  );
}
