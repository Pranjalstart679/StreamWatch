"""SQLite persistence for investigated incidents and auditable tool traces."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from agent.schemas import (
    CandidateEvent,
    EvidenceArtifact,
    IncidentReport,
    InvestigatedIncident,
    ToolStep,
)


class IncidentMetadataDB:
    """Local SQLite store for incidents, verdicts, clip paths, and tool traces."""

    def __init__(self, db_path: str | Path = "data/streamwatch.db") -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    event_id TEXT PRIMARY KEY,
                    trigger_type TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    timestamp_iso TEXT NOT NULL,
                    zone_id TEXT,
                    verdict TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    summary TEXT NOT NULL,
                    clip_path TEXT,
                    vlm_provider TEXT NOT NULL,
                    investigation_latency_ms REAL NOT NULL,
                    event_json TEXT NOT NULL,
                    report_json TEXT NOT NULL,
                    artifacts_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tool_traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL,
                    step_index INTEGER NOT NULL,
                    tool_name TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    result_summary TEXT NOT NULL,
                    artifacts_json TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    FOREIGN KEY (event_id) REFERENCES incidents (event_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_incidents_ts ON incidents (timestamp);
                CREATE INDEX IF NOT EXISTS idx_incidents_zone ON incidents (zone_id);
                CREATE INDEX IF NOT EXISTS idx_incidents_verdict ON incidents (verdict);
                """
            )

    def save_incident(self, incident: InvestigatedIncident) -> None:
        """Upsert an InvestigatedIncident and its ordered ToolSteps."""
        ev = incident.event
        rep = incident.report
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO incidents (
                    event_id, trigger_type, timestamp, timestamp_iso, zone_id,
                    verdict, severity, confidence, summary, clip_path,
                    vlm_provider, investigation_latency_ms, event_json,
                    report_json, artifacts_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_id) DO UPDATE SET
                    verdict = excluded.verdict,
                    severity = excluded.severity,
                    confidence = excluded.confidence,
                    summary = excluded.summary,
                    clip_path = excluded.clip_path,
                    vlm_provider = excluded.vlm_provider,
                    investigation_latency_ms = excluded.investigation_latency_ms,
                    report_json = excluded.report_json,
                    artifacts_json = excluded.artifacts_json
                """,
                (
                    ev.event_id,
                    ev.trigger_type.value,
                    ev.timestamp,
                    ev.timestamp_iso,
                    ev.zone_id,
                    rep.verdict.value,
                    rep.severity.value,
                    rep.confidence,
                    rep.summary,
                    incident.clip_path,
                    incident.vlm_provider,
                    incident.investigation_latency_ms,
                    ev.model_dump_json(),
                    rep.model_dump_json(),
                    json.dumps([a.model_dump() for a in incident.artifacts]),
                ),
            )
            self._conn.execute(
                "DELETE FROM tool_traces WHERE event_id = ?", (ev.event_id,)
            )
            for step in incident.tool_steps:
                self._conn.execute(
                    """
                    INSERT INTO tool_traces (
                        event_id, step_index, tool_name, arguments_json,
                        result_summary, artifacts_json, latency_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ev.event_id,
                        step.step_index,
                        step.tool_name,
                        json.dumps(step.arguments),
                        step.result_summary,
                        json.dumps(step.artifacts_created),
                        step.latency_ms,
                    ),
                )

    def _row_to_incident(self, row: sqlite3.Row) -> InvestigatedIncident:
        event_id = row["event_id"]
        trace_rows = self._conn.execute(
            "SELECT * FROM tool_traces WHERE event_id = ? ORDER BY step_index ASC",
            (event_id,),
        ).fetchall()
        tool_steps = [
            ToolStep(
                step_index=tr["step_index"],
                tool_name=tr["tool_name"],
                arguments=json.loads(tr["arguments_json"]),
                result_summary=tr["result_summary"],
                artifacts_created=json.loads(tr["artifacts_json"]),
                latency_ms=tr["latency_ms"],
            )
            for tr in trace_rows
        ]
        return InvestigatedIncident(
            event=CandidateEvent.model_validate_json(row["event_json"]),
            report=IncidentReport.model_validate_json(row["report_json"]),
            tool_steps=tool_steps,
            artifacts=[
                EvidenceArtifact.model_validate(a)
                for a in json.loads(row["artifacts_json"])
            ],
            clip_path=row["clip_path"],
            investigation_latency_ms=row["investigation_latency_ms"],
            vlm_provider=row["vlm_provider"],
        )

    def get_incident(self, event_id: str) -> InvestigatedIncident | None:
        """Retrieve a single InvestigatedIncident by event_id."""
        row = self._conn.execute(
            "SELECT * FROM incidents WHERE event_id = ?", (event_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_incident(row)

    def list_incidents(
        self,
        zone_id: str | None = None,
        verdict: str | None = None,
        severity: str | None = None,
        start_ts: float | None = None,
        end_ts: float | None = None,
        limit: int = 100,
    ) -> list[InvestigatedIncident]:
        """Query incidents with optional metadata filters ordered newest first."""
        clauses: list[str] = []
        params: list[Any] = []
        if zone_id is not None:
            clauses.append("zone_id = ?")
            params.append(zone_id)
        if verdict is not None:
            clauses.append("verdict = ?")
            params.append(verdict)
        if severity is not None:
            clauses.append("severity = ?")
            params.append(severity)
        if start_ts is not None:
            clauses.append("timestamp >= ?")
            params.append(start_ts)
        if end_ts is not None:
            clauses.append("timestamp <= ?")
            params.append(end_ts)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM incidents {where} ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_incident(r) for r in rows]

    def count_incidents(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM incidents").fetchone()
        return int(row["cnt"]) if row is not None else 0

    def close(self) -> None:
        self._conn.close()
