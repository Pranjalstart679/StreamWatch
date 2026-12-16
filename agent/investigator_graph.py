"""LangGraph cyclic StateGraph for bounded Tier 2 event investigation."""

from __future__ import annotations

import time
from typing import Any, Literal, TypedDict

from langgraph.graph import END, StateGraph

from agent.schemas import (
    CandidateEvent,
    EvidenceArtifact,
    IncidentReport,
    InvestigatedIncident,
    Severity,
    ToolStep,
    VLMToolCall,
    Verdict,
)
from agent.tools import InvestigatorToolbox
from agent.vlm_client import BaseVLMClient


class InvestigatorGraphState(TypedDict):
    """State passed between LangGraph nodes during event investigation."""

    event: CandidateEvent
    tool_steps: list[ToolStep]
    tool_results: list[dict[str, Any]]
    evidence_artifacts: list[EvidenceArtifact]
    pending_tool_calls: list[VLMToolCall]
    step_count: int
    max_steps: int
    report: IncidentReport | None


class InvestigatorAgent:
    """Runs bounded multi-step tool investigation using a LangGraph StateGraph."""

    def __init__(
        self,
        toolbox: InvestigatorToolbox,
        vlm_client: BaseVLMClient,
        max_steps: int = 4,
    ) -> None:
        self.toolbox = toolbox
        self.vlm_client = vlm_client
        self.max_steps = max_steps
        self.graph = self._build_graph()

    def _triage_node(self, state: InvestigatorGraphState) -> dict[str, Any]:
        remaining = max(0, state["max_steps"] - state["step_count"])
        image_paths = [a.file_path for a in state["evidence_artifacts"]]
        decision = self.vlm_client.decide_next_step(
            event=state["event"],
            tool_steps=state["tool_steps"],
            tool_results=state["tool_results"],
            image_paths=image_paths,
            remaining_steps=remaining,
        )
        if decision.action == "call_tools" and decision.tool_calls and remaining > 0:
            return {
                "pending_tool_calls": decision.tool_calls[:remaining],
                "report": state["report"],
            }
        return {
            "pending_tool_calls": [],
            "report": decision.report,
        }

    def _call_tools_node(self, state: InvestigatorGraphState) -> dict[str, Any]:
        steps = list(state["tool_steps"])
        results = list(state["tool_results"])
        artifacts = list(state["evidence_artifacts"])
        step_count = state["step_count"]

        for call in state["pending_tool_calls"]:
            if step_count >= state["max_steps"]:
                break
            step, res, new_arts = self.toolbox.execute_tool(
                tool_name=call.tool_name,
                arguments=call.arguments,
                step_index=step_count,
            )
            steps.append(step)
            results.append(res)
            artifacts.extend(new_arts)
            step_count += 1

        return {
            "tool_steps": steps,
            "tool_results": results,
            "evidence_artifacts": artifacts,
            "pending_tool_calls": [],
            "step_count": step_count,
        }

    def _finalize_verdict_node(self, state: InvestigatorGraphState) -> dict[str, Any]:
        if state["report"] is not None:
            return {}
        event = state["event"]
        fallback = IncidentReport(
            event_id=event.event_id,
            verdict=Verdict.WATCH,
            severity=Severity.MEDIUM,
            confidence=0.6,
            summary=f"{event.trigger_reason}. Step budget reached before final VLM verdict.",
            evidence_reasoning=(
                f"Executed {len(state['tool_steps'])} tool steps; defaulting to WATCH."
            ),
            recommended_action="Manual operator review recommended.",
            tags=[t for t in [event.zone_id, event.trigger_type.value] if t],
        )
        return {"report": fallback}

    @staticmethod
    def _route_after_triage(
        state: InvestigatorGraphState,
    ) -> Literal["call_tools", "finalize_verdict"]:
        if state["pending_tool_calls"] and state["step_count"] < state["max_steps"]:
            return "call_tools"
        return "finalize_verdict"

    def _build_graph(self) -> Any:
        builder = StateGraph(InvestigatorGraphState)
        builder.add_node("triage", self._triage_node)
        builder.add_node("call_tools", self._call_tools_node)
        builder.add_node("finalize_verdict", self._finalize_verdict_node)

        builder.set_entry_point("triage")
        builder.add_conditional_edges(
            "triage",
            self._route_after_triage,
            {
                "call_tools": "call_tools",
                "finalize_verdict": "finalize_verdict",
            },
        )
        builder.add_edge("call_tools", "triage")
        builder.add_edge("finalize_verdict", END)
        return builder.compile()

    def investigate(
        self, event: CandidateEvent, export_clip: bool = True
    ) -> InvestigatedIncident:
        """Run the full bounded LangGraph investigation for one CandidateEvent."""
        t0 = time.perf_counter()
        self.toolbox.register_event(event)

        initial_state: InvestigatorGraphState = {
            "event": event,
            "tool_steps": [],
            "tool_results": [],
            "evidence_artifacts": [],
            "pending_tool_calls": [],
            "step_count": 0,
            "max_steps": self.max_steps,
            "report": None,
        }
        final_state = self.graph.invoke(initial_state)

        clip_path: str | None = None
        if export_clip:
            exported = self.toolbox.clip_store.export_event_clip(
                event_id=event.event_id,
                ring_buffer=self.toolbox.ring_buffer,
                trigger_ts=event.timestamp,
            )
            if exported is not None:
                clip_path = str(exported)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return InvestigatedIncident(
            event=event,
            report=final_state["report"],
            tool_steps=final_state["tool_steps"],
            artifacts=final_state["evidence_artifacts"],
            clip_path=clip_path,
            investigation_latency_ms=latency_ms,
            vlm_provider=self.vlm_client.provider_name,
        )
