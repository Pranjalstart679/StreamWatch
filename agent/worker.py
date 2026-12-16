"""Async queue consumer running Tier 2 investigations without blocking Tier 1."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from agent.investigator_graph import InvestigatorAgent
from agent.schemas import CandidateEvent, InvestigatedIncident


class InvestigationWorker:
    """Consumes CandidateEvents from an asyncio.Queue and runs InvestigatorAgent."""

    def __init__(
        self,
        agent: InvestigatorAgent,
        queue: asyncio.Queue[CandidateEvent],
        on_incident: Callable[[InvestigatedIncident], None] | None = None,
    ) -> None:
        self.agent = agent
        self.queue = queue
        self.on_incident = on_incident
        self.completed: list[InvestigatedIncident] = []

    async def process_one(self, event: CandidateEvent) -> InvestigatedIncident:
        """Investigate one event in a worker thread and invoke optional callback."""
        incident = await asyncio.to_thread(self.agent.investigate, event)
        self.completed.append(incident)
        if self.on_incident is not None:
            self.on_incident(incident)
        return incident

    async def drain(self) -> list[InvestigatedIncident]:
        """Process all currently queued CandidateEvents until the queue is empty."""
        results: list[InvestigatedIncident] = []
        while not self.queue.empty():
            event = await self.queue.get()
            try:
                results.append(await self.process_one(event))
            finally:
                self.queue.task_done()
        return results
