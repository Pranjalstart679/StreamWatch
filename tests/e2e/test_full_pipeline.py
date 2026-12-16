"""End-to-end offline pipeline test: Tier 1 -> Tier 2 -> Tier 3 Ask-Your-Video."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from agent.investigator_graph import InvestigatorAgent
from agent.schemas import CandidateEvent, TriggerType
from agent.tools import InvestigatorToolbox
from agent.vlm_client import MockVLM
from agent.worker import InvestigationWorker
from edge.pipeline import EdgePipeline, SyntheticSceneSource
from edge.ring_buffer import VideoRingBuffer
from edge.tracker import ByteTracker
from edge.triggers import TriggerEngine
from memory.ask_agent import EpisodicMemoryService
from memory.clip_store import ClipStore
from memory.metadata_db import IncidentMetadataDB
from memory.vector_index import EpisodicVectorIndex


@pytest.mark.asyncio
async def test_full_end_to_end_pipeline(tmp_path: Path) -> None:
    scene = SyntheticSceneSource(fps=10.0, duration_sec=16.0)
    ring_buffer = VideoRingBuffer(max_duration_sec=60.0, buffer_fps=5.0, store_all_frames=True)
    pipeline = EdgePipeline(
        detector=scene.make_detector(),
        tracker=ByteTracker(),
        ring_buffer=ring_buffer,
        trigger_engine=TriggerEngine.from_yaml("configs/zones.yaml"),
    )

    queue: asyncio.Queue[CandidateEvent] = asyncio.Queue()
    edge_summary = await pipeline.run_source(iter(scene), event_queue=queue)
    assert edge_summary["events_emitted"] >= 3

    clip_store = ClipStore(base_dir=tmp_path / "data")
    toolbox = InvestigatorToolbox(ring_buffer=ring_buffer, clip_store=clip_store)
    agent = InvestigatorAgent(toolbox=toolbox, vlm_client=MockVLM(), max_steps=4)

    db = IncidentMetadataDB(tmp_path / "data" / "streamwatch.db")
    vec = EpisodicVectorIndex(qdrant_path=tmp_path / "data" / "qdrant")
    memory_service = EpisodicMemoryService(metadata_db=db, vector_index=vec)

    try:
        worker = InvestigationWorker(
            agent=agent,
            queue=queue,
            on_incident=memory_service.index_incident,
        )
        investigated = await worker.drain()
        assert len(investigated) >= 3
        assert db.count_incidents() == len(investigated)

        triggers_seen = {inc.event.trigger_type for inc in investigated}
        assert TriggerType.ZONE_INTRUSION in triggers_seen
        assert TriggerType.UNATTENDED_OBJECT in triggers_seen
        assert TriggerType.FALL_ANOMALY in triggers_seen

        # Query Ask-Your-Video for the unattended backpack episode.
        ask_resp = memory_service.ask("Show unattended backpack in zone b lobby")
        assert ask_resp.citations
        top_cit = ask_resp.citations[0]
        assert "backpack" in top_cit.summary.lower() or top_cit.zone_id == "zone_b_lobby"
        assert top_cit.clip_path is not None
        assert Path(top_cit.clip_path).exists()

        # Query Ask-Your-Video for the fall anomaly episode.
        fall_resp = memory_service.ask("Was there a critical fall or collapse?")
        assert fall_resp.citations
        assert any(
            "collapse" in c.summary.lower() or "fall" in c.summary.lower()
            for c in fall_resp.citations
        )
    finally:
        memory_service.close()
