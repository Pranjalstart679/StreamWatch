"""Unit and integration tests for Tier 4 FastAPI backend routes and WebSocket stream."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import create_app


def test_backend_rest_and_websocket(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path / "data", autostart=False)
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        # Simulate a synthetic burst to populate incidents, clips, and Qdrant index.
        sim_resp = client.post(
            "/api/incidents/simulate", json={"num_frames": 160, "fps": 10.0}
        )
        assert sim_resp.status_code == 200
        sim_data = sim_resp.json()
        assert sim_data["created_count"] >= 3

        list_resp = client.get("/api/incidents")
        assert list_resp.status_code == 200
        incidents = list_resp.json()["incidents"]
        assert len(incidents) >= 3

        first = incidents[0]
        event_id = first["event"]["event_id"]
        detail_resp = client.get(f"/api/incidents/{event_id}")
        assert detail_resp.status_code == 200
        assert detail_resp.json()["event"]["event_id"] == event_id

        # Verify clip & artifact media endpoints + path traversal rejection.
        if first["clip_url"]:
            clip_resp = client.get(first["clip_url"])
            assert clip_resp.status_code == 200
            assert len(clip_resp.content) > 0

        if first["artifact_urls"]:
            art_resp = client.get(first["artifact_urls"][0]["url"])
            assert art_resp.status_code == 200
            assert len(art_resp.content) > 0

        traversal = client.get("/api/clips/..secret.mp4")
        assert traversal.status_code in {400, 404}

        # Verify Ask-Your-Video endpoint.
        ask_resp = client.post(
            "/api/ask",
            json={"query": "Show unattended backpack in zone b lobby", "top_k": 3},
        )
        assert ask_resp.status_code == 200
        ask_data = ask_resp.json()
        assert ask_data["citations"]
        assert ask_data["citations"][0]["clip_url"] is not None

        # Verify telemetry & source switching.
        metrics_resp = client.get("/api/metrics")
        assert metrics_resp.status_code == 200
        assert metrics_resp.json()["telemetry"]["incidents_investigated"] >= 3

        src_resp = client.post("/api/stream/source", json={"mode": "paused"})
        assert src_resp.status_code == 200
        assert src_resp.json()["source_mode"] == "paused"

        # Verify WebSocket stream delivers telemetry_frame JSON with JPEG payload.
        with client.websocket_connect("/ws/stream") as ws:
            packet = ws.receive_json()
            assert packet["type"] == "telemetry_frame"
            assert isinstance(packet["jpeg_base64"], str)
            assert len(packet["jpeg_base64"]) > 100
            assert "telemetry" in packet
