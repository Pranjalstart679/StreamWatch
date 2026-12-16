# StreamWatch

Event-Gated Multimodal Video Investigator and Episodic Video Memory.

Running a Vision-Language Model (VLM) on every video frame is slow and expensive, while standalone object detectors generate high false-alarm rates and lack semantic reasoning. **StreamWatch** solves this with a four-tier architecture that gates VLM invocations behind deterministic edge perception, verifies candidate events with a tool-using LangGraph investigator, indexes verified episodes into hybrid multimodal memory, and streams telemetry to a Next.js operator console.

---

## System Architecture

```text
Live Video / MP4 / Synthetic Scene
              |
              v
+-------------------------------------------------------------------+
| TIER 1: Fast Edge Perception & Event Gate (edge/)                 |
|  - YOLOv8 ONNX Runtime (CUDA / CPU) + MockDetector for offline CI |
|  - ByteTrack Two-Stage Multi-Object Tracker                       |
|  - Thread-Safe Rolling VideoRingBuffer (60s frames + kinematics)  |
|  - Spatio-Temporal TriggerEngine (Zone Intrusion, Unattended      |
|    Object, Fall Anomaly, Near-Miss TTC) + Cooldown Deduplicator   |
+-------------------------------------------------------------------+
              | CandidateEvent (only on anomaly trigger)
              v
+-------------------------------------------------------------------+
| TIER 2: LangGraph Tool-Using Investigator (agent/)                |
|  - Bounded StateGraph: triage -> call_tools (max 4) -> verdict    |
|  - 5 Tools: sample_key_frames, zoom_crop_track, rewind_context,   |
|    get_track_kinematics, check_site_policy                        |
|  - VLM Backends: Gemini 2.5 Flash | Ollama Qwen2.5-VL | MockVLM   |
+-------------------------------------------------------------------+
              | InvestigatedIncident (Pydantic v2)
              +----------------------------+
              v                            v
+-------------------------------+  +--------------------------------+
| TIER 3: Episodic Memory       |  | TIER 4: FastAPI + Next.js UI   |
|  - ClipStore (MP4 + JPEG)     |  |  - WS /ws/stream live canvas   |
|  - SQLite (events + traces)   |  |  - Expandable tool-call trace  |
|  - Embedded Qdrant + BGE/Hash |  |  - Ask-Your-Video chat + clips |
|  - Ask-Your-Video + VLM check |  |  - Runtime Colab GPU endpoint  |
+-------------------------------+  +--------------------------------+
```

---

## Repository Layout

```text
StreamWatch/
├── configs/
│   ├── zones.yaml                 # Polygon ROIs, trigger thresholds, cooldowns
│   └── site_policies.json         # Authorized zone schedules for check_site_policy
├── edge/                          # Tier 1: ONNX export, detector, ByteTrack, RingBuffer, triggers
├── agent/                         # Tier 2: Schemas, 5 investigator tools, VLM adapters, LangGraph
├── memory/                        # Tier 3: ClipStore, SQLite metadata, Qdrant index, Ask-Your-Video
├── backend/                       # Tier 4: FastAPI REST + WebSocket runtime
├── frontend/                      # Tier 4: Next.js 14 + TypeScript + Tailwind Operator Console
├── eval/                          # Reproducible benchmarks (edge, gating, memory)
├── notebooks/
│   └── StreamWatch_Colab_GPU.ipynb
├── scripts/
│   └── colab_sync.py
├── tests/
│   ├── unit/                      # test_edge.py, test_agent.py, test_memory.py, test_backend.py
│   └── e2e/                       # test_full_pipeline.py
├── Dockerfile.backend
├── Dockerfile.frontend
└── docker-compose.yml
```

---

## Quickstart (Local CPU Development & Offline Testing)

All unit and end-to-end tests run offline at zero API/GPU cost using `MockVLM`, `HashingTextEmbedder`, embedded Qdrant, and local SQLite.

### 1. Python Backend & Test Suite

```powershell
uv venv .venv
uv pip install -e ".[dev]"
uv pip install langgraph langchain-core qdrant-client httpx "fastapi>=0.111.0" "uvicorn[standard]>=0.30.0" "websockets>=12.0"
.venv\Scripts\pytest.exe -v
```

Start the FastAPI backend:

```powershell
.venv\Scripts\uvicorn.exe backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### 2. Next.js Operator Console

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000`. Click **Run Demo Burst** in the header to trigger synthetic Tier 1 events, run Tier 2 LangGraph investigations, index episodes into Tier 3 Qdrant/SQLite, and query them in **Ask-Your-Video**.

### 3. Docker Compose (Full Stack)

```powershell
docker-compose up --build
```

---

## Google Colab GPU Workflow (Zero Laptop GPU Load)

To run YOLOv8n FP32 / CUDA FP16 / QDQ INT8 ONNX exports, `CUDAExecutionProvider` benchmarks, and CUDA-accelerated `BAAI/bge-small-en-v1.5` embeddings on Google Colab:

1. Open [notebooks/StreamWatch_Colab_GPU.ipynb](notebooks/StreamWatch_Colab_GPU.ipynb) in Google Colab and select **Runtime -> Change runtime type -> T4 GPU**.
2. Run the notebook cells to install `.[colab-gpu,agent,memory,backend,dev]`, execute `pytest -v`, export ONNX variants via `python -m edge.export_onnx`, and run `python -m eval.benchmark_edge --frames 500`.
3. Optionally run the final notebook cell to expose the Colab GPU FastAPI backend via a `cloudflared` tunnel URL and paste that URL into the **Endpoint** button in the local Next.js Operator Console.

---

## Measured Benchmark Results

### Event-Gating & False-Alarm Reduction (`eval/benchmark_gating.py`)

Evaluated across 24 labeled 15-second clips (360s total video at 10 FPS; 12 true anomalies and 12 benign confounders including authorized patrol/delivery windows and accompanied bags):

| System | VLM Calls | Precision | Recall | F1 | False-Alarm Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline A (Naive 1-FPS VLM) | 360 | - | - | - | - |
| Baseline B (Tier 1 Rules Only) | 0 | 0.6000 | 1.0000 | 0.7500 | 0.6667 |
| StreamWatch (Tier 1 + Tier 2) | 92 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |

- **VLM Call Reduction vs. 1-FPS Baseline:** `74.44%` (92 vs. 360 calls)
- **False-Alarm Rate Reduction vs. Tier 1 Rules Only:** `100.00%`
- **Investigation Latency (MockVLM + Tools):** `p50 = 14.28 ms`, `p95 = 21.76 ms`

### Episodic Memory Retrieval (`eval/benchmark_memory.py`)

Evaluated across 25 natural-language queries over a 20-episode multi-zone, multi-verdict corpus (including 5 fine-grained visual color queries triggering VLM keyframe re-inspection):

| Metric | Score |
| --- | ---: |
| Recall@1 | 1.0000 |
| Recall@3 | 1.0000 |
| Recall@5 | 1.0000 |
| Grounded Citation Accuracy | 1.0000 |
| Visual Re-Inspection Accuracy | 1.0000 |

### Edge Inference Benchmark (`eval/benchmark_edge.py`)

Run on a CUDA-enabled Colab GPU runtime after exporting ONNX variants:

```bash
python -m edge.export_onnx --weights yolov8n.pt --output-dir models
python -m eval.benchmark_edge --weights yolov8n.pt --models-dir models --output-dir eval/results --frames 500
```

Outputs are saved to `eval/results/edge_benchmark.json` and `eval/results/edge_benchmark.md`.

---

## API Reference

| Method & Path | Description |
| --- | --- |
| `GET /api/health` | Service health check |
| `WS /ws/stream` | Live annotated JPEG frames + JSON telemetry |
| `POST /api/stream/source` | Switch stream mode (`synthetic`, `paused`, `reset`) |
| `GET /api/metrics` | Runtime telemetry and saved benchmark summaries |
| `GET /api/incidents` | Filterable list of investigated incidents and tool traces |
| `GET /api/incidents/{event_id}` | Detailed incident report, artifacts, and tool-call trace |
| `POST /api/incidents/simulate` | Trigger a synthetic burst through Tiers 1 -> 2 -> 3 |
| `GET /api/clips/{filename}` | Serve saved MP4 evidence clip |
| `GET /api/artifacts/{filename}` | Serve saved JPEG keyframe or zoom crop |
| `POST /api/ask` | Natural-language Ask-Your-Video query with clip citations |
