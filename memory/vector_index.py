"""Embedded Qdrant hybrid vector index with local text embedders."""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    Range,
    VectorParams,
)

from agent.schemas import InvestigatedIncident

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class BaseEmbedder(ABC):
    """Abstract dense text embedder returning L2-normalized vectors."""

    dim: int

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """Encode a single text string into a normalized float vector."""


class HashingTextEmbedder(BaseEmbedder):
    """Deterministic zero-dependency n-gram hashing embedder for fast offline tests."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec.tolist()

        features = list(tokens) + [
            f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)
        ]
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = float(np.linalg.norm(vec))
        if norm > 1e-9:
            vec /= norm
        return vec.tolist()


class SentenceTransformerEmbedder(BaseEmbedder):
    """Local HuggingFace sentence-transformers embedder (e.g., BAAI/bge-small-en-v1.5)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: str | None = None,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def embed(self, text: str) -> list[float]:
        vec = self.model.encode(text, normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float32).tolist()


@dataclass
class EpisodeHit:
    """Single retrieved episodic memory match."""

    event_id: str
    score: float
    payload: dict[str, Any]


def build_episode_document(incident: InvestigatedIncident) -> str:
    """Construct rich searchable text document for an investigated incident."""
    ev = incident.event
    rep = incident.report
    parts = [
        f"trigger={ev.trigger_type.value}",
        f"zone={ev.zone_id or 'unknown'}",
        f"verdict={rep.verdict.value}",
        f"severity={rep.severity.value}",
        f"classes={' '.join(ev.detected_classes)}",
        f"tags={' '.join(rep.tags)}",
        rep.summary,
        rep.evidence_reasoning,
        ev.trigger_reason,
    ]
    return " | ".join(p for p in parts if p)


class EpisodicVectorIndex:
    """Embedded Qdrant vector + metadata index with hybrid lexical reranking."""

    def __init__(
        self,
        qdrant_path: str | Path = "data/qdrant",
        collection_name: str = "streamwatch_episodes",
        embedder: BaseEmbedder | None = None,
    ) -> None:
        self.embedder = embedder or HashingTextEmbedder()
        self.collection_name = collection_name

        if str(qdrant_path) == ":memory:":
            self.client = QdrantClient(location=":memory:")
        else:
            path_obj = Path(qdrant_path)
            path_obj.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(path_obj))

        self._ensure_collection()

    def _ensure_collection(self) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedder.dim,
                    distance=Distance.COSINE,
                ),
            )

    @staticmethod
    def _point_id(event_id: str) -> str:
        return str(uuid5(NAMESPACE_URL, event_id))

    def upsert_incident(self, incident: InvestigatedIncident) -> None:
        """Embed and upsert an InvestigatedIncident into Qdrant."""
        ev = incident.event
        rep = incident.report
        doc_text = build_episode_document(incident)
        vector = self.embedder.embed(doc_text)
        keyframe_paths = [
            a.file_path
            for a in incident.artifacts
            if a.kind in {"zoom_crop", "keyframe", "rewind_frame"}
        ]
        payload = {
            "event_id": ev.event_id,
            "trigger_type": ev.trigger_type.value,
            "timestamp": ev.timestamp,
            "timestamp_iso": ev.timestamp_iso,
            "zone_id": ev.zone_id,
            "verdict": rep.verdict.value,
            "severity": rep.severity.value,
            "summary": rep.summary,
            "evidence_reasoning": rep.evidence_reasoning,
            "detected_classes": ev.detected_classes,
            "tags": rep.tags,
            "clip_path": incident.clip_path,
            "keyframe_paths": keyframe_paths,
            "document_text": doc_text,
        }
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                PointStruct(
                    id=self._point_id(ev.event_id),
                    vector=vector,
                    payload=payload,
                )
            ],
        )

    @staticmethod
    def _build_filter(
        zone_id: str | None = None,
        verdict: str | None = None,
        severity: str | None = None,
        start_ts: float | None = None,
        end_ts: float | None = None,
    ) -> Filter | None:
        must: list[FieldCondition] = []
        if zone_id is not None:
            must.append(FieldCondition(key="zone_id", match=MatchValue(value=zone_id)))
        if verdict is not None:
            must.append(FieldCondition(key="verdict", match=MatchValue(value=verdict)))
        if severity is not None:
            must.append(FieldCondition(key="severity", match=MatchValue(value=severity)))
        if start_ts is not None or end_ts is not None:
            must.append(
                FieldCondition(
                    key="timestamp",
                    range=Range(gte=start_ts, lte=end_ts),
                )
            )
        return Filter(must=must) if must else None

    def search(
        self,
        query: str,
        top_k: int = 5,
        zone_id: str | None = None,
        verdict: str | None = None,
        severity: str | None = None,
        start_ts: float | None = None,
        end_ts: float | None = None,
    ) -> list[EpisodeHit]:
        """Hybrid vector + payload filter search with lexical overlap boost."""
        query_vec = self.embedder.embed(query)
        q_filter = self._build_filter(
            zone_id=zone_id,
            verdict=verdict,
            severity=severity,
            start_ts=start_ts,
            end_ts=end_ts,
        )
        fetch_k = max(top_k * 2, 10)
        if hasattr(self.client, "query_points"):
            resp = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vec,
                query_filter=q_filter,
                limit=fetch_k,
                with_payload=True,
            )
            raw_points = resp.points
        else:  # pragma: no cover
            raw_points = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vec,
                query_filter=q_filter,
                limit=fetch_k,
                with_payload=True,
            )

        query_tokens = set(_TOKEN_RE.findall(query.lower()))
        hits: list[EpisodeHit] = []
        for pt in raw_points:
            payload = dict(pt.payload or {})
            doc_tokens = set(
                _TOKEN_RE.findall(str(payload.get("document_text", "")).lower())
            )
            overlap = (
                len(query_tokens & doc_tokens) / max(len(query_tokens), 1)
                if query_tokens
                else 0.0
            )
            hybrid_score = float(pt.score) + 0.25 * overlap
            hits.append(
                EpisodeHit(
                    event_id=str(payload.get("event_id", "")),
                    score=round(hybrid_score, 4),
                    payload=payload,
                )
            )

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]

    def close(self) -> None:
        """Close the Qdrant client cleanly to release local file locks."""
        self.client.close()
