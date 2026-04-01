"""
Memory Store — the heart of Engram.

Wraps ChromaDB to provide persistent, queryable object memory.
Handles storage, semantic search, and deduplication.

Runs embedded (in-process) for edge deployment.
No server needed — just a directory on disk.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np

from engram.core.models import (
    Detection,
    MemoryQuery,
    MemoryQueryResult,
    ObjectMemory,
    Position3D,
)

logger = logging.getLogger(__name__)

# Distance threshold for deduplication — if a new detection is within
# this radius of an existing object with the same label, they merge.
DEDUP_RADIUS_METERS = 0.5


class MemoryStore:
    """
    Persistent object memory backed by ChromaDB.

    Usage:
        store = MemoryStore("/path/to/memory")
        store.store_detection(detection)
        results = store.query("red coffee mug")
    """

    def __init__(
        self,
        persist_dir: str = "./engram_memory",
        collection_name: str = "object_memory",
    ):
        import chromadb

        self._persist_dir = Path(persist_dir)
        self._persist_dir.mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(path=str(self._persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},  # cosine similarity for CLIP vectors
        )

        # In-memory cache of ObjectMemory for fast dedup lookups
        self._objects: dict[str, ObjectMemory] = {}
        self._load_existing()

        logger.info(
            "MemoryStore initialized at %s with %d existing objects.",
            self._persist_dir,
            len(self._objects),
        )

    def _load_existing(self) -> None:
        """Load existing objects from ChromaDB into memory cache."""
        if self._collection.count() == 0:
            return

        results = self._collection.get(
            include=["embeddings", "metadatas"],
        )

        for i, obj_id in enumerate(results["ids"]):
            meta = results["metadatas"][i]
            embedding = results["embeddings"][i] if results["embeddings"] is not None and len(results["embeddings"]) > 0 else []
            self._objects[obj_id] = ObjectMemory(
                object_id=obj_id,
                label=meta["label"],
                position=Position3D(
                    x=meta["pos_x"],
                    y=meta["pos_y"],
                    z=meta["pos_z"],
                ),
                confidence=meta["confidence"],
                embedding=list(embedding) if len(embedding) > 0 else [],
                first_seen=meta.get("first_seen", ""),
                last_seen=meta.get("last_seen", ""),
                seen_count=int(meta.get("seen_count", 1)),
                robot_id=meta.get("robot_id", "default"),
            )

    # ------------------------------------------------------------------
    # Storage
    # ------------------------------------------------------------------

    def store_detection(self, detection: Detection) -> ObjectMemory:
        """
        Store a detection in memory with deduplication.

        If an object with the same label exists within DEDUP_RADIUS_METERS,
        the existing memory is updated (position averaged, count incremented).
        Otherwise, a new ObjectMemory is created.

        Returns the stored/updated ObjectMemory.
        """
        # Check for existing nearby object with same label
        existing = self._find_nearby_match(detection)

        if existing is not None:
            # Merge into existing memory
            existing.merge_detection(detection)
            self._upsert_to_chromadb(existing)
            logger.debug(
                "Merged detection into existing object %s (%s) — seen %d times",
                existing.object_id,
                existing.label,
                existing.seen_count,
            )
            return existing
        else:
            # Create new object memory
            obj = ObjectMemory(
                label=detection.label,
                position=detection.position,
                confidence=detection.confidence,
                embedding=detection.embedding,
                robot_id=detection.robot_id,
                first_seen=detection.timestamp,
                last_seen=detection.timestamp,
            )
            self._objects[obj.object_id] = obj
            self._upsert_to_chromadb(obj)
            logger.debug(
                "Stored new object %s (%s) at (%.2f, %.2f, %.2f)",
                obj.object_id,
                obj.label,
                obj.position.x,
                obj.position.y,
                obj.position.z,
            )
            return obj

    def store_object(self, obj: ObjectMemory) -> None:
        """Store an ObjectMemory directly (used for sync)."""
        self._objects[obj.object_id] = obj
        self._upsert_to_chromadb(obj)

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def query(
        self,
        query: MemoryQuery,
        text_embedding: Optional[list[float]] = None,
    ) -> MemoryQueryResult:
        """
        Query memory by natural language.

        Args:
            query: The memory query with text and filters.
            text_embedding: Pre-computed CLIP text embedding.
                           If None, falls back to metadata label search.

        Returns:
            MemoryQueryResult with matching objects.
        """
        t0 = time.perf_counter()

        if text_embedding is not None:
            # Semantic vector search via ChromaDB
            results = self._collection.query(
                query_embeddings=[text_embedding],
                n_results=min(query.max_results, self._collection.count() or 1),
                include=["metadatas", "distances", "embeddings"],
            )

            objects = []
            if results["ids"] and results["ids"][0]:
                for obj_id in results["ids"][0]:
                    if obj_id in self._objects:
                        obj = self._objects[obj_id]
                        if obj.confidence >= query.min_confidence:
                            if query.radius_meters and query.center:
                                dist = obj.position.distance_to(query.center)
                                if dist <= query.radius_meters:
                                    objects.append(obj)
                            else:
                                objects.append(obj)
        else:
            # Fallback: filter by label substring match
            objects = [
                obj for obj in self._objects.values()
                if query.text.lower() in obj.label.lower()
                and obj.confidence >= query.min_confidence
            ]
            objects = objects[: query.max_results]

        elapsed = (time.perf_counter() - t0) * 1000

        return MemoryQueryResult(
            objects=objects,
            query_text=query.text,
            search_time_ms=elapsed,
        )

    def query_by_label(self, label: str) -> list[ObjectMemory]:
        """Simple label-based lookup (exact match)."""
        return [
            obj for obj in self._objects.values()
            if obj.label.lower() == label.lower()
        ]

    def get_all_objects(self) -> list[ObjectMemory]:
        """Return all stored objects (for sync or debug)."""
        return list(self._objects.values())

    def get_object_count(self) -> int:
        """Number of unique objects in memory."""
        return len(self._objects)

    # ------------------------------------------------------------------
    # Sync support
    # ------------------------------------------------------------------

    def merge_remote_objects(self, remote_objects: list[ObjectMemory]) -> int:
        """
        Merge objects received from cloud sync.
        Returns the number of new objects added.
        """
        new_count = 0
        for remote_obj in remote_objects:
            # Check if we already have this object nearby
            matched = False
            for local_obj in self._objects.values():
                if (
                    local_obj.label == remote_obj.label
                    and local_obj.position.distance_to(remote_obj.position) < DEDUP_RADIUS_METERS
                ):
                    # Merge: keep the one with more sightings
                    if remote_obj.seen_count > local_obj.seen_count:
                        local_obj.position = remote_obj.position
                        local_obj.confidence = remote_obj.confidence
                        local_obj.seen_count = remote_obj.seen_count
                        local_obj.last_seen = remote_obj.last_seen
                        self._upsert_to_chromadb(local_obj)
                    matched = True
                    break

            if not matched:
                self._objects[remote_obj.object_id] = remote_obj
                self._upsert_to_chromadb(remote_obj)
                new_count += 1

        logger.info("Merged remote objects: %d new, %d total", new_count, len(self._objects))
        return new_count

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _find_nearby_match(self, detection: Detection) -> Optional[ObjectMemory]:
        """Find an existing object with same label within dedup radius."""
        for obj in self._objects.values():
            if (
                obj.label.lower() == detection.label.lower()
                and obj.position.distance_to(detection.position) < DEDUP_RADIUS_METERS
            ):
                return obj
        return None

    def _upsert_to_chromadb(self, obj: ObjectMemory) -> None:
        """Insert or update an object in ChromaDB."""
        metadata = {
            "label": obj.label,
            "pos_x": obj.position.x,
            "pos_y": obj.position.y,
            "pos_z": obj.position.z,
            "confidence": obj.confidence,
            "seen_count": obj.seen_count,
            "robot_id": obj.robot_id,
            "first_seen": str(obj.first_seen),
            "last_seen": str(obj.last_seen),
        }

        self._collection.upsert(
            ids=[obj.object_id],
            embeddings=[obj.embedding] if obj.embedding else None,
            metadatas=[metadata],
        )

    def clear(self) -> None:
        """Clear all memories. Use with caution."""
        self._objects.clear()
        self._client.delete_collection(self._collection.name)
        self._collection = self._client.get_or_create_collection(
            name=self._collection.name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Memory cleared.")
