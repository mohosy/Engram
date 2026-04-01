"""Tests for the memory store (ChromaDB wrapper)."""

import shutil
import tempfile

import pytest

from engram.core.memory_store import MemoryStore
from engram.core.models import (
    BoundingBox2D,
    Detection,
    MemoryQuery,
    ObjectMemory,
    Position3D,
)


@pytest.fixture
def tmp_store(tmp_path):
    """Create a MemoryStore with a temporary directory."""
    store = MemoryStore(persist_dir=str(tmp_path / "test_memory"))
    yield store


def _make_detection(
    label: str, x: float, y: float, z: float, confidence: float = 0.9
) -> Detection:
    return Detection(
        label=label,
        confidence=confidence,
        bbox=BoundingBox2D(x_min=0, y_min=0, x_max=100, y_max=100),
        position=Position3D(x=x, y=y, z=z),
        embedding=[float(i) / 512 for i in range(512)],  # dummy 512-d embedding
    )


class TestMemoryStoreBasic:
    def test_store_single_detection(self, tmp_store):
        det = _make_detection("cup", 1.0, 2.0, 0.5)
        obj = tmp_store.store_detection(det)

        assert obj.label == "cup"
        assert obj.seen_count == 1
        assert tmp_store.get_object_count() == 1

    def test_deduplication_same_location(self, tmp_store):
        """Two detections of same object at similar location should merge."""
        det1 = _make_detection("cup", 1.0, 2.0, 0.5)
        det2 = _make_detection("cup", 1.1, 2.1, 0.5)  # within 0.5m

        tmp_store.store_detection(det1)
        obj = tmp_store.store_detection(det2)

        assert tmp_store.get_object_count() == 1
        assert obj.seen_count == 2

    def test_no_dedup_different_location(self, tmp_store):
        """Same label but far apart should create two objects."""
        det1 = _make_detection("cup", 1.0, 2.0, 0.5)
        det2 = _make_detection("cup", 10.0, 20.0, 0.5)  # far away

        tmp_store.store_detection(det1)
        tmp_store.store_detection(det2)

        assert tmp_store.get_object_count() == 2

    def test_no_dedup_different_label(self, tmp_store):
        """Different labels at same location should create two objects."""
        det1 = _make_detection("cup", 1.0, 2.0, 0.5)
        det2 = _make_detection("bottle", 1.0, 2.0, 0.5)

        tmp_store.store_detection(det1)
        tmp_store.store_detection(det2)

        assert tmp_store.get_object_count() == 2


class TestMemoryStoreQuery:
    def test_query_by_label(self, tmp_store):
        tmp_store.store_detection(_make_detection("cup", 1.0, 2.0, 0.5))
        tmp_store.store_detection(_make_detection("bottle", 5.0, 5.0, 0.5))

        results = tmp_store.query_by_label("cup")
        assert len(results) == 1
        assert results[0].label == "cup"

    def test_query_by_label_case_insensitive(self, tmp_store):
        tmp_store.store_detection(_make_detection("Cup", 1.0, 2.0, 0.5))

        results = tmp_store.query_by_label("cup")
        assert len(results) == 1

    def test_query_fallback_substring(self, tmp_store):
        """Without CLIP embedding, query falls back to label substring match."""
        tmp_store.store_detection(_make_detection("red_coffee_mug", 1.0, 2.0, 0.5))
        tmp_store.store_detection(_make_detection("bottle", 5.0, 5.0, 0.5))

        query = MemoryQuery(text="mug")
        result = tmp_store.query(query, text_embedding=None)

        assert len(result.objects) == 1
        assert result.objects[0].label == "red_coffee_mug"

    def test_query_with_confidence_filter(self, tmp_store):
        tmp_store.store_detection(_make_detection("cup", 1.0, 2.0, 0.5, confidence=0.3))
        tmp_store.store_detection(_make_detection("bottle", 5.0, 5.0, 0.5, confidence=0.9))

        query = MemoryQuery(text="", min_confidence=0.5)
        # Fallback: empty text matches everything, but filter by confidence
        result = tmp_store.query(query, text_embedding=None)

        # Only the bottle should pass confidence filter
        assert all(obj.confidence >= 0.5 for obj in result.objects)

    def test_get_all_objects(self, tmp_store):
        tmp_store.store_detection(_make_detection("cup", 1.0, 2.0, 0.5))
        tmp_store.store_detection(_make_detection("bottle", 5.0, 5.0, 0.5))
        tmp_store.store_detection(_make_detection("chair", 8.0, 3.0, 0.0))

        all_objects = tmp_store.get_all_objects()
        assert len(all_objects) == 3


class TestMemoryStoreSync:
    def test_merge_remote_new_objects(self, tmp_store):
        """Remote objects not in local store should be added."""
        remote = [
            ObjectMemory(
                label="forklift",
                position=Position3D(x=10.0, y=10.0, z=0.0),
                confidence=0.95,
                embedding=[0.1] * 512,
                robot_id="robot_2",
            ),
        ]
        new_count = tmp_store.merge_remote_objects(remote)
        assert new_count == 1
        assert tmp_store.get_object_count() == 1

    def test_merge_remote_dedup(self, tmp_store):
        """Remote object at same location as local should merge, not duplicate."""
        tmp_store.store_detection(_make_detection("cup", 1.0, 2.0, 0.5))

        remote = [
            ObjectMemory(
                label="cup",
                position=Position3D(x=1.1, y=2.0, z=0.5),  # within 0.5m
                confidence=0.95,
                embedding=[0.2] * 512,
                robot_id="robot_2",
                seen_count=5,
            ),
        ]
        new_count = tmp_store.merge_remote_objects(remote)
        assert new_count == 0  # merged, not new
        assert tmp_store.get_object_count() == 1


class TestMemoryStorePersistence:
    def test_persistence_across_restarts(self, tmp_path):
        """Data should survive store re-initialization."""
        store_dir = str(tmp_path / "persist_test")

        # Store some data
        store1 = MemoryStore(persist_dir=store_dir)
        store1.store_detection(_make_detection("cup", 1.0, 2.0, 0.5))
        store1.store_detection(_make_detection("bottle", 5.0, 5.0, 0.5))
        assert store1.get_object_count() == 2

        # Create new store pointing to same directory
        store2 = MemoryStore(persist_dir=store_dir)
        assert store2.get_object_count() == 2

        results = store2.query_by_label("cup")
        assert len(results) == 1


class TestMemoryStoreClear:
    def test_clear(self, tmp_store):
        tmp_store.store_detection(_make_detection("cup", 1.0, 2.0, 0.5))
        assert tmp_store.get_object_count() == 1

        tmp_store.clear()
        assert tmp_store.get_object_count() == 0
