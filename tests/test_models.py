"""Tests for core data models."""

from engram.core.models import (
    BoundingBox2D,
    Detection,
    MemoryQuery,
    ObjectMemory,
    Position3D,
)


class TestPosition3D:
    def test_distance_to_same_point(self):
        p = Position3D(x=1.0, y=2.0, z=3.0)
        assert p.distance_to(p) == 0.0

    def test_distance_to_known(self):
        a = Position3D(x=0.0, y=0.0, z=0.0)
        b = Position3D(x=3.0, y=4.0, z=0.0)
        assert abs(a.distance_to(b) - 5.0) < 1e-9

    def test_to_tuple(self):
        p = Position3D(x=1.5, y=2.5, z=3.5)
        assert p.to_tuple() == (1.5, 2.5, 3.5)


class TestBoundingBox2D:
    def test_center(self):
        bbox = BoundingBox2D(x_min=100, y_min=200, x_max=300, y_max=400)
        assert bbox.center == (200, 300)

    def test_dimensions(self):
        bbox = BoundingBox2D(x_min=10, y_min=20, x_max=50, y_max=80)
        assert bbox.width == 40
        assert bbox.height == 60


class TestObjectMemory:
    def test_merge_detection_updates_count(self):
        obj = ObjectMemory(
            label="cup",
            position=Position3D(x=1.0, y=2.0, z=0.5),
            confidence=0.8,
            embedding=[0.1] * 512,
        )
        assert obj.seen_count == 1

        det = Detection(
            label="cup",
            confidence=0.9,
            bbox=BoundingBox2D(x_min=0, y_min=0, x_max=100, y_max=100),
            position=Position3D(x=1.1, y=2.1, z=0.5),
            embedding=[0.2] * 512,
        )
        obj.merge_detection(det)

        assert obj.seen_count == 2
        # Position should be averaged
        assert abs(obj.position.x - 1.05) < 1e-9
        assert abs(obj.position.y - 2.05) < 1e-9

    def test_merge_detection_weighted_confidence(self):
        obj = ObjectMemory(
            label="bottle",
            position=Position3D(x=0.0, y=0.0, z=0.0),
            confidence=0.5,
            embedding=[0.1] * 512,
        )
        det = Detection(
            label="bottle",
            confidence=1.0,
            bbox=BoundingBox2D(x_min=0, y_min=0, x_max=50, y_max=50),
            position=Position3D(x=0.1, y=0.1, z=0.0),
            embedding=[0.2] * 512,
        )
        obj.merge_detection(det)
        # 0.7 * 1.0 + 0.3 * 0.5 = 0.85
        assert abs(obj.confidence - 0.85) < 1e-9


class TestMemoryQuery:
    def test_defaults(self):
        q = MemoryQuery(text="red mug")
        assert q.max_results == 5
        assert q.radius_meters is None
        assert q.min_confidence == 0.0
