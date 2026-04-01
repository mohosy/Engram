"""Tests for the spatial index (KD-tree)."""

from engram.core.models import ObjectMemory, Position3D
from engram.core.spatial_index import SpatialIndex


def _make_object(label: str, x: float, y: float, z: float) -> ObjectMemory:
    """Helper to create a test object at a known position."""
    return ObjectMemory(
        label=label,
        position=Position3D(x=x, y=y, z=z),
        confidence=0.9,
        embedding=[0.1] * 512,
    )


class TestSpatialIndex:
    def test_empty_index(self):
        idx = SpatialIndex()
        results = idx.nearest(Position3D(x=0, y=0, z=0), k=5)
        assert results == []

    def test_nearest_single(self):
        idx = SpatialIndex()
        obj = _make_object("mug", 3.0, 4.0, 0.0)
        idx.add(obj)

        results = idx.nearest(Position3D(x=0, y=0, z=0), k=1)
        assert len(results) == 1
        assert results[0][0].label == "mug"
        assert abs(results[0][1] - 5.0) < 1e-6  # distance 3-4-5 triangle

    def test_nearest_ordering(self):
        idx = SpatialIndex()
        idx.add(_make_object("far", 10.0, 0.0, 0.0))
        idx.add(_make_object("near", 1.0, 0.0, 0.0))
        idx.add(_make_object("mid", 5.0, 0.0, 0.0))

        results = idx.nearest(Position3D(x=0, y=0, z=0), k=3)
        labels = [r[0].label for r in results]
        assert labels == ["near", "mid", "far"]

    def test_objects_in_radius(self):
        idx = SpatialIndex()
        idx.add(_make_object("inside1", 1.0, 0.0, 0.0))
        idx.add(_make_object("inside2", 0.0, 1.0, 0.0))
        idx.add(_make_object("outside", 10.0, 10.0, 0.0))

        results = idx.objects_in_radius(Position3D(x=0, y=0, z=0), radius=2.0)
        labels = {r[0].label for r in results}
        assert labels == {"inside1", "inside2"}

    def test_objects_in_region(self):
        idx = SpatialIndex()
        idx.add(_make_object("in_box", 1.0, 1.0, 0.5))
        idx.add(_make_object("outside_box", 5.0, 5.0, 5.0))

        results = idx.objects_in_region(
            min_pos=Position3D(x=0, y=0, z=0),
            max_pos=Position3D(x=2, y=2, z=1),
        )
        assert len(results) == 1
        assert results[0].label == "in_box"

    def test_rebuild_replaces_all(self):
        idx = SpatialIndex()
        idx.add(_make_object("old", 1.0, 0.0, 0.0))
        assert idx.count == 1

        idx.rebuild([
            _make_object("new1", 2.0, 0.0, 0.0),
            _make_object("new2", 3.0, 0.0, 0.0),
        ])
        assert idx.count == 2

        results = idx.nearest(Position3D(x=0, y=0, z=0), k=5)
        labels = {r[0].label for r in results}
        assert "old" not in labels
        assert labels == {"new1", "new2"}
