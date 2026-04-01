"""
Spatial Index — fast 3D proximity queries.

Uses scipy KD-tree for nearest-neighbor and range searches
over object positions. Separate from ChromaDB's vector search:
- ChromaDB: "find things that LOOK like a mug" (semantic)
- SpatialIndex: "find things NEAR coordinate (3, 1, 0.5)" (spatial)

Both are needed for a complete memory system.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from scipy.spatial import KDTree

from engram.core.models import ObjectMemory, Position3D

logger = logging.getLogger(__name__)


class SpatialIndex:
    """
    3D spatial index over object memories.

    Rebuilt whenever objects are added/removed.
    For MVP scale (<10K objects), rebuilding is instant.
    """

    def __init__(self) -> None:
        self._objects: list[ObjectMemory] = []
        self._tree: Optional[KDTree] = None
        self._dirty = True

    def add(self, obj: ObjectMemory) -> None:
        """Add an object to the index."""
        self._objects.append(obj)
        self._dirty = True

    def add_many(self, objects: list[ObjectMemory]) -> None:
        """Add multiple objects to the index."""
        self._objects.extend(objects)
        self._dirty = True

    def rebuild(self, objects: list[ObjectMemory]) -> None:
        """Replace all objects and rebuild the index."""
        self._objects = list(objects)
        self._dirty = True
        self._build()

    def _build(self) -> None:
        """Build/rebuild the KD-tree from current objects."""
        if not self._objects:
            self._tree = None
            self._dirty = False
            return

        positions = np.array([
            obj.position.to_tuple() for obj in self._objects
        ])
        self._tree = KDTree(positions)
        self._dirty = False
        logger.debug("Spatial index rebuilt with %d objects.", len(self._objects))

    def _ensure_built(self) -> None:
        if self._dirty:
            self._build()

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def nearest(
        self,
        position: Position3D,
        k: int = 1,
    ) -> list[tuple[ObjectMemory, float]]:
        """
        Find the k nearest objects to a position.

        Returns:
            List of (ObjectMemory, distance) tuples, sorted by distance.
        """
        self._ensure_built()

        if self._tree is None or not self._objects:
            return []

        k = min(k, len(self._objects))
        point = np.array(position.to_tuple())
        distances, indices = self._tree.query(point, k=k)

        # KDTree returns scalar for k=1, make it iterable
        if k == 1:
            distances = [distances]
            indices = [indices]

        return [
            (self._objects[idx], float(dist))
            for dist, idx in zip(distances, indices)
        ]

    def objects_in_radius(
        self,
        position: Position3D,
        radius: float,
    ) -> list[tuple[ObjectMemory, float]]:
        """
        Find all objects within a radius of a position.

        Returns:
            List of (ObjectMemory, distance) tuples, sorted by distance.
        """
        self._ensure_built()

        if self._tree is None or not self._objects:
            return []

        point = np.array(position.to_tuple())
        indices = self._tree.query_ball_point(point, r=radius)

        results = []
        for idx in indices:
            obj = self._objects[idx]
            dist = obj.position.distance_to(position)
            results.append((obj, dist))

        results.sort(key=lambda x: x[1])
        return results

    def objects_in_region(
        self,
        min_pos: Position3D,
        max_pos: Position3D,
    ) -> list[ObjectMemory]:
        """Find all objects within a 3D bounding box."""
        self._ensure_built()

        return [
            obj for obj in self._objects
            if (min_pos.x <= obj.position.x <= max_pos.x
                and min_pos.y <= obj.position.y <= max_pos.y
                and min_pos.z <= obj.position.z <= max_pos.z)
        ]

    @property
    def count(self) -> int:
        return len(self._objects)
