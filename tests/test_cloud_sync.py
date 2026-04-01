"""Tests for the Cloud Sync Server."""

import os
import tempfile

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from cloud.models import Base
import cloud.server as server_module
from cloud.server import app


@pytest.fixture(autouse=True)
def setup_test_db():
    """Use a shared in-memory SQLite database for each test."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,  # Single connection shared across threads
    )

    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)

    server_module._engine = engine
    server_module._session_factory = session_factory
    yield
    Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture
def client():
    return TestClient(app)


def _make_upload(robot_id="robot_1", site_id="warehouse_a", objects=None):
    if objects is None:
        objects = [
            {
                "object_id": "obj_1",
                "label": "cup",
                "pos_x": 1.0, "pos_y": 2.0, "pos_z": 0.5,
                "confidence": 0.9,
                "seen_count": 3,
                "embedding": [0.1] * 512,
            },
        ]
    return {"robot_id": robot_id, "site_id": site_id, "objects": objects}


class TestSyncUpload:
    def test_upload_new_objects(self, client):
        resp = client.post("/api/sync/upload", json=_make_upload())
        assert resp.status_code == 200
        data = resp.json()
        assert data["new"] == 1
        assert data["merged"] == 0
        assert data["total_fleet_objects"] == 1

    def test_upload_deduplicates(self, client):
        """Same object uploaded twice should merge."""
        client.post("/api/sync/upload", json=_make_upload())

        objects = [{
            "object_id": "obj_1_again",
            "label": "cup",
            "pos_x": 1.1, "pos_y": 2.1, "pos_z": 0.5,
            "confidence": 0.95,
            "seen_count": 2,
            "embedding": [0.2] * 512,
        }]
        resp = client.post(
            "/api/sync/upload",
            json=_make_upload(objects=objects),
        )
        data = resp.json()
        assert data["merged"] == 1
        assert data["new"] == 0
        assert data["total_fleet_objects"] == 1

    def test_upload_different_labels_not_merged(self, client):
        objects1 = [{
            "object_id": "obj_cup", "label": "cup",
            "pos_x": 1.0, "pos_y": 2.0, "pos_z": 0.5,
            "confidence": 0.9, "seen_count": 1, "embedding": [],
        }]
        objects2 = [{
            "object_id": "obj_bottle", "label": "bottle",
            "pos_x": 1.0, "pos_y": 2.0, "pos_z": 0.5,
            "confidence": 0.9, "seen_count": 1, "embedding": [],
        }]
        client.post("/api/sync/upload", json=_make_upload(objects=objects1))
        resp = client.post("/api/sync/upload", json=_make_upload(objects=objects2))
        assert resp.json()["total_fleet_objects"] == 2

    def test_upload_far_apart_not_merged(self, client):
        objects1 = [{
            "object_id": "cup_1", "label": "cup",
            "pos_x": 1.0, "pos_y": 2.0, "pos_z": 0.5,
            "confidence": 0.9, "seen_count": 1, "embedding": [],
        }]
        objects2 = [{
            "object_id": "cup_2", "label": "cup",
            "pos_x": 10.0, "pos_y": 20.0, "pos_z": 0.5,
            "confidence": 0.9, "seen_count": 1, "embedding": [],
        }]
        client.post("/api/sync/upload", json=_make_upload(objects=objects1))
        resp = client.post("/api/sync/upload", json=_make_upload(objects=objects2))
        assert resp.json()["total_fleet_objects"] == 2


class TestSyncDownload:
    def test_download_excludes_own_robot(self, client):
        client.post("/api/sync/upload", json=_make_upload(robot_id="robot_1"))
        resp = client.get("/api/sync/download?robot_id=robot_1&site_id=warehouse_a")
        assert resp.status_code == 200
        assert resp.json()["total"] == 0

    def test_download_includes_other_robots(self, client):
        client.post("/api/sync/upload", json=_make_upload(robot_id="robot_1"))
        resp = client.get("/api/sync/download?robot_id=robot_2&site_id=warehouse_a")
        assert resp.status_code == 200
        assert resp.json()["total"] == 1

    def test_download_all_when_not_excluding(self, client):
        client.post("/api/sync/upload", json=_make_upload(robot_id="robot_1"))
        resp = client.get(
            "/api/sync/download?robot_id=robot_1&site_id=warehouse_a&exclude_robot=false"
        )
        assert resp.json()["total"] == 1


class TestFleetManagement:
    def test_robot_registered_on_sync(self, client):
        client.post("/api/sync/upload", json=_make_upload(robot_id="robot_1"))
        resp = client.get("/api/fleet/robots")
        assert resp.status_code == 200
        robots = resp.json()
        assert len(robots) == 1
        assert robots[0]["robot_id"] == "robot_1"

    def test_fleet_stats(self, client):
        client.post("/api/sync/upload", json=_make_upload(robot_id="robot_1"))
        client.post("/api/sync/upload", json=_make_upload(
            robot_id="robot_2",
            objects=[{
                "object_id": "obj_2", "label": "bottle",
                "pos_x": 5.0, "pos_y": 5.0, "pos_z": 0.5,
                "confidence": 0.8, "seen_count": 1, "embedding": [],
            }],
        ))
        resp = client.get("/api/fleet/stats")
        data = resp.json()
        assert data["total_robots"] == 2
        assert data["total_objects"] == 2
        assert "cup" in data["labels"]
        assert "bottle" in data["labels"]

    def test_list_objects_with_filter(self, client):
        objects = [
            {"object_id": "o1", "label": "cup", "pos_x": 1, "pos_y": 1, "pos_z": 0,
             "confidence": 0.9, "seen_count": 1, "embedding": []},
            {"object_id": "o2", "label": "bottle", "pos_x": 5, "pos_y": 5, "pos_z": 0,
             "confidence": 0.9, "seen_count": 1, "embedding": []},
        ]
        client.post("/api/sync/upload", json=_make_upload(objects=objects))
        resp = client.get("/api/fleet/objects?site_id=warehouse_a&label=cup")
        data = resp.json()
        assert len(data) == 1
        assert data[0]["label"] == "cup"

    def test_sync_history(self, client):
        client.post("/api/sync/upload", json=_make_upload())
        client.get("/api/sync/download?robot_id=robot_2&site_id=warehouse_a")
        resp = client.get("/api/fleet/sync-history")
        data = resp.json()
        assert len(data) == 2


class TestMultiSite:
    def test_sites_are_isolated(self, client):
        client.post("/api/sync/upload", json=_make_upload(site_id="site_a"))
        client.post("/api/sync/upload", json=_make_upload(
            site_id="site_b",
            objects=[{
                "object_id": "obj_b", "label": "forklift",
                "pos_x": 1, "pos_y": 1, "pos_z": 0,
                "confidence": 0.9, "seen_count": 1, "embedding": [],
            }],
        ))

        resp_a = client.get("/api/sync/download?robot_id=other&site_id=site_a")
        resp_b = client.get("/api/sync/download?robot_id=other&site_id=site_b")

        assert resp_a.json()["total"] == 1
        assert resp_a.json()["objects"][0]["label"] == "cup"
        assert resp_b.json()["total"] == 1
        assert resp_b.json()["objects"][0]["label"] == "forklift"
