#!/usr/bin/env python3
"""
Seed the Engram APIs with realistic demo data.

Run both servers first:
    python -m uvicorn engram.api.server:app --port 8000
    python -m uvicorn cloud.server:app --port 8001

Then run this script:
    python scripts/seed_demo_data.py
"""

import random
import httpx

EDGE_URL = "http://localhost:8000"
CLOUD_URL = "http://localhost:8001"

# Warehouse objects — realistic 3D positions
WAREHOUSE_OBJECTS = [
    # Shelf area A (left side)
    {"label": "cup", "x": -3.2, "y": 1.5, "z": 0.8, "conf": 0.92},
    {"label": "bottle", "x": -3.5, "y": 1.5, "z": 0.8, "conf": 0.88},
    {"label": "box", "x": -3.0, "y": 2.0, "z": 0.3, "conf": 0.95},
    {"label": "book", "x": -3.8, "y": 1.8, "z": 1.2, "conf": 0.85},

    # Shelf area B (right side)
    {"label": "backpack", "x": 2.5, "y": 3.0, "z": 0.5, "conf": 0.91},
    {"label": "laptop", "x": 2.8, "y": 3.2, "z": 0.9, "conf": 0.94},
    {"label": "keyboard", "x": 2.7, "y": 3.1, "z": 0.85, "conf": 0.89},

    # Work table (center)
    {"label": "monitor", "x": 0.5, "y": -1.0, "z": 0.75, "conf": 0.96},
    {"label": "mouse", "x": 0.8, "y": -0.8, "z": 0.72, "conf": 0.82},
    {"label": "cup", "x": 0.3, "y": -1.2, "z": 0.73, "conf": 0.87},

    # Floor objects
    {"label": "fire extinguisher", "x": 4.0, "y": -3.5, "z": 0.4, "conf": 0.97},
    {"label": "chair", "x": 0.0, "y": -1.5, "z": 0.45, "conf": 0.93},
    {"label": "trash can", "x": -1.5, "y": -3.0, "z": 0.35, "conf": 0.90},

    # Far corner
    {"label": "forklift", "x": -4.0, "y": -4.0, "z": 0.0, "conf": 0.98},
    {"label": "pallet", "x": -3.5, "y": -4.5, "z": 0.0, "conf": 0.91},
    {"label": "safety vest", "x": 3.5, "y": -2.0, "z": 1.0, "conf": 0.86},
]

ROBOTS = [
    {"id": "turtlebot_alpha", "site": "warehouse_a"},
    {"id": "turtlebot_beta", "site": "warehouse_a"},
    {"id": "amr_gamma", "site": "warehouse_a"},
]


def seed_cloud():
    """Seed cloud sync server with fleet data."""
    print("\n--- Seeding Cloud Sync Server ---")
    client = httpx.Client(base_url=CLOUD_URL, timeout=10.0)

    for robot in ROBOTS:
        # Each robot uploads a random subset of objects
        subset = random.sample(WAREHOUSE_OBJECTS, k=random.randint(4, 8))
        objects = []
        for i, obj in enumerate(subset):
            objects.append({
                "object_id": f"{robot['id']}_{obj['label']}_{i}",
                "label": obj["label"],
                "pos_x": obj["x"] + random.uniform(-0.1, 0.1),
                "pos_y": obj["y"] + random.uniform(-0.1, 0.1),
                "pos_z": obj["z"],
                "confidence": obj["conf"],
                "seen_count": random.randint(1, 5),
                "embedding": [random.uniform(-0.1, 0.1) for _ in range(512)],
            })

        payload = {
            "robot_id": robot["id"],
            "site_id": robot["site"],
            "objects": objects,
        }

        resp = client.post("/api/sync/upload", json=payload)
        data = resp.json()
        print(f"  {robot['id']}: {data['new']} new, {data['merged']} merged")

        # Also do a download to populate sync history
        client.get(f"/api/sync/download?robot_id={robot['id']}&site_id={robot['site']}")

    # Print fleet stats
    stats = client.get("/api/fleet/stats").json()
    print(f"\n  Fleet: {stats['total_robots']} robots, {stats['total_objects']} objects, {stats['total_syncs']} syncs")
    print(f"  Labels: {', '.join(stats['labels'])}")


def seed_edge():
    """Seed edge memory API with local objects."""
    print("\n--- Seeding Edge Memory API ---")
    client = httpx.Client(base_url=EDGE_URL, timeout=10.0)

    objects = []
    for i, obj in enumerate(WAREHOUSE_OBJECTS):
        objects.append({
            "object_id": f"local_{obj['label']}_{i}",
            "label": obj["label"],
            "position": {"x": obj["x"], "y": obj["y"], "z": obj["z"]},
            "confidence": obj["conf"],
            "seen_count": random.randint(1, 8),
            "robot_id": "turtlebot_alpha",
            "embedding": [random.uniform(-0.1, 0.1) for _ in range(512)],
        })

    payload = {
        "robot_id": "turtlebot_alpha",
        "objects": objects,
    }

    resp = client.post("/api/sync", json=payload)
    data = resp.json()
    print(f"  Synced {data['total']} objects to local memory")

    stats = client.get("/api/stats").json()
    print(f"  Edge: {stats['total_objects']} objects, labels: {', '.join(stats['labels'])}")


def main():
    print("Engram AI — Demo Data Seeder")
    print("=" * 40)

    try:
        seed_edge()
    except Exception as e:
        print(f"  Edge API not running ({e}). Skipping.")

    try:
        seed_cloud()
    except Exception as e:
        print(f"  Cloud API not running ({e}). Skipping.")

    print("\n" + "=" * 40)
    print("Done! Open http://localhost:8000 to see the dashboard.")


if __name__ == "__main__":
    main()
